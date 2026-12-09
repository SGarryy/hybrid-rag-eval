"""Hybrid retrieval combining ChromaDB dense vectors, BM25Okapi, and RRF."""

from pathlib import Path
import re
import threading
from typing import Any, Optional

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from rag.config import settings
from rag.models import ChunkRecord, RetrievalMode, RetrievedChunk


def tokenize(text: str) -> list[str]:
    """Tokenize text while keeping error codes and CLI flags intact.

    Standard whitespace/punctuation splitters break identifiers like
    ERR_409_CONFLICT or --max-workers=8 into pieces. Matching [a-z0-9_-]+
    on lowercased text preserves underscores and hyphens identically during
    BM25 index construction and query time.
    """
    return re.findall(r"[a-z0-9_-]+", text.lower())


def reciprocal_rank_fusion(
    dense_chunks: list[RetrievedChunk],
    bm25_chunks: list[RetrievedChunk],
    k: int = settings.rrf_k,
) -> list[RetrievedChunk]:
    """Fuse dense and sparse candidate rankings via Reciprocal Rank Fusion.

    Using k=60 dampens sharp rank drops at the top of either list so a chunk
    ranked #1 in one signal does not automatically overpower a chunk ranked #2
    in both signals, and avoids fragile score-scale normalization between
    cosine similarity and unbounded BM25 scores.
    """
    fused: dict[str, RetrievedChunk] = {}

    for rank, chunk in enumerate(dense_chunks, start=1):
        entry = chunk.model_copy(update={"dense_rank": rank, "rrf_score": 1.0 / (k + rank)})
        fused[chunk.chunk_id] = entry

    for rank, chunk in enumerate(bm25_chunks, start=1):
        bm25_rrf = 1.0 / (k + rank)
        if chunk.chunk_id in fused:
            existing = fused[chunk.chunk_id]
            fused[chunk.chunk_id] = existing.model_copy(
                update={
                    "bm25_score": chunk.bm25_score,
                    "bm25_rank": rank,
                    "rrf_score": (existing.rrf_score or 0.0) + bm25_rrf,
                }
            )
        else:
            fused[chunk.chunk_id] = chunk.model_copy(
                update={"bm25_rank": rank, "rrf_score": bm25_rrf}
            )

    return sorted(
        fused.values(),
        key=lambda item: (item.rrf_score or 0.0, item.chunk_id),
        reverse=True,
    )


class HybridRetriever:
    """Two-signal retriever backed by ChromaDB (dense) and BM25Okapi (sparse)."""

    def __init__(
        self,
        chroma_dir: Optional[Path] = settings.chroma_dir,
        embedding_model: str = settings.embedding_model,
        rrf_k: int = settings.rrf_k,
        top_k_candidates: int = settings.top_k_candidates,
        top_k_final: int = settings.top_k_final,
        embedder: Optional[Any] = None,
        chroma_client: Optional[Any] = None,
        collection_name: str = "hybrid_rag_chunks",
    ) -> None:
        self.rrf_k = rrf_k
        self.top_k_candidates = top_k_candidates
        self.top_k_final = top_k_final

        # Allow dependency injection in tests; otherwise load local MiniLM + persistent Chroma.
        self.embedder = embedder if embedder is not None else SentenceTransformer(embedding_model)
        if chroma_client is not None:
            self.client = chroma_client
        elif chroma_dir is not None:
            Path(chroma_dir).mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(chroma_dir))
        else:
            self.client = chromadb.EphemeralClient()

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # Lock guards BM25 snapshot swaps and Chroma upserts against concurrent reads/writes.
        self._lock = threading.Lock()
        self._chunks: list[ChunkRecord] = []
        self._bm25: Optional[BM25Okapi] = None

    def _rebuild_bm25_unlocked(self, all_chunks: list[ChunkRecord]) -> None:
        """Rebuild the in-memory BM25Okapi index from canonical chunk records."""
        self._chunks = list(all_chunks)
        if not self._chunks:
            self._bm25 = None
            return
        tokenized_corpus = [tokenize(chunk.text) for chunk in self._chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)

    def _upsert_chroma_unlocked(self, chunks: list[ChunkRecord]) -> None:
        """Embed and upsert chunks into ChromaDB in manageable batches."""
        if not chunks:
            return
        batch_size = 64
        for idx in range(0, len(chunks), batch_size):
            batch = chunks[idx : idx + batch_size]
            texts = [c.text for c in batch]
            embeddings = self.embedder.encode(texts, normalize_embeddings=True)
            if hasattr(embeddings, "tolist"):
                embeddings = embeddings.tolist()
            self.collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=texts,
                embeddings=embeddings,
                metadatas=[
                    {
                        "doc_id": c.doc_id,
                        "page_num": c.page_num,
                        "chunk_index": c.chunk_index,
                    }
                    for c in batch
                ],
            )

    def index_chunks(self, new_chunks: list[ChunkRecord], all_chunks: list[ChunkRecord]) -> None:
        """Incrementally upsert new chunks to ChromaDB and rebuild BM25 from all chunks."""
        with self._lock:
            self._upsert_chroma_unlocked(new_chunks)
            self._rebuild_bm25_unlocked(all_chunks)

    def sync_from_store(
        self,
        all_chunks: list[ChunkRecord],
        new_chunks: Optional[list[ChunkRecord]] = None,
    ) -> None:
        """Synchronize ChromaDB and BM25 with canonical chunks_store.json at startup."""
        with self._lock:
            if all_chunks and self.collection.count() == 0:
                self._upsert_chroma_unlocked(all_chunks)
            elif new_chunks:
                self._upsert_chroma_unlocked(new_chunks)
            self._rebuild_bm25_unlocked(all_chunks)

    def search_dense(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Run dense cosine similarity search in ChromaDB."""
        with self._lock:
            count = self.collection.count()
        if count == 0:
            return []

        n_results = min(top_k, count)
        query_vec = self.embedder.encode([query], normalize_embeddings=True)
        if hasattr(query_vec, "tolist"):
            query_vec = query_vec.tolist()

        results = self.collection.query(
            query_embeddings=query_vec,
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        hits: list[RetrievedChunk] = []
        for rank, (chunk_id, text, meta, dist) in enumerate(
            zip(ids, docs, metas, dists), start=1
        ):
            # Chroma returns cosine distance (1 - cosine_similarity).
            similarity = 1.0 - float(dist)
            hits.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    doc_id=str(meta["doc_id"]),
                    page_num=int(meta["page_num"]),
                    chunk_index=int(meta["chunk_index"]),
                    text=text,
                    dense_score=round(similarity, 6),
                    dense_rank=rank,
                )
            )
        return hits

    def search_bm25(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Run exact lexical BM25 search using the shared regex tokenizer."""
        with self._lock:
            bm25 = self._bm25
            chunks = list(self._chunks)

        if bm25 is None or not chunks:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = bm25.get_scores(query_tokens)
        # Only keep chunks with positive lexical overlap so zero-match chunks
        # do not receive free 1 / (k + rank) RRF credit.
        scored_pairs = [
            (float(score), chunk)
            for score, chunk in zip(scores, chunks)
            if float(score) > 0.0
        ]
        scored_pairs.sort(key=lambda pair: (pair[0], pair[1].chunk_id), reverse=True)

        hits: list[RetrievedChunk] = []
        for rank, (score, chunk) in enumerate(scored_pairs[:top_k], start=1):
            hits.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    page_num=chunk.page_num,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    bm25_score=round(score, 6),
                    bm25_rank=rank,
                )
            )
        return hits

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k_candidates: Optional[int] = None,
        top_k_final: Optional[int] = None,
    ) -> list[RetrievedChunk]:
        """Retrieve ranked candidate chunks according to the selected mode."""
        cand_k = top_k_candidates or self.top_k_candidates
        final_k = top_k_final or self.top_k_final

        if mode == "vector_only":
            return self.search_dense(query, top_k=final_k)

        dense_hits = self.search_dense(query, top_k=cand_k)
        bm25_hits = self.search_bm25(query, top_k=cand_k)
        fused = reciprocal_rank_fusion(dense_hits, bm25_hits, k=self.rrf_k)

        if mode == "hybrid_rrf":
            return fused[:final_k]

        # hybrid_rerank passes the top-K RRF candidates (15) to CrossReranker.
        return fused[:cand_k]
