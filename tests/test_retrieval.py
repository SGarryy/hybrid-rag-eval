"""Unit tests for tokenizer, RRF math, BM25 exact matching, reranker, and LLM router."""

import uuid

import numpy as np
import pytest

from rag.ingestor import DocumentIngestor
from rag.llm_client import LLMRouter
from rag.models import ChunkRecord, RetrievedChunk
from rag.pipeline import HybridRAGPipeline
from rag.reranker import CrossReranker
from rag.retriever import HybridRetriever, reciprocal_rank_fusion, tokenize


class _DistractorEmbedder:
    """Deterministic stub embedder that intentionally ranks a distractor chunk higher."""

    def encode(self, texts, normalize_embeddings=True):
        vectors = []
        for text in texts:
            lowered = text.lower()
            # Only the exact target chunk gets an orthogonal vector; the query
            # and distractor both align with [1.0, 0.0, 0.0] to simulate
            # dense vector lexical blindness.
            if lowered.startswith("fix err_pay_904_shard_lock"):
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([1.0, 0.0, 0.0])
        return np.array(vectors, dtype=float)


class _StubCrossModel:
    """Stub CrossEncoder returning caller-specified logit scores."""

    def __init__(self, scores):
        self._scores = scores

    def predict(self, pairs):
        return self._scores[: len(pairs)]


def test_shared_tokenizer_preserves_error_codes_and_cli_flags():
    text = "Run payctl --max-workers=8 after seeing ERR_409_CONFLICT or err_pay_904_shard_lock."
    tokens = tokenize(text)
    assert "err_409_conflict" in tokens
    assert "err_pay_904_shard_lock" in tokens
    assert "--max-workers" in tokens
    assert "8" in tokens


def test_rrf_math_and_dual_signal_boost():
    dense = [
        RetrievedChunk(chunk_id="A", doc_id="d1.md", page_num=1, chunk_index=0, text="a", dense_score=0.95),
        RetrievedChunk(chunk_id="B", doc_id="d1.md", page_num=1, chunk_index=1, text="b", dense_score=0.80),
    ]
    bm25 = [
        RetrievedChunk(chunk_id="C", doc_id="d2.md", page_num=1, chunk_index=0, text="c", bm25_score=9.1),
        RetrievedChunk(chunk_id="B", doc_id="d1.md", page_num=1, chunk_index=1, text="b", bm25_score=7.5),
    ]

    fused = reciprocal_rank_fusion(dense, bm25, k=60)
    by_id = {c.chunk_id: c for c in fused}

    # Chunk B appeared at rank 2 in both lists -> 1/62 + 1/62 > 1/61 (A or C alone)
    assert fused[0].chunk_id == "B"
    assert by_id["B"].rrf_score == pytest.approx((1.0 / 62.0) + (1.0 / 62.0), rel=1e-6)
    assert by_id["A"].rrf_score == pytest.approx(1.0 / 61.0, rel=1e-6)
    assert by_id["C"].rrf_score == pytest.approx(1.0 / 61.0, rel=1e-6)


def test_bm25_exact_match_rescues_vector_distractor():
    retriever = HybridRetriever(
        chroma_dir=None,
        embedder=_DistractorEmbedder(),
        top_k_candidates=5,
        top_k_final=2,
        collection_name=f"test_{uuid.uuid4().hex[:8]}",
    )
    chunks = [
        ChunkRecord(
            chunk_id="doc.md::p1::c0",
            doc_id="doc.md",
            page_num=1,
            chunk_index=0,
            text="Distractor overview discussing general payment billing cycles.",
        ),
        ChunkRecord(
            chunk_id="doc.md::p1::c1",
            doc_id="doc.md",
            page_num=1,
            chunk_index=1,
            text="Fix ERR_PAY_904_SHARD_LOCK by pausing duplicate settlement cron workers.",
        ),
        ChunkRecord(
            chunk_id="doc.md::p1::c2",
            doc_id="doc.md",
            page_num=1,
            chunk_index=2,
            text="Unrelated logging format note.",
        ),
    ]
    retriever.index_chunks(new_chunks=chunks, all_chunks=chunks)

    vector_hits = retriever.retrieve("ERR_PAY_904_SHARD_LOCK", mode="vector_only", top_k_final=1)
    assert vector_hits[0].chunk_id == "doc.md::p1::c0"

    hybrid_hits = retriever.retrieve("ERR_PAY_904_SHARD_LOCK", mode="hybrid_rrf", top_k_final=2)
    assert hybrid_hits[0].chunk_id == "doc.md::p1::c1"
    assert hybrid_hits[0].bm25_score is not None and hybrid_hits[0].bm25_score > 0


def test_cross_reranker_sorts_and_enforces_refusal_threshold():
    candidates = [
        RetrievedChunk(chunk_id="c1", doc_id="a.md", page_num=1, chunk_index=0, text="weak"),
        RetrievedChunk(chunk_id="c2", doc_id="a.md", page_num=1, chunk_index=1, text="strong"),
    ]
    reranker = CrossReranker(threshold=-2.0, model=_StubCrossModel([-3.5, 2.4]))
    reranked = reranker.rerank("query", candidates, top_k=2)

    assert reranked[0].chunk_id == "c2"
    assert reranked[0].rerank_score == pytest.approx(2.4)
    assert reranker.should_refuse(reranked) is False

    low_reranker = CrossReranker(threshold=-2.0, model=_StubCrossModel([-2.05, -4.1]))
    low_chunks = low_reranker.rerank("off topic query", candidates, top_k=2)
    assert low_reranker.should_refuse(low_chunks) is True
    assert low_reranker.should_refuse([]) is True


def test_pipeline_early_refusal_bypasses_llm(monkeypatch):
    retriever = HybridRetriever(
        chroma_dir=None,
        embedder=_DistractorEmbedder(),
        collection_name=f"test_{uuid.uuid4().hex[:8]}",
    )
    chunks = [
        ChunkRecord(
            chunk_id="doc.md::p1::c0",
            doc_id="doc.md",
            page_num=1,
            chunk_index=0,
            text="API gateway documentation about rate limits.",
        )
    ]
    retriever.index_chunks(new_chunks=chunks, all_chunks=chunks)

    reranker = CrossReranker(threshold=-2.0, model=_StubCrossModel([-5.2]))
    router = LLMRouter(gemini_api_key="", groq_api_key="")

    called = {"count": 0}

    def _fail_if_called(*args, **kwargs):
        called["count"] += 1
        raise AssertionError("LLMRouter.generate should not be called when reranker gate refuses!")

    monkeypatch.setattr(router, "generate", _fail_if_called)

    pipeline = HybridRAGPipeline(retriever=retriever, reranker=reranker, llm_router=router)
    res = pipeline.ask("What is the sourdough starter recipe?", mode="hybrid_rerank")

    assert called["count"] == 0
    assert res.refused is True
    assert res.provider_used == "reranker_gate"
    assert res.answer == "Insufficient evidence in provided documents."


def test_llm_router_failover_chain_and_extractive_fallback():
    router = LLMRouter(gemini_api_key="", groq_api_key="")
    chunk = RetrievedChunk(
        chunk_id="api.md::p2::c0",
        doc_id="api.md",
        page_num=2,
        chunk_index=0,
        text="ERR_409_CONFLICT occurs when X-Idempotency-Key is reused with a different body.",
    )
    answer, provider = router.generate("sys", "user", [chunk])
    assert provider == "extractive_fallback"
    assert "[api.md:p2]" in answer
    assert "ERR_409_CONFLICT" in answer


def test_chunk_text_respects_size_and_generates_canonical_ids(tmp_path):
    ingestor = DocumentIngestor(
        corpus_dir=tmp_path / "corpus",
        upload_dir=tmp_path / "uploads",
        chunks_store_path=tmp_path / "chunks_store.json",
        chunk_size=120,
        chunk_overlap=25,
    )
    sample = ("Paragraph one about ERR_409_CONFLICT and gateway timeouts.\n\n" * 5).strip()
    chunks = ingestor.build_chunks("test_doc.md", [(1, sample)])
    assert len(chunks) >= 2
    assert chunks[0].chunk_id == "test_doc.md::p1::c0"
    assert chunks[1].chunk_id == "test_doc.md::p1::c1"
    assert all(len(c.text) <= 125 for c in chunks)
