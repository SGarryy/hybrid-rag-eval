"""Offline 3-way RAG evaluation harness comparing Vector-Only, Hybrid RRF, and Hybrid+Rerank."""

from pathlib import Path
import json
import sys
import time
from typing import Any, Optional

import pandas as pd

# Allow running directly as `python eval/run_eval.py` from the repository root.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rag.config import settings
from rag.ingestor import DocumentIngestor
from rag.models import RetrievalMode, RetrievedChunk
from rag.reranker import CrossReranker
from rag.retriever import HybridRetriever


BENCHMARK_PATH = ROOT_DIR / "eval" / "benchmark_queries.json"


class RAGEvaluator:
    """Evaluates retrieval quality, refusal accuracy, and latency across all 3 modes."""

    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: CrossReranker,
        benchmark_path: Path = BENCHMARK_PATH,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.benchmark_path = Path(benchmark_path)
        self.queries: list[dict[str, Any]] = json.loads(
            self.benchmark_path.read_text(encoding="utf-8")
        )

    def _is_relevant(self, chunk: RetrievedChunk, case: dict[str, Any]) -> bool:
        """Return True when a chunk comes from the expected doc and contains the expected keyword."""
        expected_doc = case.get("expected_doc_id")
        if expected_doc and chunk.doc_id != expected_doc:
            return False
        expected_kw = case.get("expected_keyword")
        if expected_kw and expected_kw.lower() not in chunk.text.lower():
            return False
        return True

    def _retrieve_top5(
        self, query: str, mode: RetrievalMode
    ) -> tuple[list[RetrievedChunk], bool]:
        """Run retrieval (+ optional reranking & refusal gate) and return (top5, refused)."""
        if mode == "vector_only":
            return self.retriever.retrieve(query, mode="vector_only", top_k_final=5), False

        if mode == "hybrid_rrf":
            return self.retriever.retrieve(query, mode="hybrid_rrf", top_k_final=5), False

        candidates = self.retriever.retrieve(query, mode="hybrid_rerank")
        reranked = self.reranker.rerank(query, candidates, top_k=5)
        refused = self.reranker.should_refuse(reranked)
        return reranked, refused

    def evaluate_mode(self, mode: RetrievalMode) -> dict[str, Any]:
        """Compute Recall@5, MRR, Refusal Accuracy (%), and Avg Latency (ms) for one mode."""
        answerable_hits = 0
        answerable_total = 0
        reciprocal_ranks: list[float] = []

        unanswerable_refused = 0
        unanswerable_total = 0
        latencies_ms: list[float] = []

        for case in self.queries:
            start = time.perf_counter()
            top5, refused = self._retrieve_top5(case["query"], mode=mode)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            latencies_ms.append(elapsed_ms)

            if case.get("unanswerable"):
                unanswerable_total += 1
                if refused:
                    unanswerable_refused += 1
                continue

            answerable_total += 1
            first_rank: Optional[int] = None
            for rank, chunk in enumerate(top5, start=1):
                if self._is_relevant(chunk, case):
                    first_rank = rank
                    break

            if first_rank is not None:
                answerable_hits += 1
                reciprocal_ranks.append(1.0 / first_rank)
            else:
                reciprocal_ranks.append(0.0)

        recall_at_5 = (answerable_hits / answerable_total) if answerable_total else 0.0
        mrr = (sum(reciprocal_ranks) / len(reciprocal_ranks)) if reciprocal_ranks else 0.0
        refusal_acc = (
            (unanswerable_refused / unanswerable_total) * 100.0
            if unanswerable_total
            else 0.0
        )
        avg_latency = (sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0.0

        return {
            "Mode": mode,
            "Recall@5": round(recall_at_5, 4),
            "MRR": round(mrr, 4),
            "Refusal Accuracy (%)": round(refusal_acc, 1),
            "Avg Latency (ms)": round(avg_latency, 2),
        }

    def run(self) -> pd.DataFrame:
        """Evaluate all three retrieval modes and return a summary DataFrame."""
        modes: list[RetrievalMode] = ["vector_only", "hybrid_rrf", "hybrid_rerank"]
        rows = [self.evaluate_mode(mode) for mode in modes]
        return pd.DataFrame(rows)


def main() -> None:
    """Index the built-in corpus if needed and print the 3-way evaluation table."""
    retriever = HybridRetriever(
        chroma_dir=settings.chroma_dir,
        embedding_model=settings.embedding_model,
    )
    ingestor = DocumentIngestor(retriever=retriever)
    ingestor.ingest_corpus()

    reranker = CrossReranker(
        model_name=settings.reranker_model,
        threshold=settings.rerank_threshold,
    )
    evaluator = RAGEvaluator(retriever=retriever, reranker=reranker)
    df = evaluator.run()

    print("\n=== hybrid-rag-eval 3-Way Retrieval Benchmark (28 Queries) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
