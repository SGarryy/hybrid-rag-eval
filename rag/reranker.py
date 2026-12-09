"""Cross-Encoder second-stage reranker and early hallucination-refusal gate."""

from typing import Any, Optional

from sentence_transformers import CrossEncoder

from rag.config import settings
from rag.models import RetrievedChunk


class CrossReranker:
    """Scores (query, chunk) pairs with a local MS-MARCO Cross-Encoder."""

    def __init__(
        self,
        model_name: str = settings.reranker_model,
        threshold: float = settings.rerank_threshold,
        model: Optional[Any] = None,
    ) -> None:
        self.model_name = model_name
        self.threshold = threshold
        self.model = model if model is not None else CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = settings.top_k_final,
    ) -> list[RetrievedChunk]:
        """Rescore RRF candidates pairwise and return the top_k highest logits."""
        if not candidates:
            return []

        pairs = [(query, chunk.text) for chunk in candidates]
        raw_scores = self.model.predict(pairs)

        rescored: list[RetrievedChunk] = []
        for chunk, score in zip(candidates, raw_scores):
            rescored.append(
                chunk.model_copy(update={"rerank_score": round(float(score), 6)})
            )

        rescored.sort(
            key=lambda item: (item.rerank_score if item.rerank_score is not None else -1e9, item.chunk_id),
            reverse=True,
        )
        return rescored[:top_k]

    def should_refuse(self, reranked_chunks: list[RetrievedChunk]) -> bool:
        """Gate out-of-scope queries before LLM generation to prevent hallucinations.

        MS-MARCO MiniLM outputs raw uncalibrated logits where relevant passages
        typically score above 0 and out-of-scope passages consistently fall below
        -2.0. Short-circuiting when top_score < -2.0 stops the LLM from trying
        to fabricate an answer from weakly related context.
        """
        if not reranked_chunks:
            return True
        top_score = reranked_chunks[0].rerank_score
        if top_score is None:
            return True
        return top_score < self.threshold
