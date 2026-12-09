"""Pydantic data contracts shared across ingestion, retrieval, and FastAPI."""

from typing import Literal, Optional
from pydantic import BaseModel, Field


RetrievalMode = Literal["vector_only", "hybrid_rrf", "hybrid_rerank"]


class ChunkRecord(BaseModel):
    """Canonical chunk stored in chunks_store.json and indexed in Chroma + BM25."""

    chunk_id: str
    doc_id: str
    page_num: int
    chunk_index: int
    text: str


class RetrievedChunk(BaseModel):
    """Chunk enriched with retrieval and reranking diagnostic scores."""

    chunk_id: str
    doc_id: str
    page_num: int
    chunk_index: int
    text: str
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None


class AskRequest(BaseModel):
    """Validated query payload for POST /api/ask."""

    query: str = Field(..., min_length=3, max_length=500)
    mode: RetrievalMode = "hybrid_rerank"


class SourceEvidence(BaseModel):
    """Evidence card returned to the UI/API caller with exact citation & scores."""

    chunk_id: str
    doc_id: str
    page_num: int
    citation: str
    text: str
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None


class AskResponse(BaseModel):
    """Response payload for POST /api/ask."""

    answer: str
    refused: bool
    mode: str
    provider_used: str
    latency_ms: float
    sources: list[SourceEvidence]


class DocumentInfo(BaseModel):
    """Summary entry for an indexed document."""

    doc_id: str
    pages: int
    chunks: int


class DocumentsResponse(BaseModel):
    """Response payload for GET /api/documents."""

    documents: list[DocumentInfo]


class UploadResponse(BaseModel):
    """Response payload for POST /api/upload."""

    doc_id: str
    pages: int
    chunks_added: int


class HealthResponse(BaseModel):
    """Response payload for GET /api/health."""

    status: str
    indexed_docs: int
    indexed_chunks: int
