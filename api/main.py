"""FastAPI backend for hybrid-rag-eval with lifespan startup and upload security."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from rag.config import settings
from rag.ingestor import DocumentIngestor, UploadValidationError
from rag.llm_client import LLMRouter
from rag.models import (
    AskRequest,
    AskResponse,
    DocumentsResponse,
    HealthResponse,
    UploadResponse,
)
from rag.pipeline import HybridRAGPipeline
from rag.reranker import CrossReranker
from rag.retriever import HybridRetriever


def create_app(
    ingestor: Optional[DocumentIngestor] = None,
    pipeline: Optional[HybridRAGPipeline] = None,
    frontend_dir: Path = settings.frontend_dir,
) -> FastAPI:
    """Create and configure the FastAPI app (supports dependency injection in tests)."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if getattr(application.state, "pipeline", None) is None:
            retriever = HybridRetriever()
            reranker = CrossReranker()
            active_ingestor = ingestor if ingestor is not None else DocumentIngestor(retriever=retriever)
            if active_ingestor.retriever is None:
                active_ingestor.attach_retriever(retriever)
            active_ingestor.ingest_corpus()

            application.state.ingestor = active_ingestor
            application.state.retriever = retriever
            application.state.reranker = reranker
            application.state.pipeline = HybridRAGPipeline(
                retriever=retriever,
                reranker=reranker,
                llm_router=LLMRouter(),
            )
        yield

    application = FastAPI(
        title="hybrid-rag-eval",
        description="Hybrid Dense + BM25 + Cross-Encoder Reranked RAG & Evaluation Engine",
        version="1.0.0",
        lifespan=lifespan,
    )

    if ingestor is not None:
        application.state.ingestor = ingestor
    if pipeline is not None:
        application.state.pipeline = pipeline

    @application.get("/", response_class=HTMLResponse)
    def serve_frontend():
        index_path = Path(frontend_dir) / "index.html"
        if index_path.exists():
            return FileResponse(index_path)
        return HTMLResponse("<h1>hybrid-rag-eval</h1><p>Frontend not found.</p>")

    @application.get("/api/health", response_model=HealthResponse)
    def health(request: Request):
        active_ingestor: DocumentIngestor = request.app.state.ingestor
        docs = active_ingestor.list_documents()
        chunks = active_ingestor.load_chunks()
        return HealthResponse(
            status="ok",
            indexed_docs=len(docs),
            indexed_chunks=len(chunks),
        )

    @application.get("/api/documents", response_model=DocumentsResponse)
    def list_documents(request: Request):
        active_ingestor: DocumentIngestor = request.app.state.ingestor
        return DocumentsResponse(documents=active_ingestor.list_documents())

    @application.post("/api/upload", response_model=UploadResponse)
    async def upload_document(request: Request, file: UploadFile = File(...)):
        active_ingestor: DocumentIngestor = request.app.state.ingestor
        max_bytes = active_ingestor.max_upload_bytes

        # Read at most max_bytes + 1 so oversized uploads fail fast without buffering
        # multi-gigabyte payloads in memory.
        raw_bytes = await file.read(max_bytes + 1)
        if len(raw_bytes) > max_bytes:
            max_mb = max_bytes // (1024 * 1024)
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum upload size of {max_mb} MB.",
            )

        try:
            return active_ingestor.ingest_upload(
                filename=file.filename or "",
                raw_bytes=raw_bytes,
            )
        except UploadValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    @application.post("/api/ask", response_model=AskResponse)
    def ask_question(request: Request, payload: AskRequest):
        active_pipeline: HybridRAGPipeline = request.app.state.pipeline
        return active_pipeline.ask(query=payload.query, mode=payload.mode)

    return application


app = create_app()
