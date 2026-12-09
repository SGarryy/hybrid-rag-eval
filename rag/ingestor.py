"""Document ingestion, validation, chunking, and canonical store persistence."""

import io
import json
from pathlib import Path
import re
import threading
from typing import Any, Optional
import uuid

from pypdf import PdfReader

from rag.config import settings
from rag.models import ChunkRecord, DocumentInfo, UploadResponse


class UploadValidationError(Exception):
    """Raised when an uploaded file fails security, format, or text checks."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class DocumentIngestor:
    """Parses .pdf/.md files, chunks text, and keeps chunks_store.json synced."""

    def __init__(
        self,
        corpus_dir: Optional[Path] = None,
        upload_dir: Optional[Path] = None,
        chunks_store_path: Optional[Path] = None,
        chunk_size: int = settings.chunk_size,
        chunk_overlap: int = settings.chunk_overlap,
        max_upload_mb: int = settings.max_upload_mb,
        min_pdf_chars: int = settings.min_pdf_text_chars,
        retriever: Any = None,
    ) -> None:
        self.corpus_dir = Path(corpus_dir or settings.corpus_dir)
        self.upload_dir = Path(upload_dir or settings.upload_dir)
        self.chunks_store_path = Path(chunks_store_path or settings.chunks_store_path)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_upload_bytes = max_upload_mb * 1024 * 1024
        self.min_pdf_chars = min_pdf_chars
        self.retriever = retriever

        # Serializes chunks_store.json writes, ChromaDB upserts, and BM25 rebuilds
        # so concurrent /api/upload requests cannot corrupt shared index state.
        self._lock = threading.Lock()

    def attach_retriever(self, retriever: Any) -> None:
        """Attach a HybridRetriever instance for dual-index synchronization."""
        self.retriever = retriever

    def sanitize_filename(self, filename: str) -> str:
        """Strip directory traversal segments and verify allowed extensions."""
        if not filename or "\x00" in filename:
            raise UploadValidationError("Invalid or empty filename.", status_code=400)

        # Normalize backslashes before Path(...).name so Windows-style traversal
        # payloads (e.g. "..\\..\\evil.md") are stripped cleanly on any OS.
        clean_name = Path(filename.replace("\\", "/")).name.strip()
        if not clean_name or clean_name in {".", ".."}:
            raise UploadValidationError("Invalid filename after sanitization.", status_code=400)

        ext = Path(clean_name).suffix.lower()
        if ext not in settings.allowed_extensions:
            raise UploadValidationError(
                f"Unsupported file extension '{ext}'. Only .pdf and .md are allowed.",
                status_code=400,
            )
        return clean_name

    def validate_size(self, raw_bytes: bytes) -> None:
        """Enforce non-empty payloads and the configured MAX_UPLOAD_MB ceiling."""
        if len(raw_bytes) == 0:
            raise UploadValidationError("Uploaded file is empty.", status_code=400)
        if len(raw_bytes) > self.max_upload_bytes:
            max_mb = self.max_upload_bytes // (1024 * 1024)
            raise UploadValidationError(
                f"File exceeds maximum upload size of {max_mb} MB.",
                status_code=413,
            )

    def extract_pages(self, filename: str, raw_bytes: bytes) -> list[tuple[int, str]]:
        """Extract 1-indexed (page_num, text) tuples from .pdf or .md bytes."""
        ext = Path(filename).suffix.lower()

        if ext == ".pdf":
            # Verify the PDF magic header so renamed non-PDF files are rejected early.
            if not raw_bytes.startswith(b"%PDF-"):
                raise UploadValidationError(
                    "Invalid PDF file: missing %PDF- magic header.",
                    status_code=400,
                )
            try:
                reader = PdfReader(io.BytesIO(raw_bytes))
            except Exception as exc:
                raise UploadValidationError(
                    f"Failed to parse PDF file: {exc}",
                    status_code=400,
                ) from exc

            pages: list[tuple[int, str]] = []
            total_chars = 0
            for idx, page in enumerate(reader.pages, start=1):
                page_text = (page.extract_text() or "").strip()
                if page_text:
                    pages.append((idx, page_text))
                    total_chars += len(page_text)

            # Reject image-only/scanned PDFs that yield fewer than 30 selectable chars
            # instead of polluting the vector and BM25 indexes with empty text.
            if total_chars < self.min_pdf_chars:
                raise UploadValidationError(
                    "PDF contains fewer than 30 characters of selectable text "
                    "(image-only/scanned PDFs are not supported).",
                    status_code=400,
                )
            return pages

        if ext == ".md":
            text = raw_bytes.decode("utf-8", errors="replace").strip()
            if not text:
                raise UploadValidationError("Markdown file has no readable text.", status_code=400)
            return [(1, text)]

        raise UploadValidationError(f"Unsupported extension '{ext}'.", status_code=400)

    def chunk_text(self, text: str) -> list[str]:
        """Split text into overlapping chunks (~500 chars, ~80 overlap) at natural boundaries."""
        normalized = re.sub(r"\r\n?", "\n", text).strip()
        normalized = re.sub(r"\n{3,}", "\n\n", normalized)
        if not normalized:
            return []

        if len(normalized) <= self.chunk_size:
            return [normalized]

        chunks: list[str] = []
        start = 0
        text_len = len(normalized)

        while start < text_len:
            if text_len - start <= self.chunk_size:
                tail = normalized[start:].strip()
                if tail:
                    chunks.append(tail)
                break

            hard_end = start + self.chunk_size
            min_split = start + (self.chunk_size // 2)
            split_pos = hard_end

            # Prefer breaking at paragraph, line, sentence, or word boundaries so
            # identifiers like ERR_409_CONFLICT are not sliced mid-token.
            for sep in ("\n\n", "\n", ". ", "! ", "? ", " "):
                candidate = normalized.rfind(sep, min_split, hard_end)
                if candidate != -1:
                    split_pos = candidate + len(sep)
                    break

            piece = normalized[start:split_pos].strip()
            if piece:
                chunks.append(piece)

            next_start = max(start + 1, split_pos - self.chunk_overlap)
            # Snap forward to whitespace if overlap lands inside a word/identifier.
            if next_start > 0 and next_start < text_len and not normalized[next_start - 1].isspace():
                ws_pos = normalized.find(" ", next_start, min(text_len, next_start + 25))
                if ws_pos != -1:
                    next_start = ws_pos + 1
            start = next_start

        return chunks

    def build_chunks(self, doc_id: str, pages: list[tuple[int, str]]) -> list[ChunkRecord]:
        """Convert extracted pages into canonical ChunkRecord objects."""
        records: list[ChunkRecord] = []
        for page_num, page_text in pages:
            for chunk_idx, chunk_str in enumerate(self.chunk_text(page_text)):
                records.append(
                    ChunkRecord(
                        chunk_id=f"{doc_id}::p{page_num}::c{chunk_idx}",
                        doc_id=doc_id,
                        page_num=page_num,
                        chunk_index=chunk_idx,
                        text=chunk_str,
                    )
                )
        return records

    def save_upload_file(self, clean_name: str, raw_bytes: bytes) -> Path:
        """Save validated upload bytes with a UUID prefix and path-containment check."""
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        upload_root = self.upload_dir.resolve()
        stored_name = f"{uuid.uuid4().hex[:8]}_{clean_name}"
        target_path = (upload_root / stored_name).resolve()

        # Defense-in-depth containment check to block any residual path escape.
        if target_path.parent != upload_root:
            raise UploadValidationError("Resolved upload path escaped upload directory.", status_code=400)

        target_path.write_bytes(raw_bytes)
        return target_path

    def _read_store_unlocked(self) -> list[ChunkRecord]:
        """Read canonical chunk records from chunks_store.json (caller holds _lock)."""
        if not self.chunks_store_path.exists():
            return []
        raw = json.loads(self.chunks_store_path.read_text(encoding="utf-8"))
        return [ChunkRecord(**item) for item in raw]

    def _write_store_unlocked(self, chunks: list[ChunkRecord]) -> None:
        """Persist canonical chunk records atomically to chunks_store.json (caller holds _lock)."""
        self.chunks_store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [chunk.model_dump() for chunk in chunks]
        tmp_path = self.chunks_store_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(self.chunks_store_path)

    def load_chunks(self) -> list[ChunkRecord]:
        """Thread-safely load all persisted chunks."""
        with self._lock:
            return self._read_store_unlocked()

    def ingest_upload(self, filename: str, raw_bytes: bytes) -> UploadResponse:
        """Validate, save, chunk, persist, and dual-index a user-uploaded document."""
        clean_name = self.sanitize_filename(filename)
        self.validate_size(raw_bytes)
        pages = self.extract_pages(clean_name, raw_bytes)

        saved_path = self.save_upload_file(clean_name, raw_bytes)
        doc_id = saved_path.name
        new_chunks = self.build_chunks(doc_id=doc_id, pages=pages)

        with self._lock:
            existing_chunks = self._read_store_unlocked()
            all_chunks = existing_chunks + new_chunks
            self._write_store_unlocked(all_chunks)
            if self.retriever is not None:
                self.retriever.index_chunks(new_chunks=new_chunks, all_chunks=all_chunks)

        return UploadResponse(
            doc_id=doc_id,
            pages=len(pages),
            chunks_added=len(new_chunks),
        )

    def ingest_corpus(self) -> list[ChunkRecord]:
        """Index any unindexed files from data/corpus/ and sync retriever state."""
        with self._lock:
            existing_chunks = self._read_store_unlocked()
            indexed_doc_ids = {chunk.doc_id for chunk in existing_chunks}
            newly_added: list[ChunkRecord] = []

            if self.corpus_dir.exists():
                corpus_files = sorted(
                    p for p in self.corpus_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in settings.allowed_extensions
                )
                for file_path in corpus_files:
                    if file_path.name in indexed_doc_ids:
                        continue
                    pages = self.extract_pages(file_path.name, file_path.read_bytes())
                    newly_added.extend(self.build_chunks(doc_id=file_path.name, pages=pages))

            all_chunks = existing_chunks + newly_added
            if newly_added or not self.chunks_store_path.exists():
                self._write_store_unlocked(all_chunks)

            if self.retriever is not None:
                # Pass newly_added for Chroma incremental upsert and all_chunks for BM25
                # (or full sync if Chroma is empty on a fresh data/chroma_db/).
                self.retriever.sync_from_store(all_chunks=all_chunks, new_chunks=newly_added)

            return all_chunks

    def list_documents(self) -> list[DocumentInfo]:
        """Return per-document page and chunk counts from the canonical store."""
        chunks = self.load_chunks()
        by_doc: dict[str, dict[str, Any]] = {}
        for chunk in chunks:
            entry = by_doc.setdefault(chunk.doc_id, {"pages": set(), "chunks": 0})
            entry["pages"].add(chunk.page_num)
            entry["chunks"] += 1

        return [
            DocumentInfo(
                doc_id=doc_id,
                pages=len(meta["pages"]),
                chunks=meta["chunks"],
            )
            for doc_id, meta in sorted(by_doc.items())
        ]
