"""Configuration loader for hybrid-rag-eval.

Reads runtime settings from `.env` with deterministic defaults so every
module shares one consistent configuration source.
"""

from pathlib import Path
import os
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env without overwriting variables already set in the shell environment.
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)


def _env_str(key: str, default: str) -> str:
    """Return a non-empty environment string or fallback to default."""
    value = os.getenv(key, "").strip()
    return value if value else default


def _env_int(key: str, default: int) -> int:
    """Parse an integer environment variable with a safe fallback."""
    value = os.getenv(key, "").strip()
    return int(value) if value else default


def _env_float(key: str, default: float) -> float:
    """Parse a float environment variable with a safe fallback."""
    value = os.getenv(key, "").strip()
    return float(value) if value else default


class Settings:
    """Plain configuration container populated from .env and defaults."""

    def __init__(self) -> None:
        self.base_dir: Path = BASE_DIR
        self.corpus_dir: Path = BASE_DIR / "data" / "corpus"
        self.upload_dir: Path = BASE_DIR / "data" / "uploads"
        self.chroma_dir: Path = BASE_DIR / "data" / "chroma_db"
        self.chunks_store_path: Path = BASE_DIR / "data" / "chunks_store.json"
        self.frontend_dir: Path = BASE_DIR / "frontend"

        # API keys (optional; missing keys trigger deterministic fallback)
        self.gemini_api_key: str = _env_str("GEMINI_API_KEY", "")
        self.groq_api_key: str = _env_str("GROQ_API_KEY", "")

        # Model defaults
        self.gemini_model: str = _env_str("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.groq_model: str = _env_str("GROQ_MODEL", "qwen/qwen3.8-27b")
        self.embedding_model: str = _env_str("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        self.reranker_model: str = _env_str(
            "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

        # Chunking & retrieval parameters
        self.chunk_size: int = _env_int("CHUNK_SIZE", 500)
        self.chunk_overlap: int = _env_int("CHUNK_OVERLAP", 80)
        self.top_k_candidates: int = _env_int("TOP_K_CANDIDATES", 15)
        self.top_k_final: int = _env_int("TOP_K_FINAL", 4)
        self.rerank_threshold: float = _env_float("RERANK_THRESHOLD", -2.0)

        # Security & validation constants
        self.max_upload_mb: int = _env_int("MAX_UPLOAD_MB", 10)
        self.min_pdf_text_chars: int = 30
        self.allowed_extensions: set[str] = {".pdf", ".md"}

        # RRF smoothing constant & canonical refusal message
        self.rrf_k: int = 60
        self.refusal_message: str = "Insufficient evidence in provided documents."


settings = Settings()
