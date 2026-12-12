"""Application settings, read only from runtime environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from src.exceptions import ConfigError

def _int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a whole number, got '{raw}'.") from exc
    if value < minimum:
        raise ConfigError(f"{name} must be at least {minimum}.")
    return value


def _str(name: str, default: str = "") -> str:
    return os.getenv(name, "").strip() or default


@dataclass(frozen=True)
class Settings:
    """All tunable values in one place. Secrets are hidden from repr()."""

    gemini_api_key: str = field(default="", repr=False)
    gemini_model: str = "gemini-3.5-flash-lite"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = field(default="", repr=False)
    collection_prefix: str = "pdfqa"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    query_instruction: str = "Represent this sentence for searching relevant passages: "
    bm25_model: str = "Qdrant/bm25"
    bm25_avg_len: int = 130
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 20
    final_k: int = 4
    rrf_k: int = 60
    max_pdf_mb: int = 20
    max_pdf_pages: int = 500
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        if self.chunk_overlap >= self.chunk_size:
            raise ConfigError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        if self.final_k > self.top_k:
            raise ConfigError("FINAL_K cannot be larger than TOP_K.")


def load_settings() -> Settings:
    """Build settings exclusively from environment variables and safe defaults."""
    d = Settings()
    return Settings(
        gemini_api_key=_str("GEMINI_API_KEY"),
        gemini_model=_str("GEMINI_MODEL", d.gemini_model),
        qdrant_url=_str("QDRANT_URL", d.qdrant_url),
        qdrant_api_key=_str("QDRANT_API_KEY"),
        collection_prefix=_str("COLLECTION_PREFIX", d.collection_prefix),
        embedding_model=_str("EMBEDDING_MODEL", d.embedding_model),
        embedding_dim=_int("EMBEDDING_DIM", d.embedding_dim),
        bm25_model=_str("BM25_MODEL", d.bm25_model),
        bm25_avg_len=_int("BM25_AVG_LEN", d.bm25_avg_len),
        chunk_size=_int("CHUNK_SIZE", d.chunk_size, 100),
        chunk_overlap=_int("CHUNK_OVERLAP", d.chunk_overlap, 0),
        top_k=_int("TOP_K", d.top_k),
        final_k=_int("FINAL_K", d.final_k),
        rrf_k=_int("RRF_K", d.rrf_k),
        max_pdf_mb=_int("MAX_PDF_MB", d.max_pdf_mb),
        max_pdf_pages=_int("MAX_PDF_PAGES", d.max_pdf_pages),
        log_level=_str("LOG_LEVEL", d.log_level).upper(),
    )
