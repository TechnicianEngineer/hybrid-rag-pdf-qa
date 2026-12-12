"""Create the shared objects used by the app, the CLI and the evaluation script."""
from __future__ import annotations

from dataclasses import dataclass

from src.config import Settings
from src.embeddings import DenseEncoder, SparseEncoder
from src.qdrant_db import QdrantStore


@dataclass
class Services:
    store: QdrantStore
    dense: DenseEncoder
    sparse: SparseEncoder


def build_services(settings: Settings) -> Services:
    """Check Qdrant first (fast), then load the two local models."""
    store = QdrantStore(settings.qdrant_url, settings.qdrant_api_key)
    store.check_connection()
    return Services(
        store=store,
        dense=DenseEncoder(settings.embedding_model, settings.embedding_dim, settings.query_instruction),
        sparse=SparseEncoder(settings.bm25_model, settings.bm25_avg_len),
    )
