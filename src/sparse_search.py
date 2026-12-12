"""BM25 keyword search on the sparse vectors."""
from __future__ import annotations

from qdrant_client import models

from src.models import SearchHit
from src.qdrant_db import SPARSE_VECTOR, QdrantStore


def bm25_search(
    store: QdrantStore, collection: str, query_vector: models.SparseVector, top_k: int = 20
) -> list[SearchHit]:
    """Only chunks sharing a word with the question are returned, so fewer than top_k is normal."""
    if not query_vector.indices:  # e.g. the question contains only stop words
        return []
    return store.query(collection, query=query_vector, using=SPARSE_VECTOR, limit=top_k)
