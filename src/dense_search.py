"""Similarity (meaning) search: cosine similarity on the BGE vectors."""
from __future__ import annotations

from qdrant_client import models

from src.models import SearchHit
from src.qdrant_db import DENSE_VECTOR, QdrantStore


def dense_search(store: QdrantStore, collection: str, query_vector: list[float], top_k: int = 20) -> list[SearchHit]:
    return store.query(
        collection,
        query=query_vector,
        using=DENSE_VECTOR,
        limit=top_k,
        search_params=models.SearchParams(exact=True),
    )
