"""Stage B retrieval: similarity top 20, BM25 top 20 and Qdrant RRF best 4."""
from __future__ import annotations

from qdrant_client import models

from src.config import Settings
from src.dense_search import dense_search
from src.embeddings import DenseEncoder, SparseEncoder
from src.exceptions import RetrievalError
from src.models import HybridHit, SearchResults
from src.qdrant_db import DENSE_VECTOR, SPARSE_VECTOR, QdrantStore
from src.rrf import ranks_by_chunk
from src.sparse_search import bm25_search


def hybrid_search(
    store: QdrantStore,
    collection: str,
    dense_vector: list[float],
    sparse_vector: models.SparseVector,
    top_k: int = 20,
    final_k: int = 4,
    rrf_k: int = 60,
):
    """Let Qdrant prefetch both top-k lists and fuse them with RRF.

    Qdrant counts ranks from 0 (score = 1 / (k + position)). Passing rrf_k + 1 gives
    exactly 1 / (rrf_k + rank) with ranks counted from 1, as in the project synopsis.
    """
    prefetch = [models.Prefetch(query=dense_vector, using=DENSE_VECTOR, limit=top_k,
                                params=models.SearchParams(exact=True))]
    if sparse_vector.indices:
        prefetch.append(models.Prefetch(query=sparse_vector, using=SPARSE_VECTOR, limit=top_k))
    return store.query(
        collection,
        prefetch=prefetch,
        query=models.RrfQuery(rrf=models.Rrf(k=rrf_k + 1)),
        limit=final_k,
    )


def search_all(
    question: str,
    collection: str,
    settings: Settings,
    store: QdrantStore,
    dense: DenseEncoder,
    sparse: SparseEncoder,
) -> SearchResults:
    """Run the three retrieval methods for one question."""
    question = question.strip()
    if not question:
        raise RetrievalError("Please type a question.")
    if not store.exists(collection):
        raise RetrievalError("This PDF is no longer indexed in Qdrant. Upload it again.")

    dense_vector = dense.embed_query(question)
    sparse_vector = sparse.embed_query(question)

    similar = dense_search(store, collection, dense_vector, settings.top_k)
    keyword = bm25_search(store, collection, sparse_vector, settings.top_k)
    fused = hybrid_search(
        store, collection, dense_vector, sparse_vector, settings.top_k, settings.final_k, settings.rrf_k
    )

    dense_ranks, bm25_ranks = ranks_by_chunk(similar), ranks_by_chunk(keyword)
    hybrid = [
        HybridHit(
            chunk_index=h.chunk_index,
            page_number=h.page_number,
            text=h.text,
            score=h.score,
            dense_rank=dense_ranks.get(h.chunk_index),
            bm25_rank=bm25_ranks.get(h.chunk_index),
        )
        for h in fused
    ]
    return SearchResults(dense=similar, bm25=keyword, hybrid=hybrid)
