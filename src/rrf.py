"""Reciprocal Rank Fusion written out in Python.

    score(chunk) = sum over the lists containing the chunk of 1 / (k + rank)

rank starts at 1 and k = 60. Only positions are used, never raw scores, because cosine
similarity and BM25 scores are on different scales. A chunk found by both searches
appears once in the output, with both contributions added.

The application lets Qdrant do the fusion (see hybrid_search.py). This module computes the
same numbers independently, so the result can be checked and explained.
"""
from __future__ import annotations

from src.models import SearchHit


def ranks_by_chunk(hits: list[SearchHit]) -> dict[int, int]:
    """Map chunk_index to its best (first) 1-based rank in a result list."""
    ranks: dict[int, int] = {}
    for rank, hit in enumerate(hits, start=1):
        ranks.setdefault(hit.chunk_index, rank)
    return ranks


def rrf_score(ranks: list[int | None], k: int = 60) -> float:
    return sum(1.0 / (k + rank) for rank in ranks if rank is not None)


def reciprocal_rank_fusion(
    result_lists: list[list[SearchHit]], k: int = 60, limit: int = 4
) -> list[tuple[int, float]]:
    """Return (chunk_index, score) pairs, best first; ties break by chunk_index."""
    scores: dict[int, float] = {}
    for hits in result_lists:
        for chunk_index, rank in ranks_by_chunk(hits).items():
            scores[chunk_index] = scores.get(chunk_index, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
