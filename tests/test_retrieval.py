import pytest

from src.exceptions import RetrievalError
from src.hybrid_search import search_all
from src.indexer import index_pdf
from src.models import SearchHit
from src.rrf import reciprocal_rank_fusion, rrf_score


def hits(*ids):
    return [SearchHit(i, 1, "t", 0.0) for i in ids]


def test_rrf_matches_synopsis_example():
    # A: ranks 2 and 2, B: rank 1 in similarity only, C: rank 3 in BM25 only
    a, b, c = 10, 11, 12
    fused = reciprocal_rank_fusion([hits(b, a), hits(99, a, c)], k=60, limit=10)
    scores = dict(fused)
    assert fused[0][0] == a
    assert scores[a] == pytest.approx(2 / 62)
    assert scores[b] == pytest.approx(1 / 61)
    assert scores[c] == pytest.approx(1 / 63)
    assert len(fused) == len(scores) == 4  # no duplicate chunks


def test_duplicate_within_one_list_counts_once():
    assert reciprocal_rank_fusion([hits(1, 1)], k=60) == [(1, pytest.approx(1 / 61))]


def test_indexing_is_not_duplicated(sample_pdf, settings, store, dense, sparse):
    first = index_pdf(sample_pdf, "s.pdf", settings, store, dense, sparse)
    second = index_pdf(sample_pdf, "renamed.pdf", settings, store, dense, sparse)
    assert not first.already_indexed and second.already_indexed
    assert first.collection == second.collection
    assert store.count(first.collection) == first.chunk_count


def test_three_searches(sample_pdf, settings, store, dense, sparse):
    report = index_pdf(sample_pdf, "s.pdf", settings, store, dense, sparse)
    assert report.chunk_count > 20
    results = search_all("What does error code E-217 mean?", report.collection, settings, store, dense, sparse)
    assert len(results.dense) == 20
    assert 0 < len(results.bm25) <= 20
    assert len(results.hybrid) == 4
    assert len({h.chunk_index for h in results.hybrid}) == 4
    for hit in results.hybrid:  # Qdrant's score equals the formula computed by hand
        assert hit.score == pytest.approx(rrf_score([hit.dense_rank, hit.bm25_rank], 60), rel=1e-6)


def test_no_keyword_match_gives_empty_bm25(sample_pdf, settings, store, dense, sparse):
    report = index_pdf(sample_pdf, "s.pdf", settings, store, dense, sparse)
    results = search_all("zzzqqq xylophonic", report.collection, settings, store, dense, sparse)
    assert results.bm25 == []
    assert len(results.hybrid) == 4


def test_empty_question(settings, store, dense, sparse):
    with pytest.raises(RetrievalError):
        search_all("  ", "none", settings, store, dense, sparse)
