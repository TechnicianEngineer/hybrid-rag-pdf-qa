"""Plain data objects passed between modules."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PageText:
    page_number: int  # 1-based position in the PDF file
    text: str


@dataclass(frozen=True)
class ExtractionResult:
    pages: list[PageText]
    total_pages: int
    empty_pages: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class Chunk:
    chunk_index: int
    page_number: int
    text: str


@dataclass(frozen=True)
class SearchHit:
    chunk_index: int
    page_number: int
    text: str
    score: float


@dataclass(frozen=True)
class HybridHit(SearchHit):
    dense_rank: int | None = None  # None means "not in that list"
    bm25_rank: int | None = None


@dataclass(frozen=True)
class SearchResults:
    dense: list[SearchHit]
    bm25: list[SearchHit]
    hybrid: list[HybridHit]


@dataclass(frozen=True)
class IndexReport:
    collection: str
    filename: str
    total_pages: int
    text_pages: int
    empty_pages: list[int]
    chunk_count: int
    stored_points: int
    already_indexed: bool


@dataclass(frozen=True)
class Answer:
    text: str
    found: bool
    source_pages: list[int] = field(default_factory=list)
    pages_inferred: bool = False  # True when the model gave no valid page numbers
