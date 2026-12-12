"""Evaluation metrics (pure functions)."""
from __future__ import annotations

import re

from src.answer_generator import NOT_FOUND
from src.models import Answer, SearchHit


def hit_at_k(hits: list[SearchHit], expected_pages: list[int], k: int = 4) -> bool:
    """True when a correct source page is among the first k results."""
    return any(h.page_number in expected_pages for h in hits[:k])


def reciprocal_rank(hits: list[SearchHit], expected_pages: list[int]) -> float:
    """1/rank of the first correct page; 0 when it never appears."""
    for rank, hit in enumerate(hits, start=1):
        if hit.page_number in expected_pages:
            return 1.0 / rank
    return 0.0


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


def _contains(text: str, phrase: str) -> bool:
    phrase = _normalise(phrase)
    # Numbers and short words must match whole tokens ("2" must not match "25000").
    if len(phrase) <= 4 or phrase.isdigit():
        return re.search(rf"(?<![\w,]){re.escape(phrase)}(?![\w]|,\d)", text) is not None
    return phrase in text


def answer_is_correct(answer: Answer, question: dict) -> bool:
    """Unanswerable: exact refusal. Answerable: every keyword group matches."""
    if question["type"] == "unanswerable":
        return answer.text == NOT_FOUND
    if not answer.found:
        return False
    text = _normalise(answer.text)
    return all(any(_contains(text, option) for option in group) for group in question["expected_keywords"])


def citation_is_correct(answer: Answer, expected_pages: list[int]) -> bool:
    """The model itself must cite at least one expected page."""
    return answer.found and not answer.pages_inferred and bool(set(answer.source_pages) & set(expected_pages))
