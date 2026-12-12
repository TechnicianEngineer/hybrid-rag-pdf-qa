import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import errors

from evaluation.make_sample_pdf import PAGES
from evaluation.metrics import answer_is_correct, hit_at_k
from src.answer_generator import NOT_FOUND, GeminiAnswerer, build_prompt, parse_reply
from src.exceptions import GeminiError, GeminiQuotaError, MissingAPIKeyError
from src.logging_config import redact
from src.models import Answer, SearchHit

CHUNKS = [SearchHit(0, 3, "Leave form is HR-LV-07.", 1.0), SearchHit(1, 5, "Other text.", 0.5)]


def reply(answer="HR-LV-07", found=True, pages=(3,)):
    return json.dumps({"answer": answer, "found": found, "source_pages": list(pages)})


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.models = self

    def generate_content(self, **kwargs):
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(text=outcome)


def api_error(code):
    return errors.APIError(code, {"error": {"code": code, "message": "x", "status": "x"}})


def test_valid_reply_and_page_filtering():
    assert parse_reply(reply(pages=(3, 99)), CHUNKS).source_pages == [3]
    assert parse_reply(reply(pages=(99,)), CHUNKS).pages_inferred


def test_not_found_is_exact():
    result = parse_reply(reply("I could not find it", found=False), CHUNKS)
    assert result.text == NOT_FOUND == "Not found in this PDF." and result.source_pages == []


def test_bad_json_raises():
    with pytest.raises(GeminiError):
        parse_reply("not json", CHUNKS)


def test_no_chunks_means_no_api_call():
    assert GeminiAnswerer("", "m", client=FakeClient([])).answer("q", []).text == NOT_FOUND


def test_retry_then_success():
    answerer = GeminiAnswerer("", "m", client=FakeClient([api_error(503), reply()]), retry_delay=0)
    assert answerer.answer("q", CHUNKS).text == "HR-LV-07"


def test_quota_error():
    with pytest.raises(GeminiQuotaError):
        GeminiAnswerer("", "m", client=FakeClient([api_error(429)])).answer("q", CHUNKS)


def test_missing_key():
    with pytest.raises(MissingAPIKeyError):
        GeminiAnswerer("", "m")


def test_prompt_contains_only_chunks_and_question():
    prompt = build_prompt("Which form?", CHUNKS)
    assert 'page="3"' in prompt and prompt.endswith("Question: Which form?")


def test_keys_are_redacted():
    assert "AIza" not in redact("failed with key AIzaSyA1234567890abcdefghijklmnop")


def test_metrics():
    assert hit_at_k(CHUNKS, [5]) and not hit_at_k(CHUNKS, [9])
    question = {"type": "reworded", "expected_keywords": [["two", "2"]]}
    assert answer_is_correct(Answer("Up to 2 days.", True), question)
    assert not answer_is_correct(Answer("25000 rupees", True), question)


def test_question_set_matches_the_sample_document():
    path = Path(__file__).resolve().parent.parent / "evaluation" / "test_questions.json"
    questions = json.loads(path.read_text(encoding="utf-8"))
    assert len(questions) == 20
    for q in questions:
        if q["type"] == "unanswerable":
            assert not q["source_pages"]
            continue
        title, paragraphs = PAGES[q["source_pages"][0] - 1]
        page = Answer(" ".join([title, *paragraphs]), True)
        # Every expected keyword group must really be on the stated source page
        assert answer_is_correct(page, q), q["id"]
