"""Measure Top-4 page accuracy of the three searches and the correctness of answers.

    python -m evaluation.evaluate                  retrieval + Gemini answers (20 calls)
    python -m evaluation.evaluate --skip-answers   retrieval only, no Gemini needed

Use your own document with --pdf and --questions (same JSON format).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from evaluation.metrics import answer_is_correct, citation_is_correct, hit_at_k, reciprocal_rank
from src.answer_generator import GeminiAnswerer
from src.config import Settings, load_settings
from src.exceptions import AppError, GeminiError, GeminiQuotaError
from src.hybrid_search import search_all
from src.indexer import index_pdf
from src.logging_config import setup_logging
from src.services import Services, build_services

HERE = Path(__file__).resolve().parent
METHODS = {"dense": "Similarity", "bm25": "BM25", "hybrid": "Hybrid RRF"}


def load_questions(path: Path) -> list[dict]:
    questions = json.loads(path.read_text(encoding="utf-8"))
    required = {"id", "type", "question", "expected_answer", "expected_keywords", "source_pages"}
    for item in questions:
        if not required <= item.keys():
            raise ValueError(f"Question {item.get('id', '?')} is missing fields: {required - item.keys()}")
    return questions


def run(
    settings: Settings,
    services: Services,
    pdf: Path,
    questions: list[dict],
    answerer: GeminiAnswerer | None,
    delay: float = 0.0,
) -> list[dict]:
    report = index_pdf(pdf.read_bytes(), pdf.name, settings, services.store, services.dense, services.sparse)
    rows = []
    for q in questions:
        results = search_all(q["question"], report.collection, settings, services.store, services.dense, services.sparse)
        row: dict = {"id": q["id"], "type": q["type"], "question": q["question"], "retrieval": {}}
        if q["source_pages"]:
            for key in METHODS:
                hits = getattr(results, key)
                row["retrieval"][key] = {
                    "top4_pages": [h.page_number for h in hits[:4]],
                    "hit@4": hit_at_k(hits, q["source_pages"]),
                    "rr": round(reciprocal_rank(hits[:4], q["source_pages"]), 3),
                }
        if answerer is not None:
            try:
                answer = answerer.answer(q["question"], results.hybrid)
                row["answer"] = answer.text
                row["cited_pages"] = answer.source_pages
                row["answer_correct"] = answer_is_correct(answer, q)
                if q["source_pages"]:
                    row["citation_correct"] = citation_is_correct(answer, q["source_pages"])
            except GeminiQuotaError as exc:
                print(f"{exc}\nStopping Gemini calls; remaining answers are not counted.")
                row["error"] = str(exc)
                answerer = None
            except GeminiError as exc:
                row["error"] = str(exc)
            time.sleep(delay)
        print(f"{q['id']} done")
        rows.append(row)
    return rows


def _ratio(values: list[bool]) -> str:
    return f"{sum(values)}/{len(values)} ({100 * sum(values) / len(values):.0f}%)" if values else "not run"


def summarise(rows: list[dict]) -> str:
    answerable = [r for r in rows if r["retrieval"]]
    types = sorted({r["type"] for r in answerable})
    lines = [
        "# Evaluation results",
        "",
        f"Run on {datetime.now():%Y-%m-%d %H:%M}",
        "",
        "## Correct source page in the Top 4",
        "",
        "| Method | " + " | ".join(["All answerable", *types]) + " | MRR@4 |",
        "|---" * (len(types) + 3) + "|",
    ]
    for key, name in METHODS.items():
        cells = [_ratio([r["retrieval"][key]["hit@4"] for r in answerable])]
        cells += [_ratio([r["retrieval"][key]["hit@4"] for r in answerable if r["type"] == t]) for t in types]
        mrr = sum(r["retrieval"][key]["rr"] for r in answerable) / len(answerable) if answerable else 0
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {mrr:.3f} |")
    judged = [r for r in rows if "answer_correct" in r]
    lines += [
        "",
        "## Final answers (Gemini, from Hybrid RRF chunks)",
        "",
        f"- Answers judged: {len(judged)} of {len(rows)}",
        f"- Correct answers: {_ratio([r['answer_correct'] for r in judged])}",
        f"- Unanswerable questions refused correctly: {_ratio([r['answer_correct'] for r in judged if r['type'] == 'unanswerable'])}",
        f"- Correct page cited: {_ratio([r['citation_correct'] for r in judged if 'citation_correct' in r])}",
        "",
        "Keyword matching is a screening check. Read the answers in the JSON file to confirm them.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answers")
    parser.add_argument("--pdf", type=Path, default=HERE / "sample_handbook.pdf")
    parser.add_argument("--questions", type=Path, default=HERE / "test_questions.json")
    parser.add_argument("--skip-answers", action="store_true")
    parser.add_argument("--delay", type=float, default=7.0, help="seconds between Gemini calls (rate limit)")
    args = parser.parse_args()
    try:
        settings = load_settings()
        setup_logging(settings.log_level)
        if not args.pdf.is_file():
            print(f"PDF not found: {args.pdf}. Run: python -m evaluation.make_sample_pdf")
            return 1
        questions = load_questions(args.questions)
        answerer = None if args.skip_answers else GeminiAnswerer(settings.gemini_api_key, settings.gemini_model)
        rows = run(settings, build_services(settings), args.pdf, questions, answerer, 0 if args.skip_answers else args.delay)
    except (AppError, ValueError, OSError) as exc:
        print(f"[ERROR] {exc}")
        return 1
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "evaluation_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    summary = summarise(rows)
    (out / "evaluation_summary.md").write_text(summary, encoding="utf-8")
    print("\n" + summary)
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    sys.exit(main())
