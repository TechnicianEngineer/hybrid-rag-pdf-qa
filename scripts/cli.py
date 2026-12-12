"""Step-by-step checks for each project phase. Run from the project folder.

    python -m scripts.cli check [--gemini]       Phase 1: tools, Qdrant, models
    python -m scripts.cli chunks FILE.pdf        Phase 2: chunks with page numbers
    python -m scripts.cli index  FILE.pdf        Phase 3: embed and store
    python -m scripts.cli search FILE.pdf "q"    Phase 4 and 5: three searches
    python -m scripts.cli ask    FILE.pdf "q"    Phase 6: Gemini answer
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.answer_generator import GeminiAnswerer
from src.chunker import chunk_pages
from src.config import Settings, load_settings
from src.embeddings import DenseEncoder, SparseEncoder
from src.exceptions import AppError
from src.hybrid_search import search_all
from src.indexer import index_pdf
from src.logging_config import setup_logging
from src.models import SearchHit
from src.pdf_extractor import extract_pages
from src.qdrant_db import QdrantStore
from src.rrf import rrf_score
from src.services import build_services
from src.utils import format_pages, validate_upload


def preview(text: str, width: int = 90) -> str:
    return " ".join(text.split())[:width]


def check(settings: Settings, call_gemini: bool) -> None:
    print(f"[OK] Python {sys.version.split()[0]}")
    QdrantStore(settings.qdrant_url, settings.qdrant_api_key).check_connection()
    print(f"[OK] Qdrant reachable at {settings.qdrant_url}")
    dense = DenseEncoder(settings.embedding_model, settings.embedding_dim, settings.query_instruction)
    print(f"[OK] {settings.embedding_model}: vector length {len(dense.embed_query('test'))}")
    sparse = SparseEncoder(settings.bm25_model, settings.bm25_avg_len)
    print(f"[OK] BM25 encoder: {len(sparse.embed_query('invoice code AB-12').indices)} keywords")
    print("[OK] GEMINI_API_KEY is set" if settings.gemini_api_key else "[WARN] GEMINI_API_KEY is not set")
    if call_gemini:
        reply = GeminiAnswerer(settings.gemini_api_key, settings.gemini_model).answer(
            "What colour is the box?", [SearchHit(0, 1, "The box is blue.", 1.0)]
        )
        print(f"[OK] Gemini ({settings.gemini_model}) replied: {reply.text}")


def show_chunks(settings: Settings, path: Path) -> None:
    data = path.read_bytes()
    validate_upload(path.name, data, settings.max_pdf_mb)
    result = extract_pages(data, settings.max_pdf_pages)
    chunks = chunk_pages(result.pages, settings.chunk_size, settings.chunk_overlap)
    print(f"Pages: {result.total_pages}  Without text: {format_pages(result.empty_pages) or 'none'}")
    print(f"Chunks: {len(chunks)}\n")
    for c in chunks:
        print(f"chunk {c.chunk_index:3d} | page {c.page_number:3d} | {len(c.text):4d} chars | {preview(c.text, 70)}")


def run_pipeline(settings: Settings, command: str, path: Path, question: str = "") -> None:
    services = build_services(settings)
    report = index_pdf(
        path.read_bytes(), path.name, settings, services.store, services.dense, services.sparse,
        progress=lambda message: print(f"... {message}"),
    )
    state = "already indexed (reused)" if report.already_indexed else "newly indexed"
    print(f"{report.collection}: {report.stored_points} points, {state}")
    if command == "index":
        return

    results = search_all(question, report.collection, settings, services.store, services.dense, services.sparse)
    if command == "search":
        for name, hits in (("SIMILARITY", results.dense), ("BM25", results.bm25)):
            print(f"\n{name} top {len(hits)}")
            for rank, h in enumerate(hits, 1):
                print(f"{rank:2d}. page {h.page_number:3d} chunk {h.chunk_index:3d} score {h.score:.4f} | {preview(h.text, 60)}")
        print(f"\nHYBRID RRF best {len(results.hybrid)}  (score = 1/({settings.rrf_k}+rank) summed)")
        for rank, h in enumerate(results.hybrid, 1):
            expected = rrf_score([h.dense_rank, h.bm25_rank], settings.rrf_k)
            print(
                f"{rank:2d}. page {h.page_number:3d} chunk {h.chunk_index:3d} | sim rank {h.dense_rank} "
                f"| BM25 rank {h.bm25_rank} | Qdrant {h.score:.5f} | by hand {expected:.5f}"
            )
        return

    answer = GeminiAnswerer(settings.gemini_api_key, settings.gemini_model).answer(question, results.hybrid)
    print(f"\n{answer.text}")
    if answer.found:
        label = "Retrieved page(s)" if answer.pages_inferred else "Source page(s)"
        print(f"{label}: {format_pages(answer.source_pages)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Hybrid RAG helper commands")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check").add_argument("--gemini", action="store_true", help="also make one Gemini call")
    for name in ("chunks", "index", "search", "ask"):
        p = sub.add_parser(name)
        p.add_argument("pdf", type=Path)
        if name in ("search", "ask"):
            p.add_argument("question")
    args = parser.parse_args()

    try:
        settings = load_settings()
        setup_logging(settings.log_level)
        if args.command == "check":
            check(settings, args.gemini)
        elif not args.pdf.is_file():
            print(f"[ERROR] File not found: {args.pdf}")
            return 1
        elif args.command == "chunks":
            show_chunks(settings, args.pdf)
        else:
            run_pipeline(settings, args.command, args.pdf, getattr(args, "question", ""))
    except AppError as exc:
        print(f"[ERROR] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")  # Windows consoles may not print every character
    sys.exit(main())
