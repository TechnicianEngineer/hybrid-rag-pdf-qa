"""Stage A: validate, extract, chunk, encode and store one PDF."""
from __future__ import annotations

import logging
from typing import Callable

from src.chunker import chunk_pages
from src.config import Settings
from src.embeddings import DenseEncoder, SparseEncoder
from src.exceptions import EmptyPDFError, VectorStoreError
from src.models import IndexReport
from src.pdf_extractor import extract_pages
from src.qdrant_db import QdrantStore
from src.utils import collection_name, validate_upload

logger = logging.getLogger(__name__)
Progress = Callable[[str], None]


def target_collection(data: bytes, settings: Settings) -> str:
    """One collection per PDF, so BM25 word statistics come from that PDF only."""
    fingerprint = (
        f"{settings.embedding_model}|{settings.bm25_model}|{settings.bm25_avg_len}|"
        f"{settings.chunk_size}|{settings.chunk_overlap}"
    )
    return collection_name(settings.collection_prefix, data, fingerprint)


def index_pdf(
    data: bytes,
    filename: str,
    settings: Settings,
    store: QdrantStore,
    dense: DenseEncoder,
    sparse: SparseEncoder,
    progress: Progress = lambda message: None,
) -> IndexReport:
    """Index a PDF once. A complete existing collection is reused."""
    validate_upload(filename, data, settings.max_pdf_mb)
    progress("Extracting text page by page")
    extraction = extract_pages(data, settings.max_pdf_pages)
    chunks = chunk_pages(extraction.pages, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise EmptyPDFError("No text chunks could be created from this PDF.")

    store.check_connection()
    collection = target_collection(data, settings)

    def report(stored: int, already: bool) -> IndexReport:
        return IndexReport(
            collection=collection,
            filename=filename,
            total_pages=extraction.total_pages,
            text_pages=len(extraction.pages),
            empty_pages=extraction.empty_pages,
            chunk_count=len(chunks),
            stored_points=stored,
            already_indexed=already,
        )

    if store.exists(collection):
        stored = store.count(collection)
        if stored == len(chunks):
            store.validate_collection(collection, settings.embedding_dim)
            logger.info("Duplicate upload: reusing %s", collection)
            return report(stored, True)
        logger.warning("Incomplete collection %s (%d/%d); rebuilding", collection, stored, len(chunks))
        store.delete(collection)

    texts = [c.text for c in chunks]
    progress(f"Creating BGE embeddings for {len(chunks)} chunks")
    dense_vectors = dense.embed_documents(texts)
    progress("Creating BM25 keyword vectors")
    sparse_vectors = sparse.embed_documents(texts)

    progress("Storing vectors in Qdrant")
    store.create_collection(collection, settings.embedding_dim)
    try:
        store.upsert_chunks(collection, chunks, dense_vectors, sparse_vectors, filename)
        stored = store.count(collection)
        if stored != len(chunks):
            raise VectorStoreError(f"Only {stored} of {len(chunks)} chunks were stored.")
    except Exception:
        try:
            store.delete(collection)  # never leave a half-built index behind
        except Exception:
            logger.warning("Could not remove incomplete collection %s", collection)
        raise
    logger.info("Indexed %d chunks into %s", stored, collection)
    return report(stored, False)
