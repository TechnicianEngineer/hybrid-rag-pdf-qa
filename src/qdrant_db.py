"""Qdrant connection, collection schema (named dense + sparse vectors) and queries."""
from __future__ import annotations

import logging
import uuid
from contextlib import contextmanager
from typing import Iterator

from qdrant_client import QdrantClient, models

from src.exceptions import AppError, QdrantUnavailableError, VectorStoreError
from src.models import Chunk, SearchHit

logger = logging.getLogger(__name__)

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "bm25"
BATCH_SIZE = 64


@contextmanager
def _qdrant_errors(action: str) -> Iterator[None]:
    """Turn client exceptions into messages the user can act on."""
    try:
        yield
    except AppError:
        raise
    except Exception as exc:
        logger.error("Qdrant error while %s: %s", action, exc)
        name = type(exc).__name__
        if name == "ResponseHandlingException" or isinstance(exc, (ConnectionError, TimeoutError)):
            raise QdrantUnavailableError(
                "Cannot connect to Qdrant. Start Docker Desktop, run 'docker compose up -d' "
                "and check QDRANT_URL."
            ) from exc
        raise VectorStoreError(f"Qdrant failed while {action}. See the terminal log.") from exc


class QdrantStore:
    def __init__(self, url: str, api_key: str = "", client: QdrantClient | None = None) -> None:
        with _qdrant_errors("creating the client"):
            self.client = client or QdrantClient(url=url, api_key=api_key or None, timeout=60)

    def check_connection(self) -> None:
        with _qdrant_errors("checking the connection"):
            self.client.get_collections()

    def exists(self, collection: str) -> bool:
        with _qdrant_errors("looking up a collection"):
            return self.client.collection_exists(collection)

    def count(self, collection: str) -> int:
        with _qdrant_errors("counting points"):
            return self.client.count(collection, exact=True).count

    def delete(self, collection: str) -> None:
        with _qdrant_errors("deleting a collection"):
            self.client.delete_collection(collection)

    def create_collection(self, collection: str, dimension: int) -> None:
        with _qdrant_errors("creating a collection"):
            self.client.create_collection(
                collection_name=collection,
                vectors_config={
                    DENSE_VECTOR: models.VectorParams(size=dimension, distance=models.Distance.COSINE)
                },
                sparse_vectors_config={
                    SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )

    def validate_collection(self, collection: str, dimension: int) -> None:
        """Make sure an existing collection has the named vectors we expect."""
        with _qdrant_errors("reading the collection settings"):
            params = self.client.get_collection(collection).config.params
        dense = params.vectors.get(DENSE_VECTOR) if isinstance(params.vectors, dict) else None
        sparse = (params.sparse_vectors or {}).get(SPARSE_VECTOR)
        if dense is None or dense.size != dimension or sparse is None:
            raise VectorStoreError(
                f"Collection '{collection}' has an unexpected configuration. Delete it and index again."
            )

    def upsert_chunks(
        self,
        collection: str,
        chunks: list[Chunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[models.SparseVector],
        filename: str,
    ) -> None:
        if not (len(chunks) == len(dense_vectors) == len(sparse_vectors)):
            raise VectorStoreError("Number of vectors does not match the number of chunks.")
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{collection}/{chunk.chunk_index}")),
                vector={DENSE_VECTOR: dense, SPARSE_VECTOR: sparse},
                payload={
                    "chunk_index": chunk.chunk_index,
                    "page_number": chunk.page_number,
                    "text": chunk.text,
                    "filename": filename,
                },
            )
            for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors)
        ]
        with _qdrant_errors("storing vectors"):
            for start in range(0, len(points), BATCH_SIZE):
                self.client.upsert(collection, points=points[start : start + BATCH_SIZE], wait=True)

    def query(self, collection: str, **kwargs) -> list[SearchHit]:
        """Run query_points and convert the result to SearchHit objects."""
        with _qdrant_errors("searching"):
            response = self.client.query_points(collection_name=collection, with_payload=True, **kwargs)
        return [
            SearchHit(
                chunk_index=int(p.payload["chunk_index"]),
                page_number=int(p.payload["page_number"]),
                text=str(p.payload["text"]),
                score=float(p.score),
            )
            for p in response.points
        ]
