"""Dense (BGE) and sparse (BM25) encoders. Models download once, then run locally."""
from __future__ import annotations

import logging

from qdrant_client import models

from src.exceptions import EmbeddingError

logger = logging.getLogger(__name__)


class DenseEncoder:
    """BAAI/bge-small-en-v1.5 through sentence-transformers (384 dimensions, CPU)."""

    def __init__(self, model_name: str, dimension: int, query_instruction: str = "") -> None:
        self.dimension = dimension
        self.query_instruction = query_instruction
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(model_name, device="cpu")
        except Exception as exc:
            logger.error("Embedding model load failed: %s", exc)
            raise EmbeddingError(
                f"Could not load '{model_name}'. The first run needs an internet connection."
            ) from exc

    def _encode(self, texts: list[str]) -> list[list[float]]:
        try:
            vectors = self._model.encode(
                texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
            )
        except Exception as exc:
            logger.error("Embedding failed: %s", exc)
            raise EmbeddingError("The embedding model failed while encoding text.") from exc
        result = [[float(x) for x in vector] for vector in vectors]
        if result and len(result[0]) != self.dimension:
            raise EmbeddingError(
                f"Model produced {len(result[0])} dimensions but EMBEDDING_DIM={self.dimension}."
            )
        return result

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        # BGE advises a short instruction in front of queries only.
        return self._encode([self.query_instruction + text])[0]


class SparseEncoder:
    """BM25 keyword vectors from FastEmbed. Qdrant applies the IDF part at search time."""

    def __init__(self, model_name: str = "Qdrant/bm25", avg_len: int = 130) -> None:
        try:
            from fastembed import SparseTextEmbedding

            self._model = SparseTextEmbedding(model_name=model_name, avg_len=float(avg_len))
        except Exception as exc:
            logger.error("BM25 model load failed: %s", exc)
            raise EmbeddingError(
                f"Could not load '{model_name}'. The first run needs an internet connection."
            ) from exc

    @staticmethod
    def _convert(embedding) -> models.SparseVector:
        return models.SparseVector(
            indices=[int(i) for i in embedding.indices],
            values=[float(v) for v in embedding.values],
        )

    def embed_documents(self, texts: list[str]) -> list[models.SparseVector]:
        try:
            return [self._convert(e) for e in self._model.embed(texts)]
        except Exception as exc:
            logger.error("BM25 encoding failed: %s", exc)
            raise EmbeddingError("The BM25 encoder failed while encoding the document.") from exc

    def embed_query(self, text: str) -> models.SparseVector:
        try:
            return self._convert(next(iter(self._model.query_embed(text))))
        except Exception as exc:
            logger.error("BM25 query encoding failed: %s", exc)
            raise EmbeddingError("The BM25 encoder failed while encoding the question.") from exc
