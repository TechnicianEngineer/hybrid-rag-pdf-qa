"""Errors with messages that are safe to show to the user."""


class AppError(Exception):
    """Base class for all expected application errors."""


class ConfigError(AppError):
    """A setting is missing or invalid."""


class InvalidPDFError(AppError):
    """The upload is not a usable PDF."""


class EmptyPDFError(AppError):
    """The PDF has no extractable text."""


class EmbeddingError(AppError):
    """A dense or sparse encoder failed."""


class QdrantUnavailableError(AppError):
    """The Qdrant server cannot be reached."""


class VectorStoreError(AppError):
    """Qdrant rejected an operation or the collection is wrong."""


class RetrievalError(AppError):
    """A search could not be completed."""


class MissingAPIKeyError(AppError):
    """GEMINI_API_KEY is not set."""


class GeminiError(AppError):
    """The Gemini API call failed."""


class GeminiQuotaError(GeminiError):
    """The Gemini quota or rate limit was exceeded."""
