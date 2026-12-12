"""Small helpers: upload validation, fingerprints and text escaping."""
from __future__ import annotations

import hashlib
import re

from src.exceptions import InvalidPDFError


def validate_upload(filename: str, data: bytes, max_mb: int) -> None:
    """Check extension, size and the PDF file signature."""
    if not filename.lower().endswith(".pdf"):
        raise InvalidPDFError("Only .pdf files are supported.")
    if not data:
        raise InvalidPDFError("The uploaded file is empty.")
    if len(data) > max_mb * 1024 * 1024:
        raise InvalidPDFError(f"The file is larger than the {max_mb} MB limit.")
    if b"%PDF-" not in data[:1024]:
        raise InvalidPDFError("This file is not a valid PDF (missing PDF header).")


def collection_name(prefix: str, data: bytes, fingerprint: str) -> str:
    """Same file and same indexing settings always give the same collection name."""
    file_hash = hashlib.sha256(data).hexdigest()[:16]
    config_hash = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:6]
    return f"{prefix}_{file_hash}_{config_hash}"


def escape_markdown(text: str) -> str:
    """Show model or document text literally in Streamlit (no links, images or LaTeX)."""
    return re.sub(r"([\\`*_{}\[\]()<>#+\-.!|$~:])", r"\\\1", text)


def format_pages(pages: list[int]) -> str:
    return ", ".join(str(p) for p in pages)
