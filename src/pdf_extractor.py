"""Page-by-page text extraction with pypdf."""
from __future__ import annotations

import io
import logging
import re

from pypdf import PdfReader

from src.exceptions import EmptyPDFError, InvalidPDFError
from src.models import ExtractionResult, PageText

logger = logging.getLogger(__name__)


def clean_text(text: str) -> str:
    """Join words split across lines and tidy whitespace, keeping paragraph breaks."""
    text = text.replace("\x00", "")
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract_pages(data: bytes, max_pages: int = 500) -> ExtractionResult:
    """Extract text from every page, keeping the original 1-based page number."""
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise InvalidPDFError("This PDF is password protected. Remove the password first.")
        total = len(reader.pages)
    except InvalidPDFError:
        raise
    except Exception as exc:  # pypdf raises many types for damaged files
        logger.warning("Could not open PDF: %s", type(exc).__name__)
        raise InvalidPDFError("The PDF is damaged or cannot be read.") from exc

    if total == 0:
        raise EmptyPDFError("The PDF has no pages.")
    if total > max_pages:
        raise InvalidPDFError(f"The PDF has {total} pages; the limit is {max_pages}.")

    pages: list[PageText] = []
    empty: list[int] = []
    for number in range(1, total + 1):
        try:
            text = clean_text(reader.pages[number - 1].extract_text() or "")
        except Exception as exc:  # one broken page must not stop the whole file
            logger.warning("Page %d could not be extracted: %s", number, type(exc).__name__)
            text = ""
        if text:
            pages.append(PageText(number, text))
        else:
            empty.append(number)

    if not pages:
        raise EmptyPDFError(
            "No text could be extracted. This is probably a scanned (image-only) PDF, "
            "which is not supported."
        )
    return ExtractionResult(pages=pages, total_pages=total, empty_pages=empty)
