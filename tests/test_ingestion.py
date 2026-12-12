import io

import pytest
from pypdf import PdfWriter

from src.chunker import chunk_pages
from src.exceptions import EmptyPDFError, InvalidPDFError
from src.models import PageText
from src.pdf_extractor import extract_pages
from src.utils import validate_upload


def test_pages_keep_their_numbers(sample_pdf):
    result = extract_pages(sample_pdf)
    assert result.total_pages == 18
    assert [p.page_number for p in result.pages] == list(range(1, 19))
    assert "E-217" in result.pages[7].text


def test_chunks_respect_size_and_page():
    pages = [PageText(1, "alpha beta. " * 300), PageText(3, "gamma delta. " * 20)]
    chunks = chunk_pages(pages, 1000, 150)
    assert all(len(c.text) <= 1000 for c in chunks)
    assert {c.page_number for c in chunks} == {1, 3}
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].text[-50:] in chunks[1].text  # overlap


def test_blank_pdf_is_rejected():
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    with pytest.raises(EmptyPDFError):
        extract_pages(buffer.getvalue())


@pytest.mark.parametrize("name,data", [("a.txt", b"%PDF-1.7"), ("a.pdf", b""), ("a.pdf", b"hello")])
def test_bad_uploads_are_rejected(name, data):
    with pytest.raises(InvalidPDFError):
        validate_upload(name, data, 20)


def test_damaged_pdf_is_rejected():
    with pytest.raises((InvalidPDFError, EmptyPDFError)):
        extract_pages(b"%PDF-1.7\nnot really a pdf")


def test_oversized_upload_is_rejected():
    with pytest.raises(InvalidPDFError):
        validate_upload("a.pdf", b"%PDF-" + b"0" * (1024 * 1024), 1)
