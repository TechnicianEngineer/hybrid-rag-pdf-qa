"""Split page text into overlapping chunks with the LangChain text splitter."""
from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.models import Chunk, PageText


def chunk_pages(pages: list[PageText], chunk_size: int = 1000, overlap: int = 150) -> list[Chunk]:
    """Chunk each page separately so every chunk has exactly one correct page number."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",
    )
    chunks: list[Chunk] = []
    for page in pages:
        for piece in splitter.split_text(page.text):
            piece = piece.strip()
            if piece:
                chunks.append(Chunk(len(chunks), page.page_number, piece))
    return chunks
