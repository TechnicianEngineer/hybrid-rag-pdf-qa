"""Streamlit interface. Run from the project folder:  streamlit run app.py"""
from __future__ import annotations

import hashlib
import logging

import streamlit as st

from src.answer_generator import GeminiAnswerer
from src.config import load_settings
from src.exceptions import AppError
from src.hybrid_search import search_all
from src.indexer import index_pdf
from src.logging_config import setup_logging
from src.models import Answer, IndexReport, SearchResults
from src.services import Services, build_services
from src.utils import escape_markdown, format_pages

logger = logging.getLogger("app")
st.set_page_config(page_title="PDF Q&A with Hybrid RAG", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Connecting to Qdrant and loading models (first run downloads them)...")
def get_services(_settings, cache_key: str) -> Services:
    return build_services(_settings)


def show_index_status(report: IndexReport) -> None:
    if report.already_indexed:
        st.info("This PDF was already indexed. The existing vectors are reused (no duplicates).")
    else:
        st.success("Indexing complete. Dense and BM25 vectors are stored in Qdrant.")
    a, b, c = st.columns(3)
    a.metric("Pages in PDF", report.total_pages)
    b.metric("Pages with text", report.text_pages)
    c.metric("Chunks stored", report.stored_points)
    st.caption(f"Qdrant collection: {report.collection}")
    if report.empty_pages:
        st.warning(f"No extractable text on page(s): {format_pages(report.empty_pages)}")


def show_hits(hits, label: str) -> None:
    if not hits:
        st.warning("No results. For BM25 this means no chunk shares a keyword with the question.")
        return
    for rank, hit in enumerate(hits, start=1):
        title = f"#{rank} · Page {hit.page_number} · chunk {hit.chunk_index} · {label} {hit.score:.4f}"
        if label == "RRF":
            title += f" · similarity rank {hit.dense_rank or '-'} · BM25 rank {hit.bm25_rank or '-'}"
        with st.expander(title, expanded=label == "RRF"):
            st.text(hit.text)


def show_results(results: SearchResults) -> None:
    st.subheader("Compare the three search methods")
    rows = []
    for rank in range(max(len(results.dense), len(results.bm25), len(results.hybrid))):
        row = {"Rank": rank + 1}
        for name, hits in (("Similarity", results.dense), ("BM25", results.bm25), ("Hybrid RRF", results.hybrid)):
            row[name] = f"p.{hits[rank].page_number} (chunk {hits[rank].chunk_index})" if rank < len(hits) else ""
        rows.append(row)
    st.dataframe(rows, hide_index=True)

    dense_tab, bm25_tab, hybrid_tab = st.tabs(
        [
            f"Similarity search ({len(results.dense)})",
            f"BM25 search ({len(results.bm25)})",
            f"Hybrid RRF (best {len(results.hybrid)})",
        ]
    )
    with dense_tab:
        show_hits(results.dense, "cosine")
    with bm25_tab:
        show_hits(results.bm25, "BM25")
    with hybrid_tab:
        show_hits(results.hybrid, "RRF")


def show_answer(answer: Answer) -> None:
    st.subheader("Answer")
    if not answer.found:
        st.warning(escape_markdown(answer.text))
        return
    st.success(escape_markdown(answer.text))
    if answer.pages_inferred:
        st.caption(f"The model did not cite a page. Pages of the retrieved chunks: {format_pages(answer.source_pages)}")
    else:
        st.markdown(f"**Source page(s): {format_pages(answer.source_pages)}**")


def main() -> None:
    st.title("📄 PDF Question Answering with Hybrid RAG")
    st.write(
        "Upload a PDF and ask a question. The app searches by **meaning** (BGE embeddings) and by "
        "**exact words** (BM25), merges both with Reciprocal Rank Fusion, and lets Gemini answer "
        "from the best 4 chunks only."
    )
    try:
        settings = load_settings()
        setup_logging(settings.log_level)
    except AppError as exc:
        st.error(str(exc))
        st.stop()

    if not settings.gemini_api_key:
        st.warning("GEMINI_API_KEY is not set. Search works, but answers will not be generated.")

    uploaded = st.file_uploader("Upload one PDF", type=["pdf"], accept_multiple_files=False)
    if uploaded is None:
        st.session_state.clear()
        st.info(f"Text-based PDFs up to {settings.max_pdf_mb} MB are supported.")
        return

    data = uploaded.getvalue()
    file_hash = hashlib.sha256(data).hexdigest()
    if st.session_state.get("file_hash") != file_hash:
        st.session_state.clear()
        st.session_state["file_hash"] = file_hash

    st.markdown(f"**File:** {escape_markdown(uploaded.name)} · **Size:** {len(data) / 1024:.1f} KB")

    try:
        services = get_services(settings, repr(settings))
        if "report" not in st.session_state:
            with st.status("Indexing the PDF...", expanded=True) as status:
                try:
                    st.session_state["report"] = index_pdf(
                        data, uploaded.name, settings, services.store,
                        services.dense, services.sparse, progress=st.write,
                    )
                except Exception:
                    status.update(label="Indexing failed", state="error")
                    raise
                status.update(label="PDF ready", state="complete", expanded=False)
    except AppError as exc:
        st.error(str(exc))
        st.button("Retry")
        return
    except Exception:
        logger.exception("Unexpected error while indexing")
        st.error("An unexpected error occurred. See the terminal for details.")
        return

    report: IndexReport = st.session_state["report"]
    show_index_status(report)

    st.divider()
    with st.form("question_form"):
        question = st.text_input("Your question", max_chars=500)
        asked = st.form_submit_button("Ask Question", type="primary")

    if asked:
        for key in ("results", "answer", "answer_error"):
            st.session_state.pop(key, None)
        if not question.strip():
            st.warning("Please type a question.")
            return
        try:
            with st.spinner("Searching..."):
                st.session_state["results"] = search_all(
                    question, report.collection, settings,
                    services.store, services.dense, services.sparse,
                )
        except AppError as exc:
            st.error(str(exc))
            return
        except Exception:
            logger.exception("Unexpected retrieval error")
            st.error("Search failed. See the terminal for details.")
            return
        try:
            with st.spinner("Gemini is writing the answer..."):
                answerer = GeminiAnswerer(settings.gemini_api_key, settings.gemini_model)
                st.session_state["answer"] = answerer.answer(question.strip(), st.session_state["results"].hybrid)
        except AppError as exc:
            st.session_state["answer_error"] = str(exc)
        except Exception:
            logger.exception("Unexpected answer error")
            st.session_state["answer_error"] = "The answer could not be generated. See the terminal."
        st.session_state["question"] = question.strip()

    if "results" in st.session_state:
        st.markdown(f"**Question:** {escape_markdown(st.session_state['question'])}")
        if "answer" in st.session_state:
            show_answer(st.session_state["answer"])
        else:
            st.error(st.session_state.get("answer_error", "No answer."))
        show_results(st.session_state["results"])


if __name__ == "__main__":
    main()
