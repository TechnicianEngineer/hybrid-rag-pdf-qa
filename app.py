"""Streamlit interface. Run from the project folder:  streamlit run app.py"""
from __future__ import annotations

import hashlib
import html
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
from src.utils import format_pages

logger = logging.getLogger("app")
st.set_page_config(page_title="Ask your PDF · Hybrid RAG", page_icon="📄", layout="centered")

LOGO = """
<svg width="68" height="68" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="lg" x1="4" y1="4" x2="60" y2="60" gradientUnits="userSpaceOnUse">
      <stop stop-color="#818CF8"/><stop offset="1" stop-color="#F472B6"/>
    </linearGradient>
  </defs>
  <rect width="64" height="64" rx="18" fill="url(#lg)"/>
  <path d="M19 12h17l11 11v25a4 4 0 0 1-4 4H19a4 4 0 0 1-4-4V16a4 4 0 0 1 4-4z" fill="#ffffff"/>
  <path d="M36 12v8a3 3 0 0 0 3 3h8" fill="#C7D2FE"/>
  <rect x="21" y="30" width="19" height="3" rx="1.5" fill="#6366F1"/>
  <rect x="21" y="37" width="13" height="3" rx="1.5" fill="#A5B4FC"/>
  <circle cx="44" cy="44" r="9" fill="#1E1B4B"/>
  <circle cx="43" cy="43" r="4.2" stroke="#ffffff" stroke-width="2"/>
  <path d="M46.3 46.3 50 50" stroke="#ffffff" stroke-width="2.2" stroke-linecap="round"/>
  <path d="M52 8l1.2 3 3 1.2-3 1.2L52 16.4l-1.2-3-3-1.2 3-1.2z" fill="#ffffff"/>
</svg>
"""

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Inter', system-ui, sans-serif; }
.stApp {
  background:
    radial-gradient(900px 420px at 0% -8%, #E0E7FF 0%, rgba(224,231,255,0) 60%),
    radial-gradient(800px 380px at 100% 0%, #FCE7F3 0%, rgba(252,231,243,0) 58%),
    #F8FAFC;
}
.block-container { padding-top: 2rem; max-width: 840px; }
#MainMenu, footer { visibility: hidden; }

/* ---------- hero ---------- */
.hero {
  position: relative; overflow: hidden; color: #fff; border-radius: 24px; padding: 1.7rem 1.9rem 1.5rem 1.9rem;
  background:
    radial-gradient(420px 220px at 95% 0%, rgba(244,114,182,.55) 0%, rgba(244,114,182,0) 70%),
    radial-gradient(380px 240px at 0% 100%, rgba(56,189,248,.35) 0%, rgba(56,189,248,0) 70%),
    linear-gradient(135deg, #1E1B4B 0%, #3730A3 50%, #6D28D9 100%);
  box-shadow: 0 18px 40px rgba(67, 56, 202, .28);
  margin-bottom: 1.4rem;
}
.hero-top { display: flex; align-items: center; gap: 1.1rem; }
.hero-logo { filter: drop-shadow(0 6px 14px rgba(0,0,0,.35)); line-height: 0; }
.hero h1 { color: #fff; font-size: 2.15rem; font-weight: 800; letter-spacing: -.02em; margin: 0; padding: 0; line-height: 1.1; }
.hero .tag { color: #C7D2FE; font-size: 1rem; margin: .35rem 0 0 0; }
.hero .badges { margin-top: 1.1rem; }
.badge { display: inline-block; padding: .22rem .75rem; margin: 0 .4rem .4rem 0; border-radius: 999px;
         background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.28);
         color: #fff; font-size: .78rem; font-weight: 600; backdrop-filter: blur(4px); }

/* ---------- steps ---------- */
.steps { display: flex; gap: .8rem; margin: .4rem 0 1.2rem 0; }
.step { flex: 1; background: #fff; border: 1px solid #E0E7FF; border-radius: 16px; padding: .9rem 1rem;
        box-shadow: 0 6px 18px rgba(79,70,229,.07); }
.step .n { display: inline-flex; width: 1.6rem; height: 1.6rem; align-items: center; justify-content: center;
           border-radius: 50%; color: #fff; font-weight: 700; font-size: .85rem;
           background: linear-gradient(135deg, #6366F1, #EC4899); margin-bottom: .45rem; }
.step .t { font-weight: 700; color: #1E1B4B; font-size: .95rem; }
.step .d { color: #64748B; font-size: .82rem; margin-top: .15rem; }

/* ---------- upload ---------- */
div[data-testid="stFileUploader"] section { border: 2px dashed #A5B4FC; background: #F5F3FF; border-radius: 16px; }
div[data-testid="stFileUploader"] label p { font-weight: 600; color: #1E1B4B; }
.ready { background: linear-gradient(90deg, #ECFDF5, #F0FDFA); border: 1px solid #A7F3D0; color: #065F46;
         border-radius: 14px; padding: .7rem 1rem; font-size: .95rem; margin: .5rem 0 1.1rem 0; }

/* ---------- question form ---------- */
div[data-testid="stForm"] { background: #fff; border: 1px solid #E0E7FF; border-radius: 18px; padding: 1.1rem 1.3rem;
                            box-shadow: 0 8px 24px rgba(79,70,229,.08); }
div[data-testid="stForm"] input { border-radius: 12px; }
div[data-testid="stFormSubmitButton"] > button {
  background: linear-gradient(135deg, #4F46E5, #9333EA); color: #fff; border: 0; border-radius: 12px;
  padding: .5rem 1.8rem; font-weight: 700; box-shadow: 0 8px 18px rgba(99,102,241,.35); }
div[data-testid="stFormSubmitButton"] > button:hover { filter: brightness(1.08); transform: translateY(-1px); color: #fff; }

/* ---------- answer ---------- */
.q-label { color: #64748B; font-size: .88rem; margin: 1.4rem 0 .5rem 0; }
.q-label b { color: #334155; }
.answer-card { position: relative; overflow: hidden; background: #fff; border: 1px solid #E0E7FF; border-radius: 18px;
               padding: 1.2rem 1.5rem 1.2rem 1.7rem; box-shadow: 0 12px 30px rgba(79,70,229,.13); }
.answer-card::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 7px;
                       background: linear-gradient(180deg, #6366F1, #EC4899); }
.answer-card.warn { border-color: #FDE68A; box-shadow: 0 12px 30px rgba(245,158,11,.14); }
.answer-card.warn::before { background: linear-gradient(180deg, #F59E0B, #F97316); }
.answer-card .label { font-size: .72rem; letter-spacing: .12em; text-transform: uppercase; font-weight: 800;
                      background: linear-gradient(90deg, #4F46E5, #DB2777); -webkit-background-clip: text;
                      background-clip: text; color: transparent; }
.answer-card.warn .label { background: none; color: #B45309; -webkit-text-fill-color: #B45309; }
.answer-card .text { font-size: 1.18rem; line-height: 1.6; color: #0F172A; margin-top: .4rem; font-weight: 500; }
.answer-card .sources { margin-top: .9rem; color: #475569; font-size: .9rem; font-weight: 500; }
.chip { display: inline-block; padding: .22rem .85rem; margin-left: .4rem; border-radius: 999px;
        background: linear-gradient(135deg, #EEF2FF, #FCE7F3); color: #4338CA; font-weight: 700; font-size: .85rem;
        border: 1px solid #C7D2FE; }
.hint { color: #64748B; font-size: .85rem; margin-top: .6rem; }

.foot { text-align: center; color: #94A3B8; font-size: .8rem; margin-top: 2.2rem; }

@media (max-width: 640px) { .steps { flex-direction: column; } .hero h1 { font-size: 1.7rem; } }
</style>
"""


@st.cache_resource(show_spinner="Connecting to Qdrant and loading models (first run downloads them)...")
def get_services(_settings, cache_key: str) -> Services:
    return build_services(_settings)


def show_header() -> None:
    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-top">
            <div class="hero-logo">{LOGO}</div>
            <div>
              <h1>Ask your PDF</h1>
              <p class="tag">Upload a document, ask in plain English, get the answer with its source page.</p>
            </div>
          </div>
          <div class="badges">
            <span class="badge">🔎 Hybrid search</span><span class="badge">🧠 BGE embeddings</span>
            <span class="badge">🔤 BM25</span><span class="badge">🔀 Rank fusion (RRF)</span>
            <span class="badge">✨ Gemini</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_steps() -> None:
    st.markdown(
        """
        <div class="steps">
          <div class="step"><div class="n">1</div><div class="t">Upload</div>
            <div class="d">Drop a text-based PDF above.</div></div>
          <div class="step"><div class="n">2</div><div class="t">Ask</div>
            <div class="d">Type any question about it.</div></div>
          <div class="step"><div class="n">3</div><div class="t">Get the answer</div>
            <div class="d">With the exact source page.</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_index_status(report: IndexReport) -> None:
    pages = "page" if report.total_pages == 1 else "pages"
    st.markdown(
        f'<div class="ready">✅ <b>{html.escape(report.filename)}</b> is ready · '
        f"{report.total_pages} {pages} · {report.stored_points} text chunks</div>",
        unsafe_allow_html=True,
    )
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
        with st.expander(title, expanded=False):
            st.text(hit.text)


def show_results(results: SearchResults, collection: str) -> None:
    st.caption(f"Qdrant collection: {collection}")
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
    text = html.escape(answer.text)
    if not answer.found:
        st.markdown(
            f'<div class="answer-card warn"><div class="label">Answer</div>'
            f'<div class="text">{text}</div></div>',
            unsafe_allow_html=True,
        )
        return
    chips = "".join(f'<span class="chip">📄 Page {p}</span>' for p in answer.source_pages)
    if answer.pages_inferred:
        sources = (
            f'<div class="sources">Best matches on{chips}</div>'
            '<div class="hint">The model did not cite a page, so these are the pages of the best matches.</div>'
        )
    else:
        sources = f'<div class="sources">Source{chips}</div>'
    st.markdown(
        f'<div class="answer-card"><div class="label">Answer</div>'
        f'<div class="text">{text}</div>{sources}</div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    st.markdown(STYLE, unsafe_allow_html=True)
    show_header()
    try:
        settings = load_settings()
        setup_logging(settings.log_level)
    except AppError as exc:
        st.error(str(exc))
        st.stop()

    if not settings.gemini_api_key:
        st.warning("GEMINI_API_KEY is not set. Search works, but answers will not be generated.")

    uploaded = st.file_uploader("Upload a PDF", type=["pdf"], accept_multiple_files=False)
    if uploaded is None:
        st.session_state.clear()
        show_steps()
        st.caption(f"Text-based PDFs up to {settings.max_pdf_mb} MB are supported.")
        return

    data = uploaded.getvalue()
    file_hash = hashlib.sha256(data).hexdigest()
    if st.session_state.get("file_hash") != file_hash:
        st.session_state.clear()
        st.session_state["file_hash"] = file_hash

    try:
        services = get_services(settings, repr(settings))
        if "report" not in st.session_state:
            with st.status("Reading and indexing the PDF...", expanded=True) as status:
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

    with st.form("question_form"):
        question = st.text_input(
            "Your question", max_chars=500, placeholder="e.g. What is the refund policy?"
        )
        asked = st.form_submit_button("Ask", type="primary")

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
            with st.spinner("Preparing your response......"):
                answerer = GeminiAnswerer(settings.gemini_api_key, settings.gemini_model)
                st.session_state["answer"] = answerer.answer(question.strip(), st.session_state["results"].hybrid)
        except AppError as exc:
            st.session_state["answer_error"] = str(exc)
        except Exception:
            logger.exception("Unexpected answer error")
            st.session_state["answer_error"] = "The answer could not be generated. See the terminal."
        st.session_state["question"] = question.strip()

    if "results" in st.session_state:
        st.markdown(
            f'<div class="q-label"><b>Question:</b> {html.escape(st.session_state["question"])}</div>',
            unsafe_allow_html=True,
        )
        if "answer" in st.session_state:
            show_answer(st.session_state["answer"])
        else:
            st.error(st.session_state.get("answer_error", "No answer."))

        st.write("")
        if st.toggle("Show technical details (how the answer was found)", value=False):
            show_results(st.session_state["results"], report.collection)

    st.markdown(
        '<div class="foot">Hybrid RAG · Qdrant · BGE + BM25 · Reciprocal Rank Fusion · Gemini</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()