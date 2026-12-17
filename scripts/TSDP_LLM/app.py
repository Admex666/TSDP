import html
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st

# Ensure project root is on sys.path when launched via `streamlit run app.py`
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import settings
from src.ingest import ingest_file
from src.ingestion.chunker import TextChunker
from src.ingestion.pdf_parser import PDFParser
from src.ingestion.vector_store import VectorStoreManager
from src.llm.gemini_client import GeminiClient
from src.rag.engine import RAGEngine
from src.rag.prompt import format_page_range

ALL_BOOKS_LABEL = "Összes könyv"


@st.cache_resource
def get_vector_store() -> VectorStoreManager:
    """Initializes and caches the embedded local Qdrant VectorStoreManager."""
    return VectorStoreManager()


def get_available_books() -> List[str]:
    """Returns sorted PDF book stems available in settings.BOOKS_DIR."""
    if not settings.BOOKS_DIR.exists():
        return []
    return [pdf_path.stem for pdf_path in sorted(settings.BOOKS_DIR.glob("*.pdf"))]


def sanitize_error_message(exc: Exception) -> str:
    """Formats an exception message while ensuring GEMINI_API_KEY is never exposed."""
    message = str(exc) or type(exc).__name__
    api_key = settings.GEMINI_API_KEY.strip()
    if api_key and api_key in message:
        message = message.replace(api_key, "***")
    return message


CITATION_TOOLTIP_CSS = (
    "<style>"
    ".rag-cite{position:relative;display:inline-flex;align-items:center;gap:3px;"
    "padding:1px 7px;margin:0 2px;border-radius:999px;font-size:0.78em;font-weight:600;"
    "line-height:1.4;background:rgba(37,99,235,0.12);color:#1d4ed8;"
    "border:1px solid rgba(37,99,235,0.28);cursor:help;vertical-align:baseline;user-select:none;}"
    ".rag-cite:hover,.rag-cite:focus-within{background:rgba(37,99,235,0.22);outline:none;}"
    ".rag-cite .rag-tooltip{visibility:hidden;opacity:0;pointer-events:none;position:absolute;"
    "bottom:calc(100% + 8px);left:50%;transform:translateX(-50%);z-index:9999;"
    "width:320px;max-width:80vw;padding:10px 12px;border-radius:8px;background:#1e293b;"
    "color:#f8fafc;border:1px solid rgba(148,163,184,0.25);"
    "box-shadow:0 10px 25px rgba(0,0,0,0.25);font-size:12px;font-weight:400;"
    "line-height:1.45;text-align:left;white-space:normal;"
    "transition:opacity 0.15s ease,visibility 0.15s ease;}"
    ".rag-cite:hover .rag-tooltip,.rag-cite:focus-within .rag-tooltip{visibility:visible;opacity:1;}"
    ".rag-tooltip-title{display:block;font-weight:700;color:#ffffff;margin-bottom:3px;}"
    ".rag-tooltip-meta{display:block;font-size:11px;color:#93c5fd;margin-bottom:6px;}"
    ".rag-tooltip-excerpt{display:block;color:#e2e8f0;}"
    "</style>"
)

_INLINE_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\](?!\()")
_MAX_EXCERPT_CHARS = 260


def _build_citation_badge_html(idx: int, source: Dict[str, Any]) -> str:
    """Builds a single-line inline HTML badge with a hover tooltip for a cited source."""
    book_title = html.escape(str(source.get("book_title", "Ismeretlen könyv")), quote=True)
    start_page = source.get("start_page", 0)
    end_page = source.get("end_page", start_page)
    page_label = html.escape(format_page_range(start_page, end_page), quote=True)
    score = float(source.get("score", 0.0))

    raw_text = " ".join(str(source.get("text", "")).split())
    if len(raw_text) > _MAX_EXCERPT_CHARS:
        raw_text = raw_text[: _MAX_EXCERPT_CHARS - 1].rstrip() + "…"
    excerpt_html = (
        f'<span class="rag-tooltip-excerpt">{html.escape(raw_text, quote=True)}</span>'
        if raw_text
        else ""
    )

    return (
        f'<span class="rag-cite" tabindex="0" aria-label="Forrás {idx}: {book_title}, {page_label}">'
        f'ⓘ {idx}'
        f'<span class="rag-tooltip" role="tooltip">'
        f'<span class="rag-tooltip-title">{book_title}</span>'
        f'<span class="rag-tooltip-meta">{page_label} · Hasonlóság: {score:.4f}</span>'
        f"{excerpt_html}"
        f"</span>"
        f"</span>"
    )


def format_answer_with_citations(answer: str, sources: List[Dict[str, Any]]) -> Tuple[str, bool]:
    """Replaces inline [1], [1, 2] markers with tooltip badge HTML when sources match."""
    if not answer or not sources:
        return answer, False

    matched_any = False

    def _replace_match(match: re.Match[str]) -> str:
        nonlocal matched_any
        raw_indices = [part.strip() for part in match.group(1).split(",")]
        badges: List[str] = []
        for raw_idx in raw_indices:
            idx = int(raw_idx)
            if 1 <= idx <= len(sources):
                badges.append(_build_citation_badge_html(idx, sources[idx - 1]))
        if not badges:
            return match.group(0)
        matched_any = True
        return " ".join(badges)

    formatted = _INLINE_CITATION_RE.sub(_replace_match, answer)
    return formatted, matched_any


def render_answer_with_tooltips(answer: str, sources: List[Dict[str, Any]]) -> None:
    """Renders an assistant answer with inline citation tooltips, or a collapsed fallback."""
    formatted_answer, has_inline_citations = format_answer_with_citations(answer, sources)
    if has_inline_citations:
        st.markdown(CITATION_TOOLTIP_CSS, unsafe_allow_html=True)
        st.markdown(formatted_answer, unsafe_allow_html=True)
        return

    st.markdown(answer)
    if sources:
        render_sources(sources)


def render_sources(sources: List[Dict[str, Any]]) -> None:
    """Renders expandable source citations under an assistant message."""
    if not sources:
        return

    with st.expander(f"📚 Felhasznált források ({len(sources)} db)", expanded=False):
        for idx, source in enumerate(sources, start=1):
            book_title = source.get("book_title", "Ismeretlen könyv")
            start_page = source.get("start_page", 0)
            end_page = source.get("end_page", start_page)
            page_label = format_page_range(start_page, end_page)
            score = float(source.get("score", 0.0))
            text = str(source.get("text", "")).strip()

            st.markdown(f"**{idx}. {book_title}** — `{page_label}` · Hasonlóság: `{score:.4f}`")
            if text:
                st.caption(text)
            if idx < len(sources):
                st.divider()


def run_books_ingestion(vector_store: VectorStoreManager) -> tuple[str, str]:
    """Scans settings.BOOKS_DIR for PDFs and indexes them using src/ingest.py."""
    settings.BOOKS_DIR.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(settings.BOOKS_DIR.glob("*.pdf"))
    if not pdf_files:
        return (
            "info",
            f"Nem található PDF fájl a `{settings.BOOKS_DIR}` mappában. "
            "Helyezz el futballkönyveket (.pdf), majd próbáld újra.",
        )

    pdf_parser = PDFParser()
    chunker = TextChunker(
        target_chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )

    progress_bar = st.sidebar.progress(0.0, text="Indexelés előkészítése...")
    total_indexed = 0
    errors: List[str] = []

    for idx, pdf_path in enumerate(pdf_files, start=1):
        progress_bar.progress(
            (idx - 1) / len(pdf_files),
            text=f"Feldolgozás ({idx}/{len(pdf_files)}): {pdf_path.name}",
        )
        try:
            total_indexed += ingest_file(
                file_path=pdf_path,
                parser=pdf_parser,
                chunker=chunker,
                vector_store=vector_store,
                reindex=True,
            )
        except Exception as exc:
            errors.append(f"{pdf_path.name}: {sanitize_error_message(exc)}")

    progress_bar.progress(1.0, text="Indexelés befejezve.")

    if errors:
        return (
            "warning",
            f"Indexelés részben kész ({total_indexed} chunk). Hibák: {'; '.join(errors)}",
        )
    return (
        "success",
        f"Sikeres indexelés: {len(pdf_files)} könyvből {total_indexed} chunk került a tudásbázisba.",
    )


def main() -> None:
    st.set_page_config(
        page_title="Football Knowledge Base AI",
        page_icon="⚽",
        layout="wide",
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    vector_store = get_vector_store()
    stats = vector_store.get_stats()
    has_api_key = bool(settings.GEMINI_API_KEY.strip())

    # --- Sidebar ---
    with st.sidebar:
        st.header("⚽ Tudásbázis & Beállítások")

        st.subheader("Tudásbázis állapota")
        col1, col2 = st.columns(2)
        col1.metric("Chunkok száma", stats.get("total_chunks", 0))
        col2.metric("Vektor dimenzió", stats.get("vector_dimension", 0))

        st.caption(f"**Kollekció:** `{stats.get('collection_name', settings.COLLECTION_NAME)}`")
        st.caption(f"**Embedding modell:** `{stats.get('embedding_model', settings.EMBEDDING_MODEL_NAME)}`")
        model_options = [settings.GEMINI_MODEL] + [
            m for m in settings.gemini_fallback_models_list if m != settings.GEMINI_MODEL
        ]
        selected_model = st.selectbox("Gemini modell", options=model_options, index=0)
        st.caption(
            f"**Gemini API kulcs:** {'✅ Konfigurálva' if has_api_key else '❌ Hiányzik (.env)'}"
        )

        if st.button("📚 Könyvek indexelése (data/books/)", use_container_width=True):
            level, notice = run_books_ingestion(vector_store)
            st.session_state["ingest_notice"] = (level, notice)
            st.rerun()

        if "ingest_notice" in st.session_state:
            level, notice = st.session_state.pop("ingest_notice")
            getattr(st, level, st.info)(notice)

        st.divider()
        st.subheader("Keresési és generálási paraméterek")

        top_k = st.slider(
            "Top-K találatok",
            min_value=1,
            max_value=15,
            value=int(settings.RAG_TOP_K),
            step=1,
        )
        score_threshold = st.slider(
            "Hasonlósági küszöb (score threshold)",
            min_value=0.0,
            max_value=1.0,
            value=float(settings.RAG_SCORE_THRESHOLD),
            step=0.05,
        )
        temperature = st.slider(
            "Hőmérséklet (temperature)",
            min_value=0.0,
            max_value=1.0,
            value=0.2,
            step=0.05,
        )

        available_books = get_available_books()
        selected_book: Optional[str] = None
        if available_books:
            book_choice = st.selectbox(
                "Könyv szűrő (opcionális)",
                options=[ALL_BOOKS_LABEL, *available_books],
            )
            if book_choice != ALL_BOOKS_LABEL:
                selected_book = book_choice
        else:
            book_text = st.text_input(
                "Könyv szűrő (opcionális)",
                value="",
                placeholder="Pl. könyv címe (fájlnév .pdf nélkül)",
            ).strip()
            selected_book = book_text or None

        st.divider()
        if st.button("🗑️ Beszélgetés törlése", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # --- Main Chat Interface ---
    st.title("⚽ Football Knowledge Base AI")
    st.caption(
        "Kérdezz természetes nyelven a lokálisan indexelt futballszakirodalomból — "
        "minden válasz pontos könyvcím- és oldalszám-hivatkozással készül."
    )

    if not has_api_key:
        st.warning(
            "⚠️ Hiányzik a `GEMINI_API_KEY` környezeti változó! "
            "Állítsd be a `.env` fájlban a Google AI Studio API-kulcsodat, majd indítsd újra az alkalmazást."
        )

    if stats.get("total_chunks", 0) == 0:
        st.info(
            "ℹ️ A tudásbázis jelenleg üres (`0` indexelt chunk). "
            "Helyezz el PDF futballkönyveket a `data/books/` mappába, majd kattints az oldalsávban "
            "a **Könyvek indexelése (data/books/)** gombra (vagy futtasd a `python src/ingest.py` parancsot)."
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                render_answer_with_tooltips(message["content"], message.get("sources", []))
            else:
                st.markdown(message["content"])

    if prompt := st.chat_input("Kérdezz a futballszakirodalomból (pl. Mi a gegenpressing lényege?)..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if not has_api_key:
                guidance = (
                    "Nem tudok választ generálni, mert hiányzik a `GEMINI_API_KEY` a `.env` fájlból. "
                    "Kérlek, pótold a kulcsot, és próbáld újra."
                )
                st.warning(guidance)
                st.session_state.messages.append(
                    {"role": "assistant", "content": guidance, "sources": []}
                )
            elif stats.get("total_chunks", 0) == 0:
                guidance = (
                    "A tudásbázis jelenleg üres, így nincs miből keresni. "
                    "Indexelj legalább egy PDF könyvet a `data/books/` mappából az oldalsáv segítségével."
                )
                st.info(guidance)
                st.session_state.messages.append(
                    {"role": "assistant", "content": guidance, "sources": []}
                )
            else:
                try:
                    with st.spinner("Keresés a tudásbázisban és válaszgenerálás..."):
                        llm_client = GeminiClient(
                            model=selected_model,
                            fallback_models=[m for m in model_options if m != selected_model],
                        )
                        rag_engine = RAGEngine(
                            vector_store=vector_store,
                            llm_client=llm_client,
                        )
                        response = rag_engine.ask(
                            query=prompt,
                            book_title=selected_book,
                            top_k=top_k,
                            score_threshold=score_threshold,
                            temperature=temperature,
                        )

                    sources_dicts = [s.to_dict() for s in response.sources]
                    render_answer_with_tooltips(response.answer, sources_dicts)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": response.answer,
                            "sources": sources_dicts,
                            "model": response.model,
                        }
                    )
                except Exception as exc:
                    safe_msg = sanitize_error_message(exc)
                    error_text = f"Hiba történt a válaszgenerálás során: {safe_msg}"
                    st.error(error_text)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": error_text, "sources": []}
                    )


if __name__ == "__main__":
    main()
