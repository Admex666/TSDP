import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import settings


class DummyVectorStore:
    """Lightweight in-memory stub for VectorStoreManager in headless UI tests."""

    def __init__(
        self,
        total_chunks: int = 0,
        search_results: Optional[List[Dict[str, Any]]] = None,
    ):
        self.total_chunks = total_chunks
        self.search_results = search_results or []
        self.search_calls: List[Dict[str, Any]] = []

    def get_stats(self) -> Dict[str, Any]:
        return {
            "collection_name": "football_knowledge",
            "total_chunks": self.total_chunks,
            "vector_dimension": 384,
            "embedding_model": "BAAI/bge-small-en-v1.5",
        }

    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.25,
        book_title: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        self.search_calls.append(
            {
                "query": query,
                "top_k": top_k,
                "score_threshold": score_threshold,
                "book_title": book_title,
            }
        )
        return list(self.search_results)


@pytest.fixture(autouse=True)
def clear_streamlit_resource_cache():
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def test_app_renders_gracefully_without_api_key_or_chunks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    monkeypatch.setattr(settings, "BOOKS_DIR", tmp_path / "empty_books")
    dummy_store = DummyVectorStore(total_chunks=0)

    with patch("src.ingestion.vector_store.VectorStoreManager", return_value=dummy_store):
        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=15)
        at.run()

    assert not at.exception
    assert any("Football Knowledge Base AI" in t.value for t in at.title)
    assert any("GEMINI_API_KEY" in w.value for w in at.warning)
    assert any("üres" in i.value for i in at.info)
    assert at.sidebar.metric[0].value == "0"


def test_app_chat_query_displays_answer_sources_and_resets(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-secret-key-12345")
    monkeypatch.setattr(settings, "BOOKS_DIR", tmp_path / "books")

    dummy_store = DummyVectorStore(
        total_chunks=42,
        search_results=[
            {
                "chunk_id": "tactics_001",
                "book_title": "Modern_Pressing",
                "start_page": 12,
                "end_page": 13,
                "score": 0.8742,
                "text": "Gegenpressing targets the opponent immediately after ball loss.",
            }
        ],
    )

    mock_gemini = MagicMock()
    mock_gemini.model_name = "gemini-flash-latest"
    mock_gemini.generate.return_value = "A gegenpressing azonnali visszatámadás labdavesztés után [Modern_Pressing, p. 12-13]."

    with (
        patch("src.ingestion.vector_store.VectorStoreManager", return_value=dummy_store),
        patch("src.llm.gemini_client.GeminiClient", return_value=mock_gemini),
    ):
        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=15)
        at.run()
        assert not at.exception
        assert not at.warning

        at.chat_input[0].set_value("Mi a gegenpressing?").run()
        assert not at.exception

        messages = at.session_state["messages"]
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "Mi a gegenpressing?"
        assert messages[1]["role"] == "assistant"
        assert "azonnali visszatámadás" in messages[1]["content"]
        assert len(messages[1]["sources"]) == 1
        assert messages[1]["sources"][0]["book_title"] == "Modern_Pressing"
        assert messages[1]["sources"][0]["start_page"] == 12
        assert messages[1]["sources"][0]["end_page"] == 13

        assert len(at.expander) == 1
        assert "Felhasznált források" in at.expander[0].label

        # Click "Beszélgetés törlése" button in sidebar
        reset_btn = [b for b in at.sidebar.button if "Beszélgetés törlése" in b.label][0]
        reset_btn.click().run()
        assert not at.exception
        assert at.session_state["messages"] == []


def test_app_masks_api_key_on_llm_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    secret_key = "AIzaSySecretTestKey999"
    monkeypatch.setattr(settings, "GEMINI_API_KEY", secret_key)
    monkeypatch.setattr(settings, "BOOKS_DIR", tmp_path / "books")

    dummy_store = DummyVectorStore(
        total_chunks=5,
        search_results=[
            {
                "chunk_id": "c1",
                "book_title": "SampleBook",
                "start_page": 1,
                "end_page": 1,
                "score": 0.9,
                "text": "Sample text.",
            }
        ],
    )

    mock_gemini = MagicMock()
    mock_gemini.model_name = "gemini-flash-latest"
    mock_gemini.generate.side_effect = RuntimeError(f"Request failed with key {secret_key}")

    with (
        patch("src.ingestion.vector_store.VectorStoreManager", return_value=dummy_store),
        patch("src.llm.gemini_client.GeminiClient", return_value=mock_gemini),
    ):
        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=15)
        at.run()
        at.chat_input[0].set_value("Teszt kérdés").run()

    assert not at.exception
    assert len(at.error) == 1
    assert secret_key not in at.error[0].value
    assert "***" in at.error[0].value


def test_app_sidebar_ingestion_button(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    books_dir = tmp_path / "books"
    books_dir.mkdir(parents=True, exist_ok=True)
    (books_dir / "tactics_sample.pdf").write_bytes(b"%PDF-1.4 dummy")

    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(settings, "BOOKS_DIR", books_dir)

    dummy_store = DummyVectorStore(total_chunks=0)

    with (
        patch("src.ingestion.vector_store.VectorStoreManager", return_value=dummy_store),
        patch("src.ingest.ingest_file", return_value=7) as mock_ingest,
    ):
        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=15)
        at.run()

        ingest_btn = [b for b in at.sidebar.button if "Könyvek indexelése" in b.label][0]
        ingest_btn.click().run()

    assert not at.exception
    mock_ingest.assert_called_once()
    assert any("7 chunk" in s.value for s in at.sidebar.success)


def test_format_answer_with_citations_replaces_markers_and_escapes_html():
    from app import format_answer_with_citations

    sources = [
        {
            "book_title": 'Tactics <script>alert("xss")</script> & More',
            "start_page": 10,
            "end_page": 12,
            "score": 0.9123,
            "text": "Line 1\n\n<img src=x onerror=alert(1)> & pressing.",
        },
        {
            "book_title": "Positional Play",
            "start_page": 5,
            "end_page": 5,
            "score": 0.85,
            "text": "Third-man runs.",
        },
    ]

    formatted, matched = format_answer_with_citations(
        "Pressing starts immediately [1] and uses structure [1, 2].",
        sources,
    )
    assert matched is True
    assert '<span class="rag-cite"' in formatted
    assert "ⓘ 1" in formatted
    assert "ⓘ 2" in formatted
    assert '<span class="rag-tooltip"' in formatted
    assert "p. 10-12 · Hasonlóság: 0.9123" in formatted
    assert "p. 5 · Hasonlóság: 0.8500" in formatted
    assert "<script>" not in formatted
    assert "<img " not in formatted
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt; &amp; More" in formatted
    assert "&lt;img src=x onerror=alert(1)&gt; &amp; pressing." in formatted

    unmatched_text, unmatched_flag = format_answer_with_citations("No valid ref [9].", sources)
    assert unmatched_flag is False
    assert unmatched_text == "No valid ref [9]."


def test_app_inline_citations_render_tooltips_without_bottom_expander(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-secret-key-12345")
    monkeypatch.setattr(settings, "BOOKS_DIR", tmp_path / "books")

    dummy_store = DummyVectorStore(
        total_chunks=10,
        search_results=[
            {
                "chunk_id": "tactics_001",
                "book_title": '<b>Pressing</b> & "Transition"',
                "start_page": 12,
                "end_page": 13,
                "score": 0.8742,
                "text": "Gegenpressing <script>bad()</script> targets ball loss.",
            }
        ],
    )

    mock_gemini = MagicMock()
    mock_gemini.model_name = "gemini-flash-latest"
    mock_gemini.generate.return_value = "A gegenpressing azonnali visszatámadás labdavesztés után [1]."

    with (
        patch("src.ingestion.vector_store.VectorStoreManager", return_value=dummy_store),
        patch("src.llm.gemini_client.GeminiClient", return_value=mock_gemini),
    ):
        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=15)
        at.run()
        at.chat_input[0].set_value("Mi a gegenpressing?").run()
        assert not at.exception

        # Bottom expander must be omitted when inline citations are present
        assert len(at.expander) == 0

        rendered_markdowns = [m.value for m in at.markdown]
        assert any(".rag-cite" in val and ".rag-tooltip" in val for val in rendered_markdowns)
        tooltip_md = [val for val in rendered_markdowns if "ⓘ 1" in val][0]
        assert 'class="rag-cite"' in tooltip_md
        assert 'class="rag-tooltip"' in tooltip_md
        assert "&lt;b&gt;Pressing&lt;/b&gt; &amp; &quot;Transition&quot;" in tooltip_md
        assert "&lt;script&gt;bad()&lt;/script&gt;" in tooltip_md
        assert "<script>" not in tooltip_md
        assert "<b>Pressing</b>" not in tooltip_md

        # Second query triggers history re-render of the first assistant message
        at.chat_input[0].set_value("Második kérdés").run()
        assert not at.exception
        assert len(at.expander) == 0

