import sys
from pathlib import Path
from typing import List, Optional
from unittest.mock import MagicMock, patch

import fitz  # PyMuPDF
import pytest
import requests

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import settings
from src.ingestion.chunker import TextChunker
from src.ingestion.pdf_parser import PDFParser
from src.ingestion.vector_store import VectorStoreManager
from src.llm.base import BaseLLMClient
from src.llm.gemini_client import GeminiClient
from src.rag.engine import EMPTY_RETRIEVAL_MESSAGE, RAGEngine, RAGResponse
from src.rag.prompt import SYSTEM_PROMPT, build_rag_prompt, format_context


class MockLLMClient(BaseLLMClient):
    """Deterministic mock LLM client for offline unit/integration testing."""

    def __init__(self, response_text: str = "Mocked grounded answer [sample_tactics_book, p. 1]."):
        self.response_text = response_text
        self.calls: List[dict] = []

    @property
    def model_name(self) -> str:
        return "mock-gemini-model"

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        self.calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "temperature": temperature,
            }
        )
        return self.response_text


def create_sample_football_pdf(output_path: Path) -> Path:
    """Creates a sample 2-page football tactics PDF for test verification."""
    doc = fitz.open()
    rect = fitz.Rect(50, 50, 550, 750)

    page1 = doc.new_page()
    page1.insert_textbox(
        rect,
        (
            "Tactical Periodization and High Pressing in Modern Football.\n\n"
            "Chapter 1: The Gegenpressing Concept.\n"
            "Gegenpressing is not an obsession with winning the ball back, but an instinct. "
            "When the opponent is in the transition phase after winning possession, they are at their most vulnerable. "
            "Immediate aggressive pressure applied within five seconds of ball loss forces turnovers high up the pitch, "
            "allowing the pressing team to strike immediately towards the opponent goal."
        ),
        fontsize=12,
    )

    page2 = doc.new_page()
    page2.insert_textbox(
        rect,
        (
            "Chapter 2: Positional Play (Juego de Posicion) in Build-up.\n"
            "The objective of Juego de Posicion is creating numerical and positional superiority. "
            "The goalkeeper acts as an extra outfield player forming a 3+2 or 4+2 build-up structure. "
            "The third-man concept is critical: player A passes to player B to find player C in space facing forward."
        ),
        fontsize=12,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    doc.close()
    return output_path


def index_pdf_into_temp_store(pdf_path: Path, db_dir: Path, collection_name: str) -> VectorStoreManager:
    """Parses, chunks, and indexes a PDF into a temporary Qdrant vector store."""
    parser = PDFParser()
    chunker = TextChunker(target_chunk_size=60, chunk_overlap=15)
    pages = parser.parse_pdf(pdf_path)
    chunks = chunker.chunk_book_pages(pages)

    vector_store = VectorStoreManager(db_path=db_dir, collection_name=collection_name)
    vector_store.upsert_chunks(chunks)
    return vector_store


def test_format_context_includes_book_and_pages():
    chunks = [
        {"book_title": "Inverting the Pyramid", "start_page": 42, "end_page": 42, "text": "WM formation."},
        {"book_title": "Zonal Marking", "start_page": 10, "end_page": 12, "text": "Pressing traps."},
    ]
    formatted = format_context(chunks)
    assert "[Source 1: Inverting the Pyramid, p. 42]" in formatted
    assert "[Source 2: Zonal Marking, p. 10-12]" in formatted


def test_prompt_instructs_inline_numbered_citations():
    assert "[1]" in SYSTEM_PROMPT
    assert "[Source 1]" in SYSTEM_PROMPT

    prompt = build_rag_prompt(
        "What is pressing?",
        [{"book_title": "Zonal Marking", "start_page": 10, "end_page": 12, "text": "Pressing traps."}],
    )
    assert "[Source 1: Zonal Marking, p. 10-12]" in prompt
    assert "[1]" in prompt


def test_rag_engine_grounded_answer_with_mock_llm(tmp_path: Path):
    pdf_path = create_sample_football_pdf(tmp_path / "sample_tactics_book.pdf")
    vector_store = index_pdf_into_temp_store(pdf_path, tmp_path / "qdrant", "test_rag")

    try:
        mock_llm = MockLLMClient()
        engine = RAGEngine(vector_store=vector_store, llm_client=mock_llm, top_k=2, score_threshold=0.1)

        response = engine.ask("How does Gegenpressing work after losing possession?")

        assert isinstance(response, RAGResponse)
        assert response.model == "mock-gemini-model"
        assert response.query == "How does Gegenpressing work after losing possession?"
        assert "sample_tactics_book" in response.answer
        assert len(response.sources) > 0
        assert response.sources[0].book_title == "sample_tactics_book"
        assert response.sources[0].start_page == 1

        assert len(mock_llm.calls) == 1
        call = mock_llm.calls[0]
        assert call["system_prompt"] == SYSTEM_PROMPT
        assert "[Source 1: sample_tactics_book, p. 1]" in call["prompt"]
    finally:
        vector_store.client.close()


def test_rag_engine_empty_retrieval_skips_llm(tmp_path: Path):
    pdf_path = create_sample_football_pdf(tmp_path / "sample_tactics_book.pdf")
    vector_store = index_pdf_into_temp_store(pdf_path, tmp_path / "qdrant", "test_empty")

    try:
        mock_llm = MockLLMClient()
        engine = RAGEngine(vector_store=vector_store, llm_client=mock_llm, top_k=3, score_threshold=0.99)

        response = engine.ask("Unrelated topic that will not meet 0.99 cosine similarity")

        assert response.answer == EMPTY_RETRIEVAL_MESSAGE
        assert response.sources == []
        assert response.model == "mock-gemini-model"
        assert len(mock_llm.calls) == 0, "LLM must not be called when no chunks pass score_threshold"
    finally:
        vector_store.client.close()


def test_rag_engine_book_filter(tmp_path: Path):
    pdf_a = create_sample_football_pdf(tmp_path / "book_alpha.pdf")
    vector_store = index_pdf_into_temp_store(pdf_a, tmp_path / "qdrant", "test_filter")

    try:
        mock_llm = MockLLMClient()
        engine = RAGEngine(vector_store=vector_store, llm_client=mock_llm, top_k=3, score_threshold=0.1)

        missing_book_resp = engine.ask("What is Gegenpressing?", book_title="nonexistent_book")
        assert missing_book_resp.sources == []
        assert len(mock_llm.calls) == 0

        matched_book_resp = engine.ask("What is Gegenpressing?", book_title="book_alpha")
        assert len(matched_book_resp.sources) > 0
        assert all(s.book_title == "book_alpha" for s in matched_book_resp.sources)
        assert len(mock_llm.calls) == 1
    finally:
        vector_store.client.close()


def test_gemini_client_missing_api_key_raises():
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiClient(api_key="")


def test_gemini_client_retry_on_429_and_payload_format():
    rate_limited_resp = MagicMock(spec=requests.Response)
    rate_limited_resp.status_code = 429
    rate_limited_resp.headers = {}

    ok_resp = MagicMock(spec=requests.Response)
    ok_resp.status_code = 200
    ok_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "Gegenpressing targets the 5-second transition [Book, p. 1]."}]
                }
            }
        ]
    }

    with patch("src.llm.gemini_client.requests.post", side_effect=[rate_limited_resp, ok_resp]) as mock_post, \
         patch("src.llm.gemini_client.time.sleep") as mock_sleep:
        client = GeminiClient(api_key="test-secret-key", model="gemini-flash-latest", max_retries=2)
        result = client.generate(
            prompt="Explain Gegenpressing",
            system_prompt="Use only context.",
            temperature=0.15,
        )

    assert "Gegenpressing" in result
    assert mock_post.call_count == 2
    mock_sleep.assert_called_once()

    _, kwargs = mock_post.call_args
    assert kwargs["headers"]["x-goog-api-key"] == "test-secret-key"
    assert kwargs["json"]["systemInstruction"] == {"parts": [{"text": "Use only context."}]}
    assert kwargs["json"]["generationConfig"]["temperature"] == 0.15


def test_live_e2e_rag_with_gemini(request: pytest.FixtureRequest, tmp_path: Path):
    run_live = request.config.getoption("--live") or bool(settings.GEMINI_API_KEY.strip())
    if not run_live:
        pytest.skip("Live E2E test skipped: GEMINI_API_KEY not set and --live not passed.")

    pdf_path = create_sample_football_pdf(tmp_path / "sample_tactics_book.pdf")
    vector_store = index_pdf_into_temp_store(pdf_path, tmp_path / "qdrant_live", "test_live_rag")

    try:
        gemini_client = GeminiClient()
        engine = RAGEngine(
            vector_store=vector_store,
            llm_client=gemini_client,
            top_k=3,
            score_threshold=0.15,
        )

        response = engine.ask("How does Gegenpressing work within five seconds of ball loss?")

        assert response.answer, "Expected non-empty answer from Gemini"
        assert len(response.sources) > 0, "Expected at least one cited source"
        assert response.sources[0].book_title == "sample_tactics_book"
        assert response.sources[0].start_page == 1
        assert "sample_tactics_book" in response.answer or "p. 1" in response.answer.lower() or "1" in response.answer
    finally:
        vector_store.client.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", *sys.argv[1:]]))
