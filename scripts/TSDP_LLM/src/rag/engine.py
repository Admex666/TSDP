from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from src.config import settings
from src.ingestion.vector_store import VectorStoreManager
from src.llm.base import BaseLLMClient
from src.rag.prompt import SYSTEM_PROMPT, build_rag_prompt, format_page_range

EMPTY_RETRIEVAL_MESSAGE = (
    "No relevant passages were found in the indexed football literature above the "
    "similarity threshold. Try rephrasing your question, removing the book filter, "
    "or lowering the score threshold."
)


@dataclass(frozen=True)
class RAGSource:
    """Provenance metadata for a retrieved chunk used in a RAG response."""

    book_title: str
    start_page: int
    end_page: int
    score: float
    chunk_id: str = ""
    text: str = ""

    def format_citation(self, index: Optional[int] = None) -> str:
        page_label = format_page_range(self.start_page, self.end_page)
        prefix = f"Source {index}: " if index is not None else ""
        return f"[{prefix}{self.book_title}, {page_label}]"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RAGResponse:
    """Structured output returned by RAGEngine.ask()."""

    answer: str
    sources: List[RAGSource]
    model: str
    query: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "sources": [s.to_dict() for s in self.sources],
            "model": self.model,
            "query": self.query,
        }


class RAGEngine:
    """Coordinates semantic retrieval (VectorStoreManager) and generation (BaseLLMClient)."""

    def __init__(
        self,
        vector_store: VectorStoreManager,
        llm_client: BaseLLMClient,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
        system_prompt: Optional[str] = None,
    ):
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.top_k = top_k if top_k is not None else settings.RAG_TOP_K
        self.score_threshold = (
            score_threshold if score_threshold is not None else settings.RAG_SCORE_THRESHOLD
        )
        self.system_prompt = system_prompt or SYSTEM_PROMPT

    def ask(
        self,
        query: str,
        book_title: Optional[str] = None,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
        temperature: float = 0.2,
    ) -> RAGResponse:
        """Retrieves relevant Top-K chunks and generates a grounded answer with citations."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query must not be empty.")

        effective_top_k = top_k if top_k is not None else self.top_k
        effective_threshold = (
            score_threshold if score_threshold is not None else self.score_threshold
        )

        chunks = self.vector_store.search(
            query=cleaned_query,
            top_k=effective_top_k,
            score_threshold=effective_threshold,
            book_title=book_title,
        )

        if not chunks:
            return RAGResponse(
                answer=EMPTY_RETRIEVAL_MESSAGE,
                sources=[],
                model=self.llm_client.model_name,
                query=cleaned_query,
            )

        user_prompt = build_rag_prompt(cleaned_query, chunks)
        answer = self.llm_client.generate(
            prompt=user_prompt,
            system_prompt=self.system_prompt,
            temperature=temperature,
        )

        sources = [
            RAGSource(
                book_title=str(chunk.get("book_title", "Unknown Book")),
                start_page=int(chunk.get("start_page", 0)),
                end_page=int(chunk.get("end_page", chunk.get("start_page", 0))),
                score=float(chunk.get("score", 0.0)),
                chunk_id=str(chunk.get("chunk_id", "")),
                text=str(chunk.get("text", "")),
            )
            for chunk in chunks
        ]

        return RAGResponse(
            answer=answer,
            sources=sources,
            model=self.llm_client.model_name,
            query=cleaned_query,
        )
