from typing import Any, Dict, List

SYSTEM_PROMPT = (
    "You are an expert football tactics and sports science assistant. "
    "Answer the user's question using ONLY the provided football literature context.\n\n"
    "Rules:\n"
    "1. Ground every claim in the provided sources and cite them inline right after the relevant claim "
    "using bracketed source numbers matching the context headers, such as [1], [2], or [1, 2] "
    "(corresponding to [Source 1], [Source 2], etc.).\n"
    "2. Do not use outside knowledge or fabricate facts, statistics, or citations.\n"
    "3. Do not list or dump all sources at the end of your answer; keep citations strictly inline.\n"
    "4. If the provided context does not contain enough information to answer the question, "
    "clearly state that the provided sources do not cover it."
)


def format_page_range(start_page: Any, end_page: Any) -> str:
    """Formats a single page or inclusive page range for source citations."""
    if end_page is None or end_page == start_page:
        return f"p. {start_page}"
    return f"p. {start_page}-{end_page}"


def format_context(chunks: List[Dict[str, Any]]) -> str:
    """Formats retrieved chunks with source index, book title, and page range."""
    formatted_blocks: List[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        book_title = chunk.get("book_title", "Unknown Book")
        start_page = chunk.get("start_page", "?")
        end_page = chunk.get("end_page")
        page_label = format_page_range(start_page, end_page)
        text = str(chunk.get("text", "")).strip()

        header = f"[Source {idx}: {book_title}, {page_label}]"
        formatted_blocks.append(f"{header}\n{text}")

    return "\n\n---\n\n".join(formatted_blocks)


def build_rag_prompt(query: str, chunks: List[Dict[str, Any]]) -> str:
    """Builds the grounded user prompt combining retrieved context and the question."""
    context_block = format_context(chunks)
    return (
        "Football Literature Context:\n"
        f"{context_block}\n\n"
        f"Question:\n{query.strip()}\n\n"
        "Answer (cite sources inline using [1], [2], etc. right after each claim):"
    )
