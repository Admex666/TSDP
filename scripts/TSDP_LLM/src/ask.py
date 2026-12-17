import argparse
import sys
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from src.config import settings
from src.ingestion.vector_store import VectorStoreManager
from src.llm.gemini_client import GeminiClient
from src.rag.engine import RAGEngine


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Query the indexed football literature knowledge base using Gemini RAG."
    )
    parser.add_argument("question", type=str, help="Question to ask the knowledge base.")
    parser.add_argument(
        "--book",
        type=str,
        default=None,
        help="Optional book title filter (matches PDF filename stem).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=settings.RAG_TOP_K,
        help=f"Maximum number of retrieved chunks (default: {settings.RAG_TOP_K}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=settings.RAG_SCORE_THRESHOLD,
        help=f"Minimum cosine similarity score (default: {settings.RAG_SCORE_THRESHOLD}).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="LLM sampling temperature (default: 0.2).",
    )
    args = parser.parse_args()

    try:
        llm_client = GeminiClient()
    except ValueError as exc:
        print(f"❌ Configuration error: {exc}", file=sys.stderr)
        sys.exit(1)

    vector_store = VectorStoreManager()
    engine = RAGEngine(
        vector_store=vector_store,
        llm_client=llm_client,
        top_k=args.top_k,
        score_threshold=args.threshold,
    )

    try:
        response = engine.ask(
            query=args.question,
            book_title=args.book,
            top_k=args.top_k,
            score_threshold=args.threshold,
            temperature=args.temperature,
        )
    except Exception as exc:
        print(f"❌ Query failed: {exc}", file=sys.stderr)
        sys.exit(1)

    print("\n==========================================")
    print(f"❓ Question: {response.query}")
    print(f"🤖 Model: {response.model}")
    if args.book:
        print(f"📖 Book filter: {args.book}")
    print("==========================================\n")
    print(response.answer)
    print("\n------------------------------------------")
    if response.sources:
        print(f"📚 Sources ({len(response.sources)}):")
        for idx, source in enumerate(response.sources, start=1):
            print(f"  {idx}. {source.format_citation(idx)} (score: {source.score:.4f})")
    else:
        print("📚 Sources: None (no chunks met the similarity threshold)")
    print("------------------------------------------")


if __name__ == "__main__":
    main()
