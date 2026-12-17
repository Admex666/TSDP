# 📍 Current State (Aktuális állapot)

- **Aktuális fázis:** **Phase 1, 2 & 3 kódbázis kész** → **Valós könyvek betöltése & élő tesztelés a Streamlit UI-ban**
- **Utolsó frissítés:** 2026-12-17

---

## ✅ Ami működik és készen áll
- **PDF feldolgozás (`src/ingestion/pdf_parser.py`):** PyMuPDF alapú szövegkinyerés oldalszámok megőrzésével.
- **Chunking (`src/ingestion/chunker.py`):** Sliding-window darabolás oldalhatár-követéssel és determinisztikus hash-eléssel.
- **Lokális Embedding & Vektor DB (`src/ingestion/vector_store.py`):** FastEmbed (`BAAI/bge-small-en-v1.5`) + beágyazott Qdrant (`data/qdrant_db/`).
- **CLI Ingestion (`src/ingest.py`):** Batch feldolgozó szkript `--file`, `--dir` és `--reindex` opciókkal.
- **Phase 2 LLM & RAG Engine (`src/llm/`, `src/rag/`, `src/ask.py`):**
  - Egységes `BaseLLMClient` interfész (`src/llm/base.py`) és Google AI Studio `GeminiClient` (`src/llm/gemini_client.py`, `.env` `GEMINI_API_KEY`-vel).
  - `RAGEngine` (`src/rag/engine.py`) és `prompt.py` szigorú könyv + oldalszám forrásmegjelöléssel és üres-retrieval védelemmel.
  - Parancssori kérdező (`src/ask.py`).
- **Phase 3 Streamlit Chat UI (`app.py`, `tests/test_app.py`):**
  - Böngészős chat felület (`streamlit run app.py`) munkamenet-előzményekkel, lenyitható könyv/oldalszám forráshivatkozásokkal, oldalsávos könyv-indexelő gombbal és paraméterezhető retrieval/temperature beállításokkal.
  - 4 headless `AppTest` teszt (`tests/test_app.py`) zöld.
- **Tesztek:** `tests/test_ingestion.py` (Phase 1 E2E), `tests/test_rag.py` (6 offline/mocked teszt) és `tests/test_app.py` (4 UI teszt) mind zöld.

---

## ⏳ Ami még hiányzik / következő lépések
- **Valós adatok:** `data/books/` és `data/qdrant_db/` jelenleg üres — valós futballkönyvek (PDF) még nincsenek betöltve (elvégezhető CLI-ből: `python src/ingest.py` vagy a Streamlit oldalsáv gombjával).
- **Live Gemini E2E teszt:** A `GEMINI_API_KEY` hitelesítése és a `gemini-flash-latest` elérhetősége működik, de a live RAG E2E teszt futtatásakor a Google AI Studio átmeneti `HTTP 503` (high demand) hibát adott — később érdemes újrafuttatni (`pytest tests/test_rag.py --live`) vagy közvetlenül a Streamlit UI-ban kipróbálni.

---

## 🚧 Kockázatok / Nyitott pontok
- A Google AI Studio `GEMINI_API_KEY` bekötésével a lokális 4 GB VRAM korlát már **nem blokkoló tényező** (ld. [[decisions/ADR-002-llm-backend-gemini-pivot|ADR-002]]).
- Szkennelt (kép alapú) PDF könyvek esetén OCR támogatás jelenleg nincs a `PDFParser`-ben.

---

## 🔗 Kapcsolódó csomópontok
- [[INDEX|Knowledge Index]]
- [[ROADMAP|Roadmap & Changelog]]
- [[facts/canonical_sources|Canonical Sources]]
