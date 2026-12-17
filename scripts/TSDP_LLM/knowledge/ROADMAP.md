# 🗺️ Roadmap, Tasks & Changelog

## 1. Fázisok és Feladatok

### Phase 1: Knowledge Ingestion Pipeline ✅ (100% Kész)
- [x] **Task 1.1:** Függőségek és konfiguráció (`requirements.txt`, `.env.example`, `src/config.py`)
- [x] **Task 1.2:** PDF szövegkinyerő oldalszám-metaadattal (`src/ingestion/pdf_parser.py`)
- [x] **Task 1.3:** Sliding-window chunker oldalhatár-követéssel (`src/ingestion/chunker.py`)
- [x] **Task 1.4:** FastEmbed + lokális Qdrant vektoradatbázis (`src/ingestion/vector_store.py`)
- [x] **Task 1.5:** CLI batch ingestion pipeline (`src/ingest.py`)
- [x] **Task 1.6:** End-to-end verifikációs teszt (`tests/test_ingestion.py`)

### Phase 2: RAG Engine & Gemini API Backend ✅ (Kód & Offline Tesztek Készek)
- [x] **Task 2.0:** `.env` és `src/config.py` frissítése `GEMINI_API_KEY` és `GEMINI_MODEL` (`gemini-flash-latest`) támogatással.
- [x] **Task 2.1:** Egységes LLM absztrakt interfész (`src/llm/base.py`).
- [x] **Task 2.2:** Google AI Studio Gemini API kliens implementálása (`src/llm/gemini_client.py`).
- [ ] **Task 2.3:** *(Opcionális)* Másodlagos / fallback kliensek (`openrouter_client.py` kulcsrotációval, `ollama_client.py` offline módhoz).
- [x] **Task 2.4:** Prompt sablonok, RAG engine és CLI (`src/rag/prompt.py`, `src/rag/engine.py`, `src/ask.py`) pontos könyv + oldalszám hivatkozással.
- [x] **Task 2.4b:** Automatizált offline RAG tesztek (`tests/test_rag.py` — 6/6 zöld, QA-ellenőrzött).
- [ ] **Task 2.5:** Valós PDF könyvek betöltése (`data/books/`) és live E2E RAG teszt (`pytest tests/test_rag.py --live`).

### Phase 3: Streamlit Chat UI ✅ (Kód & Offline Tesztek Készek)
- [x] **Task 3.1:** Streamlit Chat felület (`app.py`) beszélgetési előzményekkel és oldalsávos indexeléssel.
- [x] **Task 3.2:** Forrásmegjelölő nézet (`render_sources()` — lenyitható könyvcím, oldalszám és idézett szövegrészlet).
- [x] **Task 3.2b:** Automatizált UI tesztek (`tests/test_app.py` — 4/4 zöld, QA-ellenőrzött).
- [ ] **Task 3.3:** *(Opcionális)* Modellváltó / összehasonlító nézet (ha több backend aktív).

---

## 2. Changelog

### 2026-12-17
- **Phase 3 Implementálva & QA-ellenőrizve (Streamlit Chat UI):**
  - Elkészült az `app.py` (Streamlit Chat UI `@st.cache_resource` Qdrant kezeléssel, lenyitható forrásokkal, oldalsávos PDF-indexeléssel és API-kulcs maszkolt hibakezeléssel).
  - Elkészült a `tests/test_app.py` (4 `AppTest` teszt zöld); a `qa-validator` jóváhagyta a Phase 3-at és a teljes offline regressziós csomagot.
- **Phase 2 Implementálva & QA-ellenőrizve (RAG Engine + Gemini API):**
  - Frissült a `src/config.py` és `.env.example` (`GEMINI_API_KEY`, `GEMINI_MODEL="gemini-flash-latest"`, `RAG_TOP_K`, `RAG_SCORE_THRESHOLD`).
  - Elkészült a `src/llm/base.py` (`BaseLLMClient`) és `src/llm/gemini_client.py` (`GeminiClient` `x-goog-api-key` fejléccel és backoff retry-jal).
  - Elkészült a `src/rag/prompt.py`, `src/rag/engine.py` (`RAGEngine`) és a `src/ask.py` CLI kérdező.
  - Elkészült a `tests/test_rag.py` és `tests/conftest.py`; a 6 offline teszt és a Phase 1 `tests/test_ingestion.py` zöld, a `qa-validator` jóváhagyta.
- **Tudásbázis migráció & stratégiai frissítés:**
  - Minden projekt-markdown (a `AGENTS.md` kivételével) migrálva és strukturálva a `knowledge/` könyvtárba (`product/`, `facts/`, `rules/`, `decisions/`, `CURRENT_STATE.md`, `ROADMAP.md`).
  - **ADR-002 rögzítve:** Google AI Studio Gemini API (`GEMINI_API_KEY` `.env`-ben) kijelölve elsődleges LLM-backendnek, kiváltva a lokális 4 GB VRAM modell-kényszert.

### 2026-08-19
- **Phase 1 Complete (Knowledge Ingestion Pipeline):**
  - Létrejött a `src/config.py`, `.env.example`, `src/ingestion/` modulok, `src/ingest.py` és `tests/test_ingestion.py`.
  - Projekt memória inicializálása a `handover_plan.md` alapján.

---

## 🔗 Kapcsolódó csomópontok
- [[INDEX|Knowledge Index]]
- [[CURRENT_STATE|Current State]]
- [[decisions/ADR-002-llm-backend-gemini-pivot|ADR-002: LLM Backend Strategy]]
