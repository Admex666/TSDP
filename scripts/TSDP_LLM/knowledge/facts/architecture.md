# 🏗️ System Architecture

## 📁 Könyvtárszerkezet (tervezett + megvalósított)

```text
TSDP_LLM/
├── AGENTS.md                 # Workforce protokoll és orchestrator szabályok
├── knowledge/                # Perzisztens tudásgráf (INDEX, facts, rules, decisions, product)
├── data/
│   ├── books/                # Forrás PDF fájlok (jelenleg üres)
│   └── qdrant_db/            # Perzisztens lokális Qdrant vektoradatbázis (jelenleg üres)
├── src/
│   ├── config.py             # [KÉSZ] Konfiguráció (.env, útvonalak, modellek)
│   ├── ingest.py             # [KÉSZ] CLI ingestion szkript
│   ├── ingestion/            # [KÉSZ]
│   │   ├── pdf_parser.py     # PyMuPDF szöveg- és oldalszám-kinyerő
│   │   ├── chunker.py        # Sliding-window chunker oldalhatár-követéssel
│   │   └── vector_store.py   # FastEmbed + Qdrant embedded kliens
│   ├── llm/                  # [KÉSZ - Phase 2]
│   │   ├── base.py           # Egységes LLM interfész (BaseLLMClient)
│   │   └── gemini_client.py  # Google AI Studio Gemini API kliens (elsődleges)
│   ├── rag/                  # [KÉSZ - Phase 2]
│   │   ├── prompt.py         # Prompt sablonok és kontextus-összeállítás
│   │   └── engine.py         # RAG pipeline koordinátor (RAGEngine)
│   └── ask.py                # [KÉSZ - Phase 2] CLI kérdező szkript
├── tests/
│   ├── conftest.py           # [KÉSZ] Pytest --live opció
│   ├── test_app.py           # [KÉSZ] Phase 3 Streamlit AppTest suite
│   ├── test_ingestion.py     # [KÉSZ] Phase 1 E2E teszt
│   └── test_rag.py           # [KÉSZ] Phase 2 offline + live RAG teszt
├── app.py                    # [KÉSZ - Phase 3] Streamlit Chat UI
├── requirements.txt
└── .env.example
```

---

## 🔄 Adatfolyamok

### Phase 1: Knowledge Ingestion Flow (✅ Kész)
```text
[PDF Book in data/books/]
           │
           ▼
[PyMuPDF Parser] ────► Szöveg + pontos oldalszámok kinyerése
           │
           ▼
[Custom Chunker] ────► Darabolás (chunk_id, start_page, end_page, book_title)
           │
           ▼
[FastEmbed ONNX] ────► Sűrű vektor embeddingek (BAAI/bge-small-en-v1.5)
           │
           ▼
[Qdrant Local DB] ───► Vektorok + payload tárolása (data/qdrant_db/)
```

### Phase 2 & 3: RAG Query Flow (Phase 2 & 3 ✅ Kód kész)
```text
[Felhasználói kérdés]
         │
         ▼
[FastEmbed] ──► [Qdrant Similarity Search] ──► [Top-K Chunk + Oldalszám metaadat]
                                                          │
                                                          ▼
                                           [Prompt Context Assembler]
                                                          │
                                                          ▼
                                       [Google AI Studio Gemini API]
                                       (elsődleges, .env GEMINI_API_KEY)
                                       (+ opcionális OpenRouter / Ollama)
                                                          │
                                                          ▼
                                        [Válasz + Könyv/Oldalszám források]
                                                          │
                                                          ▼
                                                  [Streamlit UI]
```

---

## 🔗 Kapcsolódó csomópontok
- [[canonical_sources|Canonical Sources]]
- [[../rules/architecture_rules|Architecture Rules]]
- [[../decisions/ADR-002-llm-backend-gemini-pivot|ADR-002: LLM Backend Strategy]]
