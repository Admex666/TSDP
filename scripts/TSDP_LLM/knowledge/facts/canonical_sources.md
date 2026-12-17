# 📌 Canonical Sources & Runtime Facts

Ez a dokumentum rögzíti a projekt kanonikus forrásait, útvonalait és környezeti változóit.

---

## 📂 Kanonikus kódfájlok és könyvtárak

| Terület | Kanonikus forrás | Leírás |
| :--- | :--- | :--- |
| Konfiguráció | [src/config.py](file:///E:/Data/TSDP/scripts/TSDP_LLM/src/config.py) | Pydantic `Settings` osztály (`.env` betöltés, alapértelmezett modellek, útvonalak) |
| Környezeti sablon | [.env.example](file:///E:/Data/TSDP/scripts/TSDP_LLM/.env.example) | Környezeti változók mintája |
| Függőségek | [requirements.txt](file:///E:/Data/TSDP/scripts/TSDP_LLM/requirements.txt) | Python csomagok listája |
| PDF Parser | [src/ingestion/pdf_parser.py](file:///E:/Data/TSDP/scripts/TSDP_LLM/src/ingestion/pdf_parser.py) | PyMuPDF alapú oldalszintű szövegkinyerés |
| Chunker | [src/ingestion/chunker.py](file:///E:/Data/TSDP/scripts/TSDP_LLM/src/ingestion/chunker.py) | Sliding-window szövegdaraboló oldalhatár-követéssel |
| Vector Store | [src/ingestion/vector_store.py](file:///E:/Data/TSDP/scripts/TSDP_LLM/src/ingestion/vector_store.py) | FastEmbed ONNX + beágyazott Qdrant kliens |
| CLI Ingestion | [src/ingest.py](file:///E:/Data/TSDP/scripts/TSDP_LLM/src/ingest.py) | Batch PDF-feldolgozó parancssori szkript |
| E2E Teszt | [tests/test_ingestion.py](file:///E:/Data/TSDP/scripts/TSDP_LLM/tests/test_ingestion.py) | Szintetikus PDF alapú ingestion és keresési teszt |
| Forrás PDF-ek | `data/books/` | Jogszerűen hozzáférhető futballkönyvek helye |
| Vektoradatbázis | `data/qdrant_db/` | Lokális perzisztens Qdrant tároló |

---

## ⚙️ Technikai és hardver tények

- **Python verzió:** Python 3.13
- **Alapértelmezett embedding modell:** `BAAI/bge-small-en-v1.5` (FastEmbed ONNX, <200 MB RAM)
- **Chunk méret / átfedés:** `CHUNK_SIZE = 500` szó, `CHUNK_OVERLAP = 80` szó (`src/config.py`)
- **Qdrant collection:** `football_knowledge`
- **Cél hardver (helyi futtatáshoz):** i5-10400F CPU, 16 GB RAM, GeForce GTX 1650 Super (4 GB VRAM)

---

## 🔑 Környezeti változók (`.env`)

- **Jelenlegi (`.env.example`):** `DATA_DIR`, `BOOKS_DIR`, `QDRANT_PATH`, `COLLECTION_NAME`, `EMBEDDING_MODEL_NAME`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OPENROUTER_API_KEYS`, `OPENROUTER_MODEL`
- **Tervezett kiegészítés (Phase 2):** `GEMINI_API_KEY` (Google AI Studio), `GEMINI_MODEL` (pl. `gemini-2.5-flash` vagy aktuális ingyenes/támogatott Gemini modell)

---

## 🔗 Kapcsolódó csomópontok
- [[../INDEX|Knowledge Index]]
- [[architecture|System Architecture]]
- [[../CURRENT_STATE|Current State]]
