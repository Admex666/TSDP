# 🗺️ Project Knowledge Index: `TSDP_LLM` (Football Knowledge Base AI)

Ez a dokumentum a projekt perzisztens tudásgráfjának központi navigációs térképe.

---

## 🧭 Vizuális Folyamat: Hol tartunk & Hova jutunk

```mermaid
flowchart LR
    subgraph P1["✅ PHASE 1: Ingestion (KÉSZ)"]
        direction TB
        A["PDF könyvek<br/>(data/books/)"] --> B["PyMuPDF Parser<br/>+ Oldalszámok"]
        B --> C["Custom Chunker<br/>(500 szó / 80 átfedés)"]
        C --> D["FastEmbed ONNX<br/>(bge-small-en-v1.5)"]
        D --> E["Lokális Qdrant DB<br/>(data/qdrant_db/)"]
    end

    subgraph P2["✅ PHASE 2: RAG + Gemini API (KÓD KÉSZ)"]
        direction TB
        F["Kérdés embedding"] --> G["Qdrant Top-K<br/>Retrieval"]
        G --> H["Prompt Assembler<br/>(Kontextus + Források)"]
        H --> I["Google AI Studio<br/>Gemini API (.env)"]
    end

    subgraph P3["✅ PHASE 3: Chat UI (KÓD KÉSZ)"]
        direction TB
        J["Streamlit Chat UI<br/>(app.py)"] --> K["Válasz + Lenyitható<br/>Könyv & Oldalszám"]
    end

    E -. "Valós PDF-ek betöltése" .-> F
    I --> J
```

| Fázis | Állapot | Fő kimenet |
| :--- | :--- | :--- |
| **Phase 1: Knowledge Ingestion** | ✅ **Kész (100%)** | `src/ingest.py`, `src/ingestion/*`, `tests/test_ingestion.py` |
| **Phase 2: RAG & Gemini API** | ✅ **Kód & Offline Tesztek Készek** | `src/llm/gemini_client.py`, `src/rag/engine.py`, `src/ask.py`, `tests/test_rag.py` |
| **Phase 3: Streamlit Chat UI** | ✅ **Kód & Offline Tesztek Készek** | `app.py`, `tests/test_app.py` (`streamlit run app.py`) |

---

## 📚 Tudástár Struktúra

### 1. Állapot és Tervezés
- [[CURRENT_STATE|Current State]] — Hol tartunk most pontosan, mi működik, mi hiányzik.
- [[ROADMAP|Roadmap, Tasks & Changelog]] — Fázisok, feladatlista (Phase 1–3) és változásnapló.

### 2. Termék és Vízió (`knowledge/product/`)
- [[product/product_brief|Product Brief & Functional Spec]] — Célok, user flow, scope és kizárások.

### 3. Tények és Architektúra (`knowledge/facts/`)
- [[facts/canonical_sources|Canonical Sources & Runtime Facts]] — Kanonikus fájlok, útvonalak, `.env` változók, hardver/modell adatok.
- [[facts/architecture|System Architecture]] — Kódstruktúra, ingestion és RAG adatfolyamok.

### 4. Szabályok és Korlátok (`knowledge/rules/`)
- [[rules/architecture_rules|Architectural Rules & Quality Gates]] — Réteghatárok, adatvédelmi/API szabályok, QA követelmények.

### 5. Architektúrális Döntések (`knowledge/decisions/`)
- [[decisions/ADR-001-ingestion-and-storage|ADR-001: Lokális Ingestion és Vektortároló Stack]] — PyMuPDF, saját chunker, FastEmbed ONNX, beágyazott Qdrant.
- [[decisions/ADR-002-llm-backend-gemini-pivot|ADR-002: LLM-Backend Stratégia — Google AI Studio Gemini API]] — Áttérés `.env` Gemini API-kulcsra lokális modellek helyett.

### 6. Tanulságok (`knowledge/learnings/`)
- *(Jelenleg üres — a Phase 2–3 során feltárt tapasztalatok ide kerülnek.)*
