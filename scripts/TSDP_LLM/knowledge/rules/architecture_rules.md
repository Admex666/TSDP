# 🛡️ Architectural Rules & Quality Gates

Ezek a szabályok kötelező érvényűek minden fejlesztési fázisban.

---

## 1. Architektúra és réteghatárok
- **Nincs LangChain / felesleges keretrendszer:** A chunkolás, retrieval, prompt-összeállítás és LLM-absztrakció tiszta Pythonban készül, rejtett absztrakciós rétegek nélkül.
- **Egységes LLM-interfész:** Minden LLM-backend (`gemini_client.py`, opcionálisan `openrouter_client.py`, `ollama_client.py`) közös absztrakt interfészen (`src/llm/base.py`) keresztül érhető el, és ugyanazt a RAG pipeline-t használja.
- **Beágyazott lokális infrastruktúra:** A Qdrant lokális fájlrendszer módban fut (`QdrantClient(path=...)`), Docker/Kubernetes nélkül.
- **Forráskövetés:** Minden retrieval találatnak és RAG válasznak meg kell őriznie és fel kell tüntetnie a forráskönyv címét és az oldalszám-tartományt (`start_page`, `end_page`).

---

## 2. Adatvédelem és biztonság
- **Lokális tudásbázis:** A teljes PDF-könyvtár és a vektordatabázis kizárólag lokálisan tárolódik (`data/books/`, `data/qdrant_db/`).
- **Minimális külső kontextus:** Külső LLM API-nak (Google AI Studio Gemini API / OpenRouter) **soha** nem küldhető át a teljes könyvtár — kizárólag a retrieval által kiválasztott releváns Top-K chunkok kerülnek a promptba.
- **Titkos kulcsok kezelése:** API-kulcsok (`GEMINI_API_KEY`, `OPENROUTER_API_KEYS`) kizárólag a `.env` fájlban tárolhatók, kódban vagy dokumentációban tilos hardkódolni őket.
- **Jogszerű források:** Csak jogszerűen hozzáférhető futballkönyvek kerülhetnek a `data/books/` mappába.

---

## 3. Minőségbiztosítás (Quality Gates)
- Minden új modulhoz vagy fázishoz verifikációs teszt szükséges (`tests/`).
- A `qa-validator` jóváhagyása kötelező a fázisok lezárása előtt (ld. `AGENTS.md`).

---

## 🔗 Kapcsolódó csomópontok
- [[../INDEX|Knowledge Index]]
- [[../facts/architecture|System Architecture]]
- [[../decisions/ADR-001-ingestion-and-storage|ADR-001: Ingestion & Storage]]
