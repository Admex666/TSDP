# 🎯 Product Brief & Functional Spec: Football Knowledge Base AI (`TSDP_LLM`)

- **One-sentence pitch:** Egy Football Knowledge Base AI, amely futballkönyvekből lokálisan felépített tudásbázis alapján természetes nyelvű kérdésekre válaszol, pontos forrásmegjelöléssel (könyvcím és oldalszám).
- **Problem statement:** A futballszakirodalomban található információk nagy mennyiségű, nehezen kereshető anyagban vannak szétszórva, ezért nehéz gyorsan releváns tudást megtalálni és összekapcsolni.
- **Target audience:** Futballszakmai és elemzői felhasználók, elsősorban a projekt tulajdonosa.

---

## 📋 Functional Scope

### Must-have funkciók
- Futballkönyvek (PDF) feldolgozása kijelölt könyvtárból (`data/books/`).
- Szöveg kinyerése oldalszám-metaadatok megőrzésével.
- Szöveg chunkokra bontása oldalhatár-követéssel.
- Lokális embeddingek készítése és tárolása lokális vektordatabázisban (`data/qdrant_db/`).
- Természetes nyelvű kérdések alapján releváns könyvrészletek keresése.
- RAG-alapú válaszgenerálás pontos könyv- és oldalszám-forrásokkal.
- **LLM-backend:** Google AI Studio Gemini API (`.env`-ben megadott API-kulccsal), opcionálisan összehasonlítható más backendekkel (pl. OpenRouter / Ollama) ugyanazon a RAG kontextuson.
- Egyszerű Streamlit chat UI a tudásbázissal való interakcióhoz és források megjelenítéséhez.

### Out of scope (V1–V3)
- Futballadatok és event/tracking adatok integrációja az első három fázisban.
- Saját LLM modell fejlesztése vagy újratanítása.
- Fizetős enterprise infrastruktúra (Kubernetes, Docker Swarm, stb.).
- V3 utáni funkciók.

---

## 🔄 End-to-End User Flow

1. A felhasználó elhelyezi a jogszerűen hozzáférhető futballkönyveket (PDF) a `data/books/` könyvtárban.
2. Az ingestion pipeline (`src/ingest.py`) beolvassa a PDF-eket, kinyeri a szöveget és az oldalszámokat.
3. A chunker darabolja a szöveget, a FastEmbed lokális embeddingeket készít, a Qdrant pedig elmenti a vektorokat és metaadatokat.
4. A felhasználó természetes nyelven kérdést tesz fel a Chat UI-ban.
5. A rendszer embeddinget készít a kérdésből, és megkeresi a legrelevánsabb könyvrészleteket (Top-K chunk).
6. A RAG engine összeállítja a kontextust, és elküldi a kiválasztott LLM-backendnek (elsődlegesen Google AI Studio Gemini API).
7. A rendszer megjeleníti a választ és a hivatkozott könyv- és oldalszám-forrásokat.

---

## 🔗 Kapcsolódó csomópontok
- [[INDEX|Knowledge Index]]
- [[../facts/architecture|System Architecture]]
- [[../decisions/ADR-002-llm-backend-gemini-pivot|ADR-002: LLM Backend Strategy]]
- [[../ROADMAP|Roadmap & Tasks]]
