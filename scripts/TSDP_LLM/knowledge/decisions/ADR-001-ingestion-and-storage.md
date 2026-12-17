# ADR-001: Lokális Ingestion és Vektortároló Stack

- **Státusz:** Elfogadva és megvalósítva (Phase 1)
- **Dátum:** 2026-08-19

---

## Kontextus
A projekt célja futballszakirodalmi PDF-ek lokális feldolgozása és gyors szemantikus keresése egy átlagos otthoni hardveren (i5-10400F, 16 GB RAM, GTX 1650 Super 4 GB VRAM), felesleges infrastruktúra-igény nélkül.

## Döntések
1. **PDF Parser — PyMuPDF (`fitz`):** Gyors, pontos oldalszám-megőrzéssel működő szövegkinyerés.
2. **Chunking — Saját Python sliding-window:** Oldalhatár-követéssel (`start_page`, `end_page`), determinisztikus `chunk_id` hash-sel, külső keretrendszer (pl. LangChain) nélkül.
3. **Embedding — FastEmbed (ONNX) + `BAAI/bge-small-en-v1.5`:** PyTorch-mentes ONNX runtime, <200 MB RAM fogyasztás, gyors CPU-futás.
4. **Vektoradatbázis — Beágyazott Qdrant (`QdrantClient(path=...)`):** Lokális fájlrendszer-perzisztencia Docker daemon nélkül, teljes payload szűrési támogatással.

## Következmények
- **Előnyök:** Nulla külső szerverigény, alacsony memóriaterhelés, reprodukálható és könnyen debuggolható pipeline.
- **Kockázatok / Korlátok:** A chunker jelenleg szavas/sliding-window alapú; szkennelt (OCR-t igénylő) PDF-ekhez később külön OCR lépésre lehet szükség.

---

## 🔗 Kapcsolódó csomópontok
- [[../facts/canonical_sources|Canonical Sources]]
- [[../rules/architecture_rules|Architecture Rules]]
