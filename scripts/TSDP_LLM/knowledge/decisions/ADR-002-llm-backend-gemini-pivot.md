# ADR-002: LLM-Backend Stratégia — Áttérés Google AI Studio Gemini API-ra

- **Státusz:** Aktív (frissítve: 2026-12-17)
- **Korábbi döntés (2026-08-19):** Dual backend kizárólag lokális Ollamával (`qwen2.5:3b` / `7b`) és OpenRouter free modellekkel (API-kulcs rotációval).

---

## Kontextus
Eredetileg a 4 GB VRAM-os lokális GPU (GTX 1650 Super) korlátai miatt 3B–7B quantizált lokális Ollama modellekre és OpenRouter free kulcsrotációra terveztük a Phase 2 RAG motort.
2026-12-17-én a projekt tulajdonosa jelezte, hogy **Google AI Studio Gemini API-kulcsot tud bekötni `.env`-be**, így nincs szükség arra, hogy a rendszer lokális modellekre hagyatkozzon.

## Döntés
1. **Elsődleges LLM-backend:** **Google AI Studio Gemini API** (`.env`-ben tárolt `GEMINI_API_KEY` segítségével).
2. **Lokális LLM (Ollama) státusza:** Nem kötelező alapértelmezett függőség; a `src/llm/base.py` közös interfész mögött opcionális/másodlagos backendként megtartható, ha offline futtatásra vagy benchmarkra lenne szükség.
3. **OpenRouter státusza:** Opcionális másodlagos/fallback backend maradhat a közös interfész alatt, de a fejlesztési prioritás a Gemini API kliens (`src/llm/gemini_client.py`) megvalósítása.

## Következmények
- **Előnyök:**
  - Sokkal erősebb nyelvi és taktikai érvelési minőség (pl. Gemini Flash / Pro modellek), mint egy 4 GB VRAM-ra szorított 3B lokális modellnél.
  - Nincs lokális VRAM/RAM szűk keresztmetszet válaszgeneráláskor.
  - Egyszerűbb konfiguráció és gyorsabb Phase 2 szállítás.
- **Adatvédelmi szabály:** Továbbra is érvényes a [[../rules/architecture_rules|minimális külső kontextus szabály]] — csak a releváns Top-K chunkok kerülnek az API felé.

---

## 🔗 Kapcsolódó csomópontok
- [[ADR-001-ingestion-and-storage|ADR-001: Ingestion & Storage]]
- [[../facts/architecture|System Architecture]]
- [[../ROADMAP|Roadmap & Tasks]]
