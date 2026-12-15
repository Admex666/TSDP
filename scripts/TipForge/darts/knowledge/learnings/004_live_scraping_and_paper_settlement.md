# Learning 004: Live Scraping (TippmixPro / SofaScore) & Paper-Bet Auto-Settlement

**Date:** 2026-12-15  
**Scope:** `live/tippmix_live.py`, `live/sofascore_live.py`, `live/evaluator.py`, `live/paper_trader.py`, `live_app.py`

---

## 1. TippmixPro (`sports2` iframe) & Windows/Streamlit `asyncio`

- **DOM Card & Odds Extraction (`live/tippmix_live.py`):**
  - The primary match container inside `iframe[src*='sports2']` is `.EventItem`. Falling back to generic `div` blocks with 2–6 buttons captures market-level groups (`Hazai` / `Vendég`, `Több, mint 8,5` / `Kevesebb, mint 8,5`, `Döntetlen`) instead of player names.
  - Extract Head-to-Head (1-2 Match Winner) odds from the 2-button `[class*='ButtonsGroup']`, explicitly skipping Over/Under and 1X2 (`Döntetlen`) groups.
- **Windows + Streamlit `NotImplementedError`:**
  - Streamlit/Tornado sets `WindowsSelectorEventLoopPolicy` globally for the process on Windows. Calling `sync_playwright()`—even inside a `ThreadPoolExecutor`—still fails with `NotImplementedError` in `asyncio.base_events.subprocess_exec` because the event loop policy is process-wide.
  - **Fix:** When `sys.platform == "win32"` and `WindowsSelectorEventLoopPolicy` is active, invoke `live.tippmix_live` in an isolated subprocess (`subprocess.run([sys.executable, "-m", "live.tippmix_live", ...])`) and parse its JSON stdout.

---

## 2. SofaScore API Endpoints & Name Matching

- **`www.sofascore.com` vs `api.sofascore.com`:**
  - `https://api.sofascore.com/api/v1/...` returns `403 Forbidden` with `curl_cffi` (`safari15_5` / `safari17_0`).
  - `https://www.sofascore.com/api/v1/...` returns `200 OK` with the Safari iOS profile (`SOFASCORE_BASE_URL` in `live/sofascore_live.py`). All callers (including `live/paper_trader.py`) must use `www.sofascore.com/api/v1`.
- **Finished Darts Matches (`settle_pending_bets`):**
  - `/sport/darts/scheduled-events/{YYYY-MM-DD}` returns `404 Not found` for darts.
  - To fetch finished matches reliably, query `/sport/darts/events/live` to discover active `(uniqueTournament.id, season.id)` pairs (with `(616, 85122)` for PDC World Championship 26/27 as fallback) and query `/unique-tournament/{ut_id}/season/{season_id}/events/last/0`.
- **Abbreviated Player Names (`live/evaluator.py::_names_match`):**
  - SofaScore returns both `"C. Kist"` (`Initial Surname`) and `"Kist C."` (`Surname Initial`). `_names_match` must support both `[initial, surname]` and `[surname, initial]` matching against `[first, ..., surname]`.

---

## 3. Paper-Betting & Cold-Start Prior Observation

- `live/paper_trader.py` logs qualifying signals (`best_edge >= min_edge`) to `data/live/paper_bets.csv` (deduplicated per `(home_player, away_player, pick_side)` while `pending`) and auto-settles them on every refresh cycle.
- **Pandas CSV dtype note:** Reading `paper_bets.csv` with empty string columns (`winner_side`, `settled_at`) infers `float64`; pass `dtype={"winner_side": object, "settled_at": object}` to avoid `FutureWarning` on assignment.
- **Initial Live Observation (2026-12-14 – 2026-12-15):**
  - Out of 40 recorded paper bets (6 settled so far: 1 won, 5 lost, `-4.81u`), all 5 settled losses were pre-match high-odds underdogs (`@ 9.25–14.50`) where an unknown opponent fell back to a `50/50` default prior, creating artificial paper edge.
