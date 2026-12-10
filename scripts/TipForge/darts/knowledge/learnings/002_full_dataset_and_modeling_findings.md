# Learning 002: Full-Dataset, Phase Clustering & In-Play Findings

- **Date:** 2026-12-10
- **Dataset:** `data/raw/dartconnect_full.db` (`534.53 MB`: `12,793` matches, `62,792` legs, `977,382` turns, `2,295` OddsPortal rows across `37` tournaments).

---

## 1. Engineering & Scraper Learnings

1. **Playwright Sync API Inside `asyncio` Loop:**
   - Calling `sync_playwright()` inside `async def _async_main()` raises `Playwright Sync API inside the asyncio loop`. Always run `run_oddsportal_collection(...)` *after* `asyncio.run(...)` exits (`scripts/collect_full_dataset.py`).
2. **Exact OddsPortal Regions:**
   - `grand-slam`, `players-championship-finals`, `world-matchplay`, `world-grand-prix`, `premier-league`, `pdc-world-championship`, and `modus-super-series` live under `/darts/world/`, whereas `uk-open` lives under `/darts/united-kingdom/` and `european-championship` under `/darts/europe/`.
3. **Incremental Checkpointing:**
   - `batch_size=25` commits in `DartConnectRecapScraper.scrape_matches` + `seed_from_db()` + `get_scraped_slugs()` allow safe `Ctrl+C` interruption and resume without re-fetching.

## 2. Data & Modeling Learnings

1. **Dataset Composition (`WDF_Other` vs. `PDC`):**
   - `10,972` of `12,793` matches (`85.8%`) are regional/amateur `WDF_Other` events (`2023`, mean `24.98` darts/leg, `p_hold = 57.23%`), while `Floor` (`1,143` matches, `15.64` darts/leg, `p_hold = 62.76%`) and `TV` (`315` matches, `15.74` darts/leg, `p_hold = 62.56%`) represent elite PDC play.
   - Mixing both into a single global prior drags down PDC estimates when prior match count is low.
2. **10+ Prior Matches ("Cold-Start") Effect (`models/full_backtest.py`):**
   - Across `1,013` Walk-Forward OOS matches: when both players have `>= 10` prior DartConnect matches (`n=337`), simulator-to-market correlation jumps from **`0.3421` to `0.5039`**, raw simulator `LogLoss` improves from **`0.7996` to `0.7186`**, and calibrated `LogLoss` reaches **`0.5887`** (within `0.0046` of closing odds `0.5841`).
3. **Phase Independence & Temporal Stability (`features/phase_clustering.py`, `phase_boundary_analysis.py`):**
   - Among PDC pros (`n=3,324` player-matches), the 4 phase indices are nearly orthogonal (`mean off-diagonal r = 0.1736`; `Kiszálló vs Befejezés r = 0.0577`).
   - Lag-1 match-to-match stability: `PPR` (`0.8542`), `idx_osszesitett` (`0.7066`), `idx_setup` (`0.5799`), `idx_tomegeles` (`0.5675`), `idx_kiszallo` (`0.4300`), `idx_befejezes` (`0.3075`).
   - On PDC legs (`15,615` legs), `Kiszálló` (`41–100`, `beta = 4.07`) is the strongest leg-winning driver ahead of `Befejezés` (`<=40`, `beta = 3.79`).
4. **Pre-Match Closing Odds vs. In-Play Comeback Signal:**
   - Pre-match `1/2` closing odds have a `3.07%` mean bookmaker overround (`median 3.37%`), and our best pure model (`Model D`) reached `-0.33%` flat ROI (`n=871`, `Z=-0.06` — near break-even, not yet profitable pre-match).
   - **In-play (`models/inplay_tracking.py`):** Trailing by `1–2` legs after `3–6` legs (`n=12,894`) with positive live `Tömegelés + Setup` advantage doubles comeback win rate (**`32.48%` vs. `16.19%`**, `+16.29 pp`; PDC: **`35.96%` vs. `22.20%`**, `+13.76 pp`), and `Állás + Élő Fázis-indexek` beats `Állás + Élő PPR` at every leg `1..8`.
