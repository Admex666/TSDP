# ADR-001: Visit-by-Visit Data & 3-Level Probabilistic Modeling Architecture

- **Status:** Accepted
- **Date:** 2026-12-06
- **Source:** `handover.md`

---

## Context

Traditional darts models rely on match-level 3-dart averages (`PPR`), which hide consistency, scoring distribution variance, checkout efficiency, and throw-order advantage (`With Throw` vs. `Against Throw`). Furthermore, `DartConnect` provides rich visit-by-visit data primarily for floor events (`Players Championship`) and `UK Open` / `WDF`, while `OddsPortal` provides historical closing odds primarily for TV Majors, `UK Open`, and `WDF World Championship`.

## Decision

1. **Data Collection & Bridging:**
   - Use `httpx` + `asyncio` (5–8 concurrent workers with jitter, no browser) to collect visit-by-visit `DartConnect` data from `tv.dartconnect.com` and `recap.dartconnect.com`.
   - Use `OddsPortal` historical closing odds (via `E:\Data\TSDP\modules\oddsportal.py` / Playwright) for backtesting, leveraging `UK Open` and `WDF World Championship` for direct 1-to-1 matching and `Players Championship` player histories to evaluate TV Major markets.
   - Store raw checkpoints in SQLite/JSON (`data/raw/`) and normalized analytical tables in Parquet/DuckDB (`data/processed/`).

2. **3-Level Modeling Pipeline:**
   - **Level 1 — Pre-Match Player Profile (`features/player_profiles.py`):** Strictly pre-match, time-weighted (EMA) empirical visit-score distributions (`180`, `140+`, `100+`, `60`, low/bust), checkout efficiency segmented by remaining score (`<=40`, `41–100`, `101+`) and closing dart index (`DO (1|2|3)`), venue/stage adjustment (floor vs. TV), and same-day fatigue.
   - **Level 2 — Leg & Match Simulator (`models/leg_simulator.py`):** Monte Carlo / Markov-chain simulator running `10,000` legs in both starting directions (`p_hold_A`, `p_hold_B`), then aggregating to exact tournament format (`First to K legs` or `Best of S sets`) to produce unified probabilities for Match Winner (`1/2`), Handicap, Total Legs (`Over/Under`), and `180s`.
   - **Level 3 — Calibration & Value Filter (`models/calibrate_and_bet.py`):** L2-regularized Logistic Regression taking the simulated probability logit plus contextual features (TV vs. floor, market implied probability), evaluated via strict chronological **Walk-Forward validation** (`LogLoss`, `Calibration`, `ROI` / `Z-score`).

## Consequences

- Secondary markets (Handicap, Over/Under legs, 180s) are derived consistently from the same underlying leg-level simulation.
- Strict pre-match temporal ordering prevents data leakage during backtesting.
- Player name matching between `DartConnect` and `OddsPortal` is a required integration step.
