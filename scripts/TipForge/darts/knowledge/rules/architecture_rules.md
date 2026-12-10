# Architecture Rules & Quality Gates

Non-negotiable engineering boundaries and modeling rules for `TipForge/darts`.

---

## 1. Module Boundaries

```text
scrapers/   → External HTTP/browser collection & raw checkpointing only (`dartconnect_discovery.py`, `dartconnect_recap.py`, `oddsportal_darts.py`). No feature math or modeling.
scripts/    → Orchestration entrypoints (`collect_full_dataset.py` — calls scrapers outside `asyncio` for Playwright).
features/   → Leakage-free pre-match profiles, EDA & phase clustering (`eda_pilot.py`, `eda_full.py`, `player_profiles.py`, `phase_clustering.py`, `phase_boundary_analysis.py`).
models/     → Simulation, calibration, Walk-Forward & in-play modeling (`leg_simulator.py`, `calibrate_and_bet.py`, `full_backtest.py`, `phase_feature_models.py`, `inplay_tracking.py`).
data/       → Raw checkpoints (`data/raw/`) and normalized analytical tables (`data/processed/`).
reports/    → Quarto `.qmd` / `.html` thesis reports and `reports/figures/*.png`.
config.py   → Single source of truth for categories, paths, rate limits, and model hyperparameters.
```

## 2. Scraping & Rate-Limit Rules

- **DartConnect:** Concurrency must stay within `5–8` parallel requests (`~5–8 req/s`) with polite random jitter to avoid Cloudflare blocks from a single IP.
- **Checkpointing:** All scrapers must be resumable/idempotent by skipping already-collected `mi` match IDs.
- **Inertia Extraction:** Always extract `<script data-page="app" type="application/json">` from `recap.dartconnect.com/games/{mi}` HTML rather than relying on `X-Inertia-Version` headers (prevents `409` responses).

## 3. Modeling & Validation Integrity

- **Zero Future Leakage:** Level 1 player profiles (`features/player_profiles.py`, `models/phase_feature_models.py`) must be strictly pre-match (only matches completed *before* the target match timestamp/date).
- **Chronological & Grouped Validation Only:** Walk-Forward time-split validation is mandatory for pre-match betting evaluation (`StandardScaler` and `PCA` must be fit inside each training fold only). For turn/leg-level within-match CV (`models/inplay_tracking.py`), `GroupKFold(groups=mi)` is mandatory so turns/legs from the same match never leak across train/test. Random K-Fold across turns/matches is **forbidden**.
- **Evaluation Metrics:** Always report `LogLoss`, calibration, `ROC-AUC`, and `ROI` / `Z-score` against closing odds.
