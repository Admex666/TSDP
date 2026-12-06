# Architecture Rules & Quality Gates

Non-negotiable engineering boundaries and modeling rules for `TipForge/darts`.

---

## 1. Module Boundaries

```text
scrapers/   → External HTTP/browser collection & raw checkpointing only. No feature math or modeling.
features/   → Leakage-free pre-match player profile transformations from processed data.
models/     → Simulation (Monte Carlo / Markov), calibration, and walk-forward backtesting.
data/       → Raw checkpoints (data/raw/) and normalized analytical tables (data/processed/).
config.py   → Single source of truth for categories, paths, rate limits, and model hyperparameters.
app.py      → Streamlit analysis & backtest dashboard (presentation only; no scraping or training logic).
```

## 2. Scraping & Rate-Limit Rules

- **DartConnect:** Concurrency must stay within `5–8` parallel requests (`~5–8 req/s`) with polite random jitter to avoid Cloudflare blocks from a single IP.
- **Checkpointing:** All scrapers must be resumable/idempotent by skipping already-collected `mi` match IDs.
- **Inertia Extraction:** Always extract `<script data-page="app" type="application/json">` from `recap.dartconnect.com/games/{mi}` HTML rather than relying on `X-Inertia-Version` headers (prevents `409` responses).

## 3. Modeling & Validation Integrity

- **Zero Future Leakage:** Level 1 player profiles (`features/player_profiles.py`) must be strictly pre-match (only matches completed *before* the target match timestamp).
- **Chronological Validation Only:** Walk-Forward time-split validation is mandatory. Random K-Fold cross-validation is **forbidden** for time-series betting data.
- **Evaluation Metrics:** Always report `LogLoss`, calibration, and `ROI` / `Z-score` against closing odds.
