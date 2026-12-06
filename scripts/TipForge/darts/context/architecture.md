# System Architecture: Darts

High-level data and modeling pipeline for `TipForge/darts`:

```text
[tv.dartconnect.com] ──(XSRF + JSON)──▶ scrapers/dartconnect_discovery.py
                                                    │ (tournament & match IDs: mi)
                                                    ▼
[recap.dartconnect.com] ──(async httpx)──▶ scrapers/dartconnect_recap.py
                                                    │
                                                    ▼
[OddsPortal] ──(Selenium / Playwright)──▶ scrapers/oddsportal_darts.py
                                                    │
                                                    ▼
                                    data/raw/ (SQLite/JSON checkpoints)
                                                    │
                                                    ▼
                                    data/processed/ (Parquet: matches, legs, turns, odds)
                                                    │
                                                    ▼
                                    features/player_profiles.py (EMA, checkout, stage, fatigue)
                                                    │
                                                    ▼
                                    models/leg_simulator.py (Monte Carlo / Markov 10k legs)
                                                    │
                                                    ▼
                                    models/calibrate_and_bet.py (L2 LogReg + Walk-Forward ROI)
                                                    │
                                                    ▼
                                    app.py (Streamlit Analytics & Backtest Dashboard)
```
