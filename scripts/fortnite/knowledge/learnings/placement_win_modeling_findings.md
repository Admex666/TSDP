# Econometric & ML Modeling Findings (`Expected Placement` & `Win Probability`)

**Date:** 2026-12-23
**Pipeline:** `src/python/placement_win_modeling.py`
**Report:** `reports/placement_win_models.qmd` → `reports/placement_win_models.html`

## 1. Empirical Schema & Modeling Caveats Discovered
1. **`matches.team_size` Semantics:** Stores total lobby teams (e.g., `50` in Duo, `33` in Trio, `16` in Reload), NOT squad size (`2/3/4`). Derive squad size from `playlist` (`Duo`/`Trio`/`Squad`) and normalize placement via `placement_pct = (owner_placement - 1) / GREATEST(n_teams - 1, 1)`.
2. **`damage_events.amount_without_overkill` Sparsity:** NULL on `99.3%` of owner-team dealt hits (`45 / 6,967`), whereas `amount` is `100%` populated (`17,326 / 17,326`). Use `amount` symmetrically for dealt & taken damage rates.
3. **`health_timeline` DBNO Negative Overkill:** `28` rows have negative `health + shield`; clamp `total_hp_t >= 0.0`.
4. **Duration Endogeneity Solution:**
   - **Design A (Dynamic State Panel):** `2,298` causal `30s` post-drop checkpoints (`>= landing_t + 30s`, `<= o_max_t - 10s`), `match_id`-clustered SEs + match-weighted (`1 / n_ckpts`) `LightGBM`/`XGBoost` with `GroupKFold(5)` & temporal (`Release-39.x -> 40.x/41.x`) splits.
   - **Design B (Duration-Free Match Rates & Early-Game):** `94` non-stub Zero Build BR matches (`41` wins), plus `74` Non-Reload robustness subset.

## 2. Core Quantitative Results
- **Design B (`N=94` / `N=74` Non-Reload):**
  - OLS (HC3): $R^2 = 0.4637$ (`N=94`, Max VIF `5.26`, RESET $p = 6.99 \times 10^{-5}$) and $R^2 = 0.6091$ (`N=74`, `dmg_taken_rate` $\beta_{\text{std}} = +0.647, p=0.034$; `human_dmg_rate` $\beta_{\text{std}} = -0.426, p=0.034$).
  - Penalized L2 Logit (5-Fold Stratified CV): `ROC-AUC = 0.6861` (`N=94`, Brier `0.2185`, HL $p = 0.5704$, ECE `0.0643`) and `0.6250` (`N=74`).
- **Design A (`N=2,298` checkpoints):**
  - Match-aggregated `StratifiedGroupKFold(5)` OOF: LGB placement $R^2 = 0.190$, Linear L2 Win AUC $= 0.570$ (mid-game states look similar across `#1` winners and `#2–#5` finalists; Endgame separates `#1` via `first_hit_share_to_t` $p = 1.5 \times 10^{-5}$).
- **Top Actionable Levers (`25th -> 75th` pct counterfactuals):**
  - `team_first_hit_share` (`42.3% -> 66.7%`): **`+8.50 pp`** $P(\text{Win})$ (univariate AUC `0.729`; closed HvH fights won `81.8%` when hitting first vs `29.2%` when hit first).
  - `dmg_taken_rate` (`124.2 -> 57.0 dmg/min`): **`-5.25` pct pts** (`-2.57` 50-team ranks) & **`+6.98 pp`** $P(\text{Win})$.
  - `zone_edge_share` (`36.7% -> 69.4%`, $0.6 \le d/R \le 1.0$): **`-8.50` pct pts** (`-4.16` ranks) & **`+4.06 pp`** $P(\text{Win})$.
  - `human_dmg_rate` (`54.5 -> 132.4 dmg/min`): **`-4.41` pct pts** (`-2.16` ranks) & **`+5.52 pp`** $P(\text{Win})$.
  - `bot_dmg_share` (`61.5% -> 21.1%`): **`-3.58` pct pts** (`-1.76` ranks) & **`+3.38 pp`** $P(\text{Win})$.
