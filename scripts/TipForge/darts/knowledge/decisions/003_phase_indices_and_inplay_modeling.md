# ADR-003: 4-Phase Indices, Tier-Separated Priors & In-Play Modeling

- **Status:** Accepted
- **Date:** 2026-12-10
- **Sources:** `features/phase_clustering.py`, `features/phase_boundary_analysis.py`, `models/phase_feature_models.py`, `models/inplay_tracking.py`

---

## Context

In the initial 3-level pipeline (`ADR-001`), player skill was modeled via a single global field prior and 6 coarse scoring bins, and evaluated only pre-match on `1/2` closing odds. Testing on `12,793` matches (`977,382` turns) revealed two structural issues:
1. Mixing `10,972` amateur `WDF_Other` matches (`24.98` darts/leg) with `1,662` elite PDC matches (`15.6–15.7` darts/leg) distorted the global prior.
2. A single 3-dart average (`PPR`) hides distinct, nearly independent skills among PDC pros (`mean off-diagonal r = 0.1736` across phases).

## Decision

1. **4-Phase Turn Decomposition (`Széles kiszálló` Optimal Boundaries):**
   - Classify every played turn by `prev_score` into:
     - **Tömegelés** (`> 240`): power scoring (`mean`, `100+`/`140+`/`180` rates).
     - **Setup** (`131–240`): positioning toward a finish (`<= 100` reach rate, bogey avoidance).
     - **Kiszálló** (`41–130`): combination finishing zone (`hit rate`, `<= 40` leave rate).
     - **Befejezés** (`<= 40`): direct double checkout (`hit rate`, `DO (1|2|3)` speed).
   - Selected over `Baseline (>200 | 101-200 | 41-100 | <=40)` after 6-config grid search showed highest Match CV `ROC-AUC` (`0.9633` PDC) and Leg CV `ROC-AUC` (`0.9973` PDC).

2. **Tier-Separated Priors & Phase-Specific EMA Decay (`models/phase_feature_models.py`):**
   - Isolate `PDC` vs. `WDF` running `ema_ppr` priors and use `50.0` neutral index prior (`prior_weight = 5`).
   - Tune EMA `alpha` to each phase's empirical lag-1 stability: `Tömegelés` (`0.15`), `Setup` (`0.15`), `Kiszálló` (`0.10`), `Befejezés` (`0.06`, slowest due to `lag-1 r = 0.3075` single-match noise).
   - Fit `StandardScaler` + `PCA(n_components=3)` strictly inside each Walk-Forward training fold (zero PCA leakage; 3 PCs retain `92.30%` variance).

3. **Within-Match (In-Play) Bayesian Tracking (`models/inplay_tracking.py`):**
   - Combine strictly pre-match EMA priors with live turns (`1..5`) and completed legs (`1..8`) using `GroupKFold(groups=mi)` to prevent within-match data leakage.
   - Track the **"Balszerencsés tömegelő" (Comeback Detector)** signal: trailing by `1–2` legs after `3–6` legs while holding positive live `Tömegelés + Setup` advantage.

## Consequences

- `Model D (Pure: Sim + 4 Fázis + PPR)` beats `PPR only` on `10+` match players (`LogLoss 0.6668` vs. `0.6713`) without using market odds.
- In-play `Állás + Élő Fázis-indexek` outperforms `Állás + Élő PPR` at every leg `k = 1..8` and on comeback prediction (`ROC-AUC 0.6792` vs. `0.6690`).
