# GOALS Playstyle Analytics Report

- **Team-match observations**: 200 (100 matches)
- **Cross-validation**: `GroupKFold(n_splits=5)` grouped by `match_id`
- **Squad OVR control**: `squad_ovr` included as a covariate in all supervised models

## 1. Model Performance (Cross-Validated)

### Target: `is_win`

| Model | CV Accuracy | CV ROC-AUC |
| --- | ---: | ---: |
| LogisticRegression | 0.810 | 0.908 |
| RandomForest | 0.850 | 0.936 |
| GradientBoosting | 0.840 | 0.932 |

### Target: `goal_diff`

| Model | CV R² | CV MAE | CV RMSE |
| --- | ---: | ---: | ---: |
| Ridge | 0.540 | 1.977 | 2.534 |
| RandomForest | 0.608 | 1.809 | 2.341 |
| GradientBoosting | 0.627 | 1.766 | 2.282 |

### Target: `xg_diff`

| Model | CV R² | CV MAE | CV RMSE |
| --- | ---: | ---: | ---: |
| Ridge | 0.724 | 1.165 | 1.476 |
| RandomForest | 0.573 | 1.456 | 1.836 |
| GradientBoosting | 0.642 | 1.294 | 1.681 |

## 2. Top Playstyle Features (Controlling for `squad_ovr`)

### Top Drivers of `is_win`

| Rank | Feature | Std Linear Coef | RF Importance | GB Importance | Combined Score |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `def_actions_per_opp_poss_min` | +1.233 | 0.117 | 0.273 | 0.946 |
| 2 | `possession_pct` | +1.471 | 0.091 | 0.106 | 0.723 |
| 3 | `passes_per_shot` | -0.865 | 0.078 | 0.127 | 0.573 |
| 4 | `shots_per_possession_min` | +0.854 | 0.077 | 0.092 | 0.527 |
| 5 | `ovr_diff` | +0.714 | 0.071 | 0.092 | 0.476 |
| 6 | `shots_total` | +0.874 | 0.058 | 0.010 | 0.378 |
| 7 | `xg_per_shot` | +0.889 | 0.033 | 0.020 | 0.321 |
| 8 | `avg_recovery_time_seconds` | +1.006 | 0.025 | 0.002 | 0.303 |
| 9 | `shot_accuracy` | +1.047 | 0.016 | 0.006 | 0.291 |
| 10 | `shots_inside_box_ratio` | +0.522 | 0.026 | 0.056 | 0.261 |

### Top Drivers of `goal_diff`

| Rank | Feature | Std Linear Coef | RF Importance | GB Importance | Combined Score |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `def_actions_per_opp_poss_min` | +1.341 | 0.250 | 0.237 | 0.906 |
| 2 | `passes_per_shot` | -1.527 | 0.197 | 0.149 | 0.744 |
| 3 | `shots_per_possession_min` | -0.224 | 0.161 | 0.164 | 0.484 |
| 4 | `shots_total` | +1.871 | 0.009 | 0.007 | 0.356 |
| 5 | `xt_per_possession_min` | +0.833 | 0.081 | 0.063 | 0.345 |
| 6 | `avg_recovery_time_seconds` | +1.259 | 0.005 | 0.009 | 0.243 |
| 7 | `ovr_diff` | +0.676 | 0.044 | 0.039 | 0.235 |
| 8 | `xg_per_shot` | +0.774 | 0.018 | 0.033 | 0.209 |
| 9 | `defensive_actions` | -1.135 | 0.003 | 0.001 | 0.208 |
| 10 | `possession_pct` | +0.196 | 0.048 | 0.060 | 0.184 |

### Top Drivers of `xg_diff`

| Rank | Feature | Std Linear Coef | RF Importance | GB Importance | Combined Score |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `def_actions_per_opp_poss_min` | +1.398 | 0.160 | 0.205 | 0.847 |
| 2 | `shots_per_possession_min` | +0.600 | 0.219 | 0.254 | 0.810 |
| 3 | `xt_per_possession_min` | +0.483 | 0.136 | 0.079 | 0.426 |
| 4 | `ovr_diff` | +0.512 | 0.068 | 0.108 | 0.369 |
| 5 | `passes_per_shot` | -0.512 | 0.139 | 0.026 | 0.368 |
| 6 | `avg_recovery_time_seconds` | +1.347 | 0.006 | 0.017 | 0.353 |
| 7 | `shots_total` | +0.714 | 0.047 | 0.071 | 0.335 |
| 8 | `possession_pct` | +0.507 | 0.053 | 0.075 | 0.301 |
| 9 | `xt_per_pass` | -0.625 | 0.015 | 0.013 | 0.188 |
| 10 | `tilt_pct` | +0.202 | 0.045 | 0.027 | 0.153 |

## 3. Playstyle Archetypes (K-Means Clustering)

- **Silhouette Score**: `0.136`

| Archetype | N | Win Rate | Avg Goal Diff | Avg xG Diff | Avg OVR | Formation | Build-Up | Defining High Traits | Defining Low Traits |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| **Ball-Carrying Threat / Territorial Dominance** (#0) | 80 | 80.0% | +2.35 | +2.07 | 84.2 | 4-2-3-1 | Long | xt_carry (+0.84σ), tilt_pct (+0.81σ), shots_total (+0.70σ) | avg_recovery_time_seconds (-0.52σ), pass_progressiveness (-0.23σ) |
| **Progressive Passing / Vertical** (#1) | 55 | 36.4% | -0.87 | -1.12 | 79.6 | 4-2-3-1 | Long | pass_progressiveness (+0.79σ), verticality_pct (+0.47σ), tackles_successful (+0.32σ) | tilt_pct (-0.66σ), pass_completion_pct (-0.46σ) |
| **Patient Recovery / Clinical** (#3) | 55 | 21.8% | -2.22 | -1.86 | 78.4 | 4-2-3-1 | Long | avg_recovery_time_seconds (+0.74σ), shot_accuracy (+0.26σ), shots_inside_box_ratio (+0.26σ) | shots_total (-1.06σ), interceptions (-0.91σ) |
| **High-Line / Possession** (#2) | 10 | 0.0% | -1.80 | +nan | 67.7 | 4-4-2 | Balanced | defensive_depth (+0.62σ), possession_pct (+0.45σ), avg_recovery_time_seconds (+0.19σ) | shot_accuracy (-3.29σ), shots_inside_box_ratio (-2.90σ) |
