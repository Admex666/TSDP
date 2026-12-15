# GOALS Playstyle Analytics Report

- **Team-match observations**: 200 (100 matches)
- **Cross-validation**: `GroupKFold(n_splits=5)` grouped by `match_id`
- **Squad OVR control**: `squad_ovr` included as a covariate in all supervised models

## 1. Model Performance (Cross-Validated)

### Target: `is_win`

| Model | CV Accuracy | CV ROC-AUC |
| --- | ---: | ---: |
| LogisticRegression | 0.825 | 0.907 |
| RandomForest | 0.820 | 0.910 |
| GradientBoosting | 0.840 | 0.909 |

### Target: `goal_diff`

| Model | CV R² | CV MAE | CV RMSE |
| --- | ---: | ---: | ---: |
| Ridge | 0.548 | 2.010 | 2.513 |
| RandomForest | 0.505 | 2.076 | 2.629 |
| GradientBoosting | 0.559 | 1.946 | 2.481 |

### Target: `xg_diff`

| Model | CV R² | CV MAE | CV RMSE |
| --- | ---: | ---: | ---: |
| Ridge | 0.627 | 1.354 | 1.717 |
| RandomForest | 0.492 | 1.609 | 2.004 |
| GradientBoosting | 0.592 | 1.410 | 1.795 |

## 2. Top Playstyle Features (Controlling for `squad_ovr`)

### Top Drivers of `is_win`

| Rank | Feature | Std Linear Coef | RF Importance | GB Importance | Combined Score |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `possession_pct` | +0.864 | 0.188 | 0.298 | 0.827 |
| 2 | `shots_total` | +1.792 | 0.128 | 0.204 | 0.788 |
| 3 | `xg_per_shot` | +1.055 | 0.077 | 0.073 | 0.414 |
| 4 | `pass_completion_pct` | +0.663 | 0.049 | 0.086 | 0.307 |
| 5 | `pass_progressiveness` | +0.796 | 0.034 | 0.081 | 0.300 |
| 6 | `shot_accuracy` | +0.940 | 0.033 | 0.026 | 0.263 |
| 7 | `tilt_pct` | +0.645 | 0.066 | 0.024 | 0.263 |
| 8 | `shots_inside_box_ratio` | +0.309 | 0.062 | 0.075 | 0.251 |
| 9 | `xt_carry` | -0.224 | 0.091 | 0.012 | 0.216 |
| 10 | `verticality_pct` | +0.531 | 0.019 | 0.049 | 0.187 |

### Top Drivers of `goal_diff`

| Rank | Feature | Std Linear Coef | RF Importance | GB Importance | Combined Score |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `shots_total` | +2.411 | 0.275 | 0.263 | 1.000 |
| 2 | `possession_pct` | +0.135 | 0.265 | 0.221 | 0.619 |
| 3 | `xg_per_shot` | +1.206 | 0.084 | 0.120 | 0.421 |
| 4 | `pass_completion_pct` | +0.744 | 0.056 | 0.087 | 0.280 |
| 5 | `defensive_actions` | -1.549 | 0.017 | 0.029 | 0.272 |
| 6 | `tilt_pct` | +0.697 | 0.047 | 0.068 | 0.239 |
| 7 | `verticality_pct` | +0.855 | 0.038 | 0.055 | 0.234 |
| 8 | `interceptions` | +1.262 | 0.016 | 0.009 | 0.205 |
| 9 | `shot_accuracy` | +0.684 | 0.014 | 0.021 | 0.138 |
| 10 | `tackles_successful` | +0.863 | 0.006 | 0.005 | 0.133 |

### Top Drivers of `xg_diff`

| Rank | Feature | Std Linear Coef | RF Importance | GB Importance | Combined Score |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `shots_total` | +1.601 | 0.376 | 0.395 | 1.000 |
| 2 | `tilt_pct` | +0.607 | 0.245 | 0.175 | 0.491 |
| 3 | `possession_pct` | +0.906 | 0.129 | 0.146 | 0.427 |
| 4 | `progressive_passes_completed` | -0.944 | 0.010 | 0.014 | 0.218 |
| 5 | `pass_progressiveness` | +0.607 | 0.025 | 0.027 | 0.171 |
| 6 | `avg_recovery_time_seconds` | +0.670 | 0.012 | 0.015 | 0.163 |
| 7 | `verticality_pct` | +0.409 | 0.027 | 0.061 | 0.160 |
| 8 | `pass_completion_pct` | +0.478 | 0.028 | 0.029 | 0.149 |
| 9 | `interceptions` | +0.575 | 0.012 | 0.010 | 0.138 |
| 10 | `tackles_successful` | +0.485 | 0.008 | 0.008 | 0.115 |

## 3. Playstyle Archetypes (K-Means Clustering)

- **Silhouette Score**: `0.136`

| Archetype | N | Win Rate | Avg Goal Diff | Avg xG Diff | Avg OVR | Formation | Build-Up | Defining High Traits | Defining Low Traits |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| **Ball-Carrying Threat / Territorial Dominance** (#0) | 80 | 80.0% | +2.35 | +2.07 | 84.2 | 4-2-3-1 | Long | xt_carry (+0.84σ), tilt_pct (+0.81σ), shots_total (+0.70σ) | avg_recovery_time_seconds (-0.52σ), pass_progressiveness (-0.23σ) |
| **Progressive Passing / Vertical** (#1) | 55 | 36.4% | -0.87 | -1.12 | 79.6 | 4-2-3-1 | Long | pass_progressiveness (+0.79σ), verticality_pct (+0.47σ), tackles_successful (+0.32σ) | tilt_pct (-0.66σ), pass_completion_pct (-0.46σ) |
| **Patient Recovery / Clinical** (#3) | 55 | 21.8% | -2.22 | -1.86 | 78.4 | 4-2-3-1 | Long | avg_recovery_time_seconds (+0.74σ), shot_accuracy (+0.26σ), shots_inside_box_ratio (+0.26σ) | shots_total (-1.06σ), interceptions (-0.91σ) |
| **High-Line / Possession** (#2) | 10 | 0.0% | -1.80 | +nan | 67.7 | 4-4-2 | Balanced | defensive_depth (+0.62σ), possession_pct (+0.45σ), avg_recovery_time_seconds (+0.19σ) | shot_accuracy (-3.29σ), shots_inside_box_ratio (-2.90σ) |
