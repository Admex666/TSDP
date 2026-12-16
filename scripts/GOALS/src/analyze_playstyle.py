"""Playstyle modeling and archetype clustering for GOALS match analytics.

Uses the team-match modeling dataset produced by ``build_features.py`` to:
1. Fit interpretable linear (LogisticRegression / Ridge) and tree-based
   (RandomForest / GradientBoosting) models with match-grouped cross-validation
   to rank playstyle features controlling for ``squad_ovr``.
2. Cluster team-match performances with K-Means on standardized playstyle
   features into 3-4 archetypes and evaluate win rate, goal_diff, and xg_diff.
3. Save ``feature_importance.csv`` and ``playstyle_report.md`` and print a summary.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from build_features import DEFAULT_DB_PATH, DEFAULT_OUTPUT_PATH, build_modeling_dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
REPORTS_DIR = ROOT_DIR / "reports"
DEFAULT_IMPORTANCE_PATH = DATA_DIR / "feature_importance.csv"
DEFAULT_REPORT_PATH = REPORTS_DIR / "playstyle_report.md"

BASE_PLAYSTYLE_FEATURES = [
    # Control variables (squad quality, opponent gap, pre-match experience/form, home advantage)
    "squad_ovr",
    "ovr_diff",
    "pac_diff",
    "def_diff",
    "is_home",
    "pre_match_played",
    "pre_match_win_rate",
    "pre_match_recent5_win_rate",
    "pre_match_played_diff",
    "pre_match_win_rate_diff",
    "user_skill_rating",
    "skill_rating_diff",
    # Tactical & formation structure
    "defensive_depth",
    "form_defenders",
    "form_midfielders",
    "form_attackers",
    "num_wide_players",
    "num_central_mids",
    "formation_width_ratio",
    # Volume & territory
    "possession_pct",
    "pass_completion_pct",
    "progressive_passes_completed",
    "pass_progressiveness",
    "verticality_pct",
    "tilt_pct",
    "xt_pass",
    "xt_carry",
    "xt_pass_share",
    # Tempo & efficiency ratios
    "passes_per_min_possession",
    "passes_per_match_min",
    "passes_per_shot",
    "prog_passes_per_shot",
    "xt_per_pass",
    "xt_per_possession_min",
    "shots_per_possession_min",
    "def_actions_per_opp_poss_min",
    "counter_attack_share",
    # Shooting & defending
    "shots_total",
    "shots_inside_box_ratio",
    "xg_per_shot",
    "shot_accuracy",
    "tackles_successful",
    "interceptions",
    "defensive_actions",
    "avg_recovery_time_seconds",
    "counter_attacks",
    "ppda",
    "counterpress_recoveries",
]

CLUSTER_FEATURES = [
    "defensive_depth",
    "possession_pct",
    "pass_completion_pct",
    "pass_progressiveness",
    "verticality_pct",
    "tilt_pct",
    "xt_pass",
    "xt_carry",
    "shots_total",
    "shots_inside_box_ratio",
    "shot_accuracy",
    "tackles_successful",
    "interceptions",
    "avg_recovery_time_seconds",
]


def _select_valid_features(df: pd.DataFrame, candidates: list[str]) -> list[str]:
    """Keep numeric columns that exist, have >=1 non-null value, and have >0 variance."""
    valid: list[str] = []
    for col in candidates:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        if series.notna().sum() == 0:
            continue
        if series.nunique(dropna=True) <= 1:
            continue
        valid.append(col)
    return valid


def _add_build_up_dummies(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """One-hot encode ``build_up`` when at least 2 distinct values exist."""
    if "build_up" not in df.columns:
        return df, []
    vals = df["build_up"].dropna().astype(str)
    if vals.nunique() < 2:
        return df, []
    dummies = pd.get_dummies(df["build_up"].fillna("Unknown"), prefix="build_up", dtype=float)
    # Drop reference column if >2 categories to reduce collinearity, keep all if 2 for clarity
    if dummies.shape[1] > 2:
        dummies = dummies.iloc[:, 1:]
    out = pd.concat([df, dummies], axis=1)
    return out, list(dummies.columns)


def _normalize_01(values: np.ndarray) -> np.ndarray:
    """Min-max normalize an array to [0, 1], returning zeros if constant."""
    arr = np.asarray(values, dtype=float)
    max_val = np.nanmax(arr) if len(arr) else 0.0
    if max_val <= 0:
        return np.zeros_like(arr)
    return arr / max_val


def _evaluate_classification(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    cv: GroupKFold,
) -> tuple[dict[str, dict[str, float]], pd.DataFrame]:
    """Fit LogisticRegression, RandomForest, and GradientBoosting for ``is_win``."""
    models: dict[str, Pipeline] = {
        "LogisticRegression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", RandomForestClassifier(n_estimators=200, max_depth=4, random_state=42)),
            ]
        ),
        "GradientBoosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=42)),
            ]
        ),
    }

    metrics: dict[str, dict[str, float]] = {}
    fitted: dict[str, Pipeline] = {}

    for name, pipe in models.items():
        preds = cross_val_predict(pipe, X, y, groups=groups, cv=cv, method="predict")
        acc = float(accuracy_score(y, preds))
        auc = np.nan
        try:
            probs = cross_val_predict(pipe, X, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
            if y.nunique() == 2:
                auc = float(roc_auc_score(y, probs))
        except Exception:
            pass
        metrics[name] = {"cv_accuracy": acc, "cv_roc_auc": auc}
        pipe.fit(X, y)
        fitted[name] = pipe

    lin_coef = fitted["LogisticRegression"].named_steps["model"].coef_[0]
    rf_imp = fitted["RandomForest"].named_steps["model"].feature_importances_
    gb_imp = fitted["GradientBoosting"].named_steps["model"].feature_importances_

    imp_df = pd.DataFrame(
        {
            "target": "is_win",
            "feature": X.columns,
            "linear_coef_std": lin_coef,
            "abs_linear_coef": np.abs(lin_coef),
            "rf_importance": rf_imp,
            "gb_importance": gb_imp,
        }
    )
    imp_df["combined_score"] = (
        _normalize_01(imp_df["abs_linear_coef"].to_numpy())
        + _normalize_01(imp_df["rf_importance"].to_numpy())
        + _normalize_01(imp_df["gb_importance"].to_numpy())
    ) / 3.0
    imp_df = imp_df.sort_values("combined_score", ascending=False).reset_index(drop=True)
    imp_df["rank"] = np.arange(1, len(imp_df) + 1)
    return metrics, imp_df


def _evaluate_regression(
    target_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    cv: GroupKFold,
) -> tuple[dict[str, dict[str, float]], pd.DataFrame]:
    """Fit Ridge, RandomForest, and GradientBoosting for continuous targets."""
    models: dict[str, Pipeline] = {
        "Ridge": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0, random_state=42)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", RandomForestRegressor(n_estimators=200, max_depth=4, random_state=42)),
            ]
        ),
        "GradientBoosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", GradientBoostingRegressor(n_estimators=100, max_depth=2, random_state=42)),
            ]
        ),
    }

    metrics: dict[str, dict[str, float]] = {}
    fitted: dict[str, Pipeline] = {}

    for name, pipe in models.items():
        preds = cross_val_predict(pipe, X, y, groups=groups, cv=cv)
        metrics[name] = {
            "cv_r2": float(r2_score(y, preds)),
            "cv_mae": float(mean_absolute_error(y, preds)),
            "cv_rmse": float(root_mean_squared_error(y, preds)),
        }
        pipe.fit(X, y)
        fitted[name] = pipe

    lin_coef = fitted["Ridge"].named_steps["model"].coef_
    rf_imp = fitted["RandomForest"].named_steps["model"].feature_importances_
    gb_imp = fitted["GradientBoosting"].named_steps["model"].feature_importances_

    imp_df = pd.DataFrame(
        {
            "target": target_name,
            "feature": X.columns,
            "linear_coef_std": lin_coef,
            "abs_linear_coef": np.abs(lin_coef),
            "rf_importance": rf_imp,
            "gb_importance": gb_imp,
        }
    )
    imp_df["combined_score"] = (
        _normalize_01(imp_df["abs_linear_coef"].to_numpy())
        + _normalize_01(imp_df["rf_importance"].to_numpy())
        + _normalize_01(imp_df["gb_importance"].to_numpy())
    ) / 3.0
    imp_df = imp_df.sort_values("combined_score", ascending=False).reset_index(drop=True)
    imp_df["rank"] = np.arange(1, len(imp_df) + 1)
    return metrics, imp_df


def _name_archetype(z_series: pd.Series) -> str:
    """Create a concise descriptive label from a cluster's top z-score features."""
    top_pos = z_series.sort_values(ascending=False).head(2)
    labels = []
    label_map = {
        "possession_pct": "Possession",
        "pass_completion_pct": "High-Accuracy Passing",
        "pass_progressiveness": "Progressive Passing",
        "verticality_pct": "Vertical",
        "tilt_pct": "Territorial Dominance",
        "xt_pass": "High Pass-Threat",
        "xt_carry": "Ball-Carrying Threat",
        "shots_total": "High-Volume Shooting",
        "shots_inside_box_ratio": "Box-Focused",
        "shot_accuracy": "Clinical",
        "tackles_successful": "Aggressive Tackling",
        "interceptions": "Passing-Lane Pressing",
        "defensive_depth": "High-Line",
        "avg_recovery_time_seconds": "Patient Recovery",
    }
    for feat, val in top_pos.items():
        if val > 0.25:
            labels.append(label_map.get(feat, feat))
    return " / ".join(labels) if labels else "Balanced All-Round"


def run_clustering(df: pd.DataFrame, requested_k: int = 4) -> tuple[pd.DataFrame, float | None, list[str]]:
    """Cluster team-match rows into playstyle archetypes using K-Means."""
    feats = _select_valid_features(df, CLUSTER_FEATURES)
    if len(df) < 4 or not feats:
        return pd.DataFrame(), None, feats

    k = min(requested_k, max(2, len(df) // 3))
    if k >= len(df):
        k = max(2, len(df) - 1)

    prep = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    X_scaled = prep.fit_transform(df[feats])

    km = KMeans(n_clusters=k, n_init=20, random_state=42)
    labels = km.fit_predict(X_scaled)
    sil = float(silhouette_score(X_scaled, labels)) if 2 <= k < len(df) else None

    clustered = df.copy()
    clustered["archetype_id"] = labels
    z_df = pd.DataFrame(X_scaled, columns=feats, index=df.index)

    summaries: list[dict[str, Any]] = []
    for cid in sorted(clustered["archetype_id"].unique()):
        mask = clustered["archetype_id"] == cid
        sub = clustered.loc[mask]
        mean_z = z_df.loc[mask].mean()
        top_high = [f"{f} ({v:+.2f}σ)" for f, v in mean_z.sort_values(ascending=False).head(3).items()]
        top_low = [f"{f} ({v:+.2f}σ)" for f, v in mean_z.sort_values(ascending=True).head(2).items()]

        dom_form = sub["formation"].mode().iloc[0] if "formation" in sub and not sub["formation"].dropna().empty else "N/A"
        dom_bu = sub["build_up"].mode().iloc[0] if "build_up" in sub and not sub["build_up"].dropna().empty else "N/A"

        summaries.append(
            {
                "archetype_id": int(cid),
                "archetype_name": _name_archetype(mean_z),
                "n_team_matches": int(len(sub)),
                "win_rate": float(sub["is_win"].mean()),
                "avg_goal_diff": float(sub["goal_diff"].mean()),
                "avg_xg_diff": float(sub["xg_diff"].mean()),
                "avg_squad_ovr": float(sub["squad_ovr"].mean()),
                "dominant_formation": dom_form,
                "dominant_build_up": dom_bu,
                "high_traits": ", ".join(top_high),
                "low_traits": ", ".join(top_low),
            }
        )

    summary_df = pd.DataFrame(summaries).sort_values("win_rate", ascending=False).reset_index(drop=True)
    return summary_df, sil, feats


def _build_markdown_report(
    df: pd.DataFrame,
    n_splits: int,
    model_metrics: dict[str, dict[str, dict[str, float]]],
    importances: pd.DataFrame,
    cluster_summary: pd.DataFrame,
    silhouette: float | None,
) -> str:
    """Format modeling and clustering findings into a Markdown report."""
    lines: list[str] = [
        "# GOALS Playstyle Analytics Report",
        "",
        f"- **Team-match observations**: {len(df)} ({df['match_id'].nunique()} matches)",
        f"- **Cross-validation**: `GroupKFold(n_splits={n_splits})` grouped by `match_id`",
        f"- **Squad OVR control**: `squad_ovr` included as a covariate in all supervised models",
        "",
    ]

    if len(df) < 30:
        lines.extend(
            [
                f"> **Sample Size Note**: Current dataset has {len(df)} team-match rows. "
                "Interpret cross-validated metrics and cluster boundaries as exploratory until more matches are scraped.",
                "",
            ]
        )

    lines.append("## 1. Model Performance (Cross-Validated)")
    lines.append("")
    for target, models in model_metrics.items():
        lines.append(f"### Target: `{target}`")
        lines.append("")
        if target == "is_win":
            lines.append("| Model | CV Accuracy | CV ROC-AUC |")
            lines.append("| --- | ---: | ---: |")
            for m, vals in models.items():
                auc_str = f"{vals['cv_roc_auc']:.3f}" if not np.isnan(vals["cv_roc_auc"]) else "N/A"
                lines.append(f"| {m} | {vals['cv_accuracy']:.3f} | {auc_str} |")
        else:
            lines.append("| Model | CV R² | CV MAE | CV RMSE |")
            lines.append("| --- | ---: | ---: | ---: |")
            for m, vals in models.items():
                lines.append(
                    f"| {m} | {vals['cv_r2']:.3f} | {vals['cv_mae']:.3f} | {vals['cv_rmse']:.3f} |"
                )
        lines.append("")

    lines.append("## 2. Top Playstyle Features (Controlling for `squad_ovr`)")
    lines.append("")
    for target in ("is_win", "goal_diff", "xg_diff"):
        sub = importances[importances["target"] == target].head(10)
        if sub.empty:
            continue
        lines.append(f"### Top Drivers of `{target}`")
        lines.append("")
        lines.append("| Rank | Feature | Std Linear Coef | RF Importance | GB Importance | Combined Score |")
        lines.append("| ---: | --- | ---: | ---: | ---: | ---: |")
        for _, r in sub.iterrows():
            lines.append(
                f"| {int(r['rank'])} | `{r['feature']}` | {r['linear_coef_std']:+.3f} | "
                f"{r['rf_importance']:.3f} | {r['gb_importance']:.3f} | {r['combined_score']:.3f} |"
            )
        lines.append("")

    lines.append("## 3. Playstyle Archetypes (K-Means Clustering)")
    lines.append("")
    if silhouette is not None:
        lines.append(f"- **Silhouette Score**: `{silhouette:.3f}`")
        lines.append("")
    if not cluster_summary.empty:
        lines.append(
            "| Archetype | N | Win Rate | Avg Goal Diff | Avg xG Diff | Avg OVR | Formation | Build-Up | Defining High Traits | Defining Low Traits |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |")
        for _, r in cluster_summary.iterrows():
            lines.append(
                f"| **{r['archetype_name']}** (#{r['archetype_id']}) | {r['n_team_matches']} | "
                f"{r['win_rate']:.1%} | {r['avg_goal_diff']:+.2f} | {r['avg_xg_diff']:+.2f} | "
                f"{r['avg_squad_ovr']:.1f} | {r['dominant_formation']} | {r['dominant_build_up']} | "
                f"{r['high_traits']} | {r['low_traits']} |"
            )
        lines.append("")
    else:
        lines.append("Insufficient rows to compute K-Means archetypes.")
        lines.append("")

    return "\n".join(lines)


def analyze_playstyle(
    df: pd.DataFrame,
    n_clusters: int = 4,
    importance_path: Path = DEFAULT_IMPORTANCE_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Run supervised models and K-Means clustering, saving CSV and Markdown outputs."""
    if df.empty or df["match_id"].nunique() < 2:
        raise ValueError("Need at least 2 matches (4 team-match rows) to run playstyle analysis.")

    df_model, build_up_cols = _add_build_up_dummies(df)
    all_candidates = BASE_PLAYSTYLE_FEATURES + build_up_cols
    n_matches = int(df_model["match_id"].nunique())
    n_splits = min(5, n_matches)
    cv = GroupKFold(n_splits=n_splits)
    groups = df_model["match_id"]

    model_metrics: dict[str, dict[str, dict[str, float]]] = {}
    imp_frames: list[pd.DataFrame] = []

    # 1. Classification: is_win
    win_df = df_model[df_model["is_win"].notna()].copy()
    win_features = _select_valid_features(win_df, all_candidates)
    if win_features and win_df["is_win"].nunique() == 2 and win_df["match_id"].nunique() >= 2:
        win_cv = GroupKFold(n_splits=min(5, int(win_df["match_id"].nunique())))
        m_win, imp_win = _evaluate_classification(
            win_df[win_features], win_df["is_win"].astype(int), win_df["match_id"], win_cv
        )
        model_metrics["is_win"] = m_win
        imp_frames.append(imp_win)

    # 2. Regression: goal_diff
    gd_df = df_model[df_model["goal_diff"].notna()].copy()
    gd_features = _select_valid_features(gd_df, all_candidates)
    if gd_features and gd_df["match_id"].nunique() >= 2:
        gd_cv = GroupKFold(n_splits=min(5, int(gd_df["match_id"].nunique())))
        m_gd, imp_gd = _evaluate_regression(
            "goal_diff", gd_df[gd_features], gd_df["goal_diff"].astype(float), gd_df["match_id"], gd_cv
        )
        model_metrics["goal_diff"] = m_gd
        imp_frames.append(imp_gd)

    # 3. Regression: xg_diff (exclude xg_per_shot to avoid target leakage)
    xg_df = df_model[df_model["xg_diff"].notna()].copy()
    xg_candidates = [c for c in all_candidates if c != "xg_per_shot"]
    xg_features = _select_valid_features(xg_df, xg_candidates)
    if xg_features and xg_df["match_id"].nunique() >= 2:
        xg_cv = GroupKFold(n_splits=min(5, int(xg_df["match_id"].nunique())))
        m_xg, imp_xg = _evaluate_regression(
            "xg_diff", xg_df[xg_features], xg_df["xg_diff"].astype(float), xg_df["match_id"], xg_cv
        )
        model_metrics["xg_diff"] = m_xg
        imp_frames.append(imp_xg)

    importances = pd.concat(imp_frames, ignore_index=True) if imp_frames else pd.DataFrame()
    if not importances.empty:
        importance_path.parent.mkdir(parents=True, exist_ok=True)
        importances.to_csv(importance_path, index=False)

    # 4. K-Means Archetypes
    cluster_summary, silhouette, _ = run_clustering(df_model, requested_k=n_clusters)

    report_md = _build_markdown_report(df_model, n_splits, model_metrics, importances, cluster_summary, silhouette)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")

    return importances, cluster_summary, report_md


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze GOALS playstyle drivers and archetypes.")
    parser.add_argument("--input", type=Path, default=None, help="Optional path to modeling_dataset.csv/.parquet")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Path to goals_analytics.db (used if --input omitted)")
    parser.add_argument("--clusters", type=int, default=4, help="Number of K-Means archetypes (default: 4)")
    parser.add_argument("--importance-out", type=Path, default=DEFAULT_IMPORTANCE_PATH)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.input is not None:
        if args.input.suffix.lower() == ".parquet":
            df = pd.read_parquet(args.input)
        else:
            df = pd.read_csv(args.input)
    else:
        df = build_modeling_dataset(args.db)

    importances, cluster_summary, report_md = analyze_playstyle(
        df,
        n_clusters=args.clusters,
        importance_path=args.importance_out,
        report_path=args.report_out,
    )
    print(report_md)
    print(f"Saved feature importances -> {args.importance_out} ({len(importances)} rows)")
    print(f"Saved playstyle report    -> {args.report_out}")


if __name__ == "__main__":
    main()
