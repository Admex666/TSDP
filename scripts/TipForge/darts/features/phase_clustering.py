"""4-Phase Turn Classification, Player Phase Indices, K-Means Clustering, and Outcome Benchmarks.

Classifies DartConnect 501 Double-Out turns into 4 tactical phases:
1. Tömegelés (prev_score > 200)
2. Setup (101 <= prev_score <= 200)
3. Kiszálló (41 <= prev_score <= 100)
4. Befejezés (prev_score <= 40)

Computes per-match and per-leg phase indices (0-100 & Z-score with shrinkage),
composite phase indices, player-level K-Means clusters (>= 5 matches),
leg/match outcome logistic regression benchmarks (ROC-AUC, LogLoss, standardized betas),
and chronological lag-1 temporal stability.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import PROCESSED_DATA_DIR
from features.eda_pilot import FIGURES_DIR, enrich_turns_with_prev_score

FULL_PROCESSED_DIR: Path = PROCESSED_DATA_DIR / "full"

PHASE_ORDER: tuple[str, ...] = ("tomegeles", "setup", "kiszallo", "befejezes")
PHASE_LABELS_HU: dict[str, str] = {
    "tomegeles": "Tömegelés (>200)",
    "setup": "Setup (101–200)",
    "kiszallo": "Kiszálló (41–100)",
    "befejezes": "Befejezés (≤40)",
}
BOGEY_LEAVES: frozenset[int] = frozenset({159, 162, 163, 165, 166, 168, 169})
DO_SPEED_MAP: dict[str, float] = {
    "DO (1)": 1.0,
    "DO (2)": 2.0 / 3.0,
    "DO (3)": 1.0 / 3.0,
}

# Palette (colorblind-safe, clean editorial)
_PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "amber": "#D97706",
    "coral": "#DC2626",
    "slate": "#64748B",
    "emerald": "#059669",
    "indigo": "#4F46E5",
}


def _setup_plot_style() -> None:
    """Configure clean, publication-grade matplotlib styling."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
        }
    )


def classify_turn_phase(prev_score: pd.Series) -> pd.Series:
    """Classify each turn into one of the 4 tactical phases based on prev_score."""
    conditions = [
        prev_score > 200,
        (prev_score >= 101) & (prev_score <= 200),
        (prev_score >= 41) & (prev_score <= 100),
        prev_score <= 40,
    ]
    choices = ["tomegeles", "setup", "kiszallo", "befejezes"]
    return pd.Series(np.select(conditions, choices, default="tomegeles"), index=prev_score.index)


def prepare_played_turns(turns_df: pd.DataFrame) -> pd.DataFrame:
    """Enrich turns with prev_score, filter to played visits, and classify phases."""
    df = enrich_turns_with_prev_score(turns_df)
    played = df[df["current_score"].notna() & (df["prev_score"] > 0)].copy()

    # Effective points scored: prev_score - current_score handles both busts (0) and checkouts (prev_score)
    played["effective_score"] = (played["prev_score"] - played["current_score"]).clip(lower=0.0, upper=180.0)
    played["phase"] = classify_turn_phase(played["prev_score"])
    played["is_checkout"] = (played["current_score"] == 0).astype(np.float64)
    played["is_100plus"] = (played["effective_score"] >= 100).astype(np.float64)
    played["is_140plus"] = (played["effective_score"] >= 140).astype(np.float64)
    played["is_180"] = (played["effective_score"] == 180).astype(np.float64)
    played["is_bust_low"] = (played["effective_score"] < 45).astype(np.float64)
    played["is_reach_le100"] = (played["current_score"] <= 100).astype(np.float64)
    played["is_avoid_bogey"] = (~played["current_score"].round().isin(BOGEY_LEAVES)).astype(np.float64)
    played["is_leave_le40_miss"] = np.where(
        played["current_score"] > 0,
        (played["current_score"] <= 40).astype(np.float64),
        np.nan,
    )
    played["do_speed"] = played["notable"].map(DO_SPEED_MAP)
    return played


def _zscore_series(s: pd.Series) -> pd.Series:
    """Standardize a Series to mean=0, std=1 ignoring NaNs."""
    valid = s.dropna()
    if len(valid) < 2:
        return pd.Series(0.0, index=s.index, dtype=np.float64)
    std = float(valid.std(ddof=0))
    if std <= 1e-12:
        return pd.Series(0.0, index=s.index, dtype=np.float64)
    return (s - float(valid.mean())) / std


def _aggregate_phase_metrics(
    played: pd.DataFrame,
    group_cols: list[str],
    all_keys: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate raw 4-phase metrics by group_cols and align to all_keys."""
    base = all_keys.drop_duplicates().reset_index(drop=True)

    # 1. Tömegelés (>200)
    t_sub = played[played["phase"] == "tomegeles"]
    t_agg = (
        t_sub.groupby(group_cols, as_index=False)
        .agg(
            n_tomegeles=("effective_score", "count"),
            tomegeles_mean=("effective_score", "mean"),
            tomegeles_100plus_rate=("is_100plus", "mean"),
            tomegeles_140plus_rate=("is_140plus", "mean"),
            tomegeles_180_rate=("is_180", "mean"),
            tomegeles_bust_low_rate=("is_bust_low", "mean"),
        )
    )
    base = base.merge(t_agg, on=group_cols, how="left")

    # 2. Setup (101-200)
    s_sub = played[played["phase"] == "setup"]
    s_agg = (
        s_sub.groupby(group_cols, as_index=False)
        .agg(
            n_setup=("effective_score", "count"),
            setup_mean=("effective_score", "mean"),
            setup_reach_le100_rate=("is_reach_le100", "mean"),
            setup_avoid_bogey_rate=("is_avoid_bogey", "mean"),
        )
    )
    base = base.merge(s_agg, on=group_cols, how="left")

    # 3. Kiszálló (41-100)
    k_sub = played[played["phase"] == "kiszallo"]
    k_agg = (
        k_sub.groupby(group_cols, as_index=False)
        .agg(
            n_kiszallo=("effective_score", "count"),
            kiszallo_co_rate=("is_checkout", "mean"),
            kiszallo_leave_le40_rate=("is_leave_le40_miss", "mean"),
        )
    )
    base = base.merge(k_agg, on=group_cols, how="left")

    # 4. Befejezés (<=40)
    b_sub = played[played["phase"] == "befejezes"]
    b_agg = (
        b_sub.groupby(group_cols, as_index=False)
        .agg(
            n_befejezes=("effective_score", "count"),
            befejezes_co_rate=("is_checkout", "mean"),
            befejezes_do_speed=("do_speed", "mean"),
        )
    )
    base = base.merge(b_agg, on=group_cols, how="left")

    for col in ("n_tomegeles", "n_setup", "n_kiszallo", "n_befejezes"):
        base[col] = base[col].fillna(0).astype(int)

    return base


def _compute_phase_indices_from_raw(
    df: pd.DataFrame,
    shrink_k: float = 1.0,
) -> pd.DataFrame:
    """Convert raw phase metrics into Z-scores and 0-100 indices with shrinkage."""
    out = df.copy()

    # Tömegelés composite raw Z
    z_tom_raw = (
        0.50 * _zscore_series(out["tomegeles_mean"])
        + 0.25 * _zscore_series(out["tomegeles_100plus_rate"])
        + 0.15 * _zscore_series(out["tomegeles_140plus_rate"])
        + 0.10 * _zscore_series(out["tomegeles_180_rate"])
        - 0.15 * _zscore_series(out["tomegeles_bust_low_rate"])
    )
    z_tom_norm = _zscore_series(z_tom_raw.where(out["n_tomegeles"] > 0))
    w_tom = out["n_tomegeles"] / (out["n_tomegeles"] + shrink_k)
    out["z_tomegeles"] = (z_tom_norm.fillna(0.0) * w_tom).astype(np.float64)

    # Setup composite raw Z
    z_set_raw = (
        0.40 * _zscore_series(out["setup_mean"])
        + 0.40 * _zscore_series(out["setup_reach_le100_rate"])
        + 0.20 * _zscore_series(out["setup_avoid_bogey_rate"])
    )
    z_set_norm = _zscore_series(z_set_raw.where(out["n_setup"] > 0))
    w_set = out["n_setup"] / (out["n_setup"] + shrink_k)
    out["z_setup"] = (z_set_norm.fillna(0.0) * w_set).astype(np.float64)

    # Kiszálló composite raw Z (if all visits in zone were checkouts, leave_le40_rate is NaN -> z=0)
    z_kis_leave = _zscore_series(out["kiszallo_leave_le40_rate"]).fillna(0.0)
    z_kis_raw = 0.65 * _zscore_series(out["kiszallo_co_rate"]) + 0.35 * z_kis_leave
    z_kis_norm = _zscore_series(z_kis_raw.where(out["n_kiszallo"] > 0))
    w_kis = out["n_kiszallo"] / (out["n_kiszallo"] + shrink_k)
    out["z_kiszallo"] = (z_kis_norm.fillna(0.0) * w_kis).astype(np.float64)

    # Befejezés composite raw Z
    z_bef_speed = _zscore_series(out["befejezes_do_speed"]).fillna(0.0)
    z_bef_raw = 0.75 * _zscore_series(out["befejezes_co_rate"]) + 0.25 * z_bef_speed
    z_bef_norm = _zscore_series(z_bef_raw.where(out["n_befejezes"] > 0))
    w_bef = out["n_befejezes"] / (out["n_befejezes"] + shrink_k)
    out["z_befejezes"] = (z_bef_norm.fillna(0.0) * w_bef).astype(np.float64)

    for ph in PHASE_ORDER:
        out[f"idx_{ph}"] = np.clip(50.0 + 15.0 * out[f"z_{ph}"], 0.0, 100.0)

    out["idx_osszesitett_equal"] = 0.25 * (
        out["idx_tomegeles"] + out["idx_setup"] + out["idx_kiszallo"] + out["idx_befejezes"]
    )
    return out


def build_player_match_indices(
    played_turns: pd.DataFrame,
    matches_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute per-(mi, side) phase metrics and 0-100/Z-score indices."""
    home_keys = matches_df[["mi"]].assign(side="home")
    away_keys = matches_df[["mi"]].assign(side="away")
    all_keys = pd.concat([home_keys, away_keys], ignore_index=True)

    raw_pm = _aggregate_phase_metrics(played_turns, ["mi", "side"], all_keys)
    pm = _compute_phase_indices_from_raw(raw_pm, shrink_k=1.0)
    return pm


def build_player_leg_indices(
    played_turns: pd.DataFrame,
    legs_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute per-(leg_id, side) phase metrics and 0-100/Z-score indices."""
    leg_keys = legs_df[["id"]].rename(columns={"id": "leg_id"})
    all_keys = pd.concat(
        [leg_keys.assign(side="home"), leg_keys.assign(side="away")],
        ignore_index=True,
    )
    raw_pl = _aggregate_phase_metrics(played_turns, ["leg_id", "side"], all_keys)
    pl = _compute_phase_indices_from_raw(raw_pl, shrink_k=0.5)
    return pl


def add_outcome_weighted_composite(
    pm_df: pd.DataFrame,
    matches_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute outcome-weighted composite index (idx_osszesitett) from match win betas."""
    wide = _pivot_match_sides(pm_df, matches_df)
    valid = wide[wide["home_win"].notna()].copy()
    feat_cols = [f"d_idx_{ph}" for ph in PHASE_ORDER]
    X = valid[feat_cols].to_numpy(dtype=np.float64)
    y = valid["home_win"].to_numpy(dtype=int)

    if len(valid) >= 20 and len(np.unique(y)) == 2:
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(Xs, y)
        raw_w = np.maximum(clf.coef_[0], 0.0)
        if raw_w.sum() <= 1e-9:
            raw_w = np.ones(4, dtype=np.float64)
        weights = raw_w / raw_w.sum()
    else:
        weights = np.full(4, 0.25, dtype=np.float64)

    weight_map = {ph: round(float(w), 4) for ph, w in zip(PHASE_ORDER, weights)}
    out = pm_df.copy()
    out["idx_osszesitett"] = sum(
        float(w) * out[f"idx_{ph}"] for ph, w in zip(PHASE_ORDER, weights)
    )
    return out, weight_map


def _pivot_match_sides(pm_df: pd.DataFrame, matches_df: pd.DataFrame) -> pd.DataFrame:
    """Join home & away player-match indices onto matches_df and compute differences."""
    idx_cols = [f"idx_{ph}" for ph in PHASE_ORDER] + ["idx_osszesitett_equal"]
    if "idx_osszesitett" in pm_df.columns:
        idx_cols.append("idx_osszesitett")

    home_pm = pm_df[pm_df["side"] == "home"][["mi"] + idx_cols].rename(
        columns={c: f"home_{c}" for c in idx_cols}
    )
    away_pm = pm_df[pm_df["side"] == "away"][["mi"] + idx_cols].rename(
        columns={c: f"away_{c}" for c in idx_cols}
    )

    m = matches_df.merge(home_pm, on="mi", how="left").merge(away_pm, on="mi", how="left")
    m["home_win"] = np.where(m["match_winner"].isin([0.0, 1.0]), (m["match_winner"] == 0.0).astype(float), np.nan)
    m["ppr_diff"] = m["home_ppr"] - m["away_ppr"]
    for c in idx_cols:
        m[f"d_{c}"] = m[f"home_{c}"] - m[f"away_{c}"]
    return m


def _pivot_leg_sides(pl_df: pd.DataFrame, legs_df: pd.DataFrame, pm_weights: dict[str, float]) -> pd.DataFrame:
    """Join home & away player-leg indices onto legs_df and compute differences."""
    pl = pl_df.copy()
    pl["idx_osszesitett"] = sum(
        float(pm_weights[ph]) * pl[f"idx_{ph}"] for ph in PHASE_ORDER
    )
    idx_cols = [f"idx_{ph}" for ph in PHASE_ORDER] + ["idx_osszesitett_equal", "idx_osszesitett"]

    home_pl = pl[pl["side"] == "home"][["leg_id"] + idx_cols].rename(
        columns={c: f"home_{c}" for c in idx_cols}
    )
    away_pl = pl[pl["side"] == "away"][["leg_id"] + idx_cols].rename(
        columns={c: f"away_{c}" for c in idx_cols}
    )

    l = legs_df.merge(home_pl, left_on="id", right_on="leg_id", how="left").merge(
        away_pl, left_on="id", right_on="leg_id", how="left", suffixes=("", "_dup")
    )
    l["leg_winner"] = (l["winner_index"] == 0).astype(int)
    l["ppr_diff"] = l["home_ppr"] - l["away_ppr"]
    l["starting_advantage"] = (l["starting_opponent_index"] == 0).astype(int)
    for c in idx_cols:
        l[f"d_{c}"] = l[f"home_{c}"] - l[f"away_{c}"]
    return l


def cluster_players(
    pm_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    min_matches: int = 5,
    k_candidates: tuple[int, ...] = (4, 5),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate player phase indices (>= min_matches) and run K-Means clustering."""
    home_meta = matches_df[["mi", "home_id", "home_name", "home_ppr"]].rename(
        columns={"home_id": "player_id", "home_name": "player_name", "home_ppr": "ppr"}
    ).assign(side="home")
    away_meta = matches_df[["mi", "away_id", "away_name", "away_ppr"]].rename(
        columns={"away_id": "player_id", "away_name": "player_name", "away_ppr": "ppr"}
    ).assign(side="away")
    meta = pd.concat([home_meta, away_meta], ignore_index=True)

    joined = pm_df.merge(meta, on=["mi", "side"], how="inner")
    joined = joined[joined["player_id"].notna() & (joined["player_id"].astype(str).str.len() > 0)].copy()

    player_agg = (
        joined.groupby("player_id", as_index=False)
        .agg(
            player_name=("player_name", "last"),
            matches_played=("mi", "nunique"),
            mean_ppr=("ppr", "mean"),
            idx_tomegeles=("idx_tomegeles", "mean"),
            idx_setup=("idx_setup", "mean"),
            idx_kiszallo=("idx_kiszallo", "mean"),
            idx_befejezes=("idx_befejezes", "mean"),
            idx_osszesitett=("idx_osszesitett", "mean"),
        )
    )
    eligible = player_agg[player_agg["matches_played"] >= min_matches].reset_index(drop=True)

    feat_cols = [f"idx_{ph}" for ph in PHASE_ORDER]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(eligible[feat_cols].to_numpy(dtype=np.float64))

    best_k = k_candidates[0]
    best_sil = -1.0
    best_labels: np.ndarray | None = None
    silhouettes: dict[str, float] = {}

    for k in k_candidates:
        if len(eligible) <= k:
            continue
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        silhouettes[f"k={k}"] = round(sil, 4)
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_labels = labels

    if best_labels is None:
        raise ValueError(f"Not enough eligible players ({len(eligible)}) for K-Means clustering.")

    eligible["cluster_id"] = best_labels

    # Assign descriptive Hungarian cluster labels based on centroid profiles
    centroids = eligible.groupby("cluster_id")[feat_cols + ["idx_osszesitett", "mean_ppr"]].mean()
    centroids["count"] = eligible.groupby("cluster_id").size()
    label_map = _assign_hungarian_cluster_labels(centroids)
    eligible["cluster_label"] = eligible["cluster_id"].map(label_map)

    cluster_summary = []
    for cid, row in centroids.sort_values("idx_osszesitett", ascending=False).iterrows():
        cluster_summary.append(
            {
                "cluster_id": int(cid),
                "cluster_label": label_map[int(cid)],
                "players_count": int(row["count"]),
                "mean_ppr": round(float(row["mean_ppr"]), 2),
                "idx_tomegeles": round(float(row["idx_tomegeles"]), 2),
                "idx_setup": round(float(row["idx_setup"]), 2),
                "idx_kiszallo": round(float(row["idx_kiszallo"]), 2),
                "idx_befejezes": round(float(row["idx_befejezes"]), 2),
                "idx_osszesitett": round(float(row["idx_osszesitett"]), 2),
            }
        )

    info = {
        "min_matches": min_matches,
        "eligible_players": int(len(eligible)),
        "selected_k": int(best_k),
        "silhouette_scores": silhouettes,
        "selected_silhouette": round(best_sil, 4),
        "clusters": cluster_summary,
    }
    return eligible, info


def _assign_hungarian_cluster_labels(centroids: pd.DataFrame) -> dict[int, str]:
    """Deterministically assign Hungarian archetype labels to cluster centroids."""
    c = centroids.copy()
    ordered_by_overall = list(c.sort_values("idx_osszesitett", ascending=False).index)
    assigned: dict[int, str] = {}

    if len(ordered_by_overall) == 1:
        return {int(ordered_by_overall[0]): "Átlagos"}

    top_id = int(ordered_by_overall[0])
    bottom_id = int(ordered_by_overall[-1])
    assigned[top_id] = "All-rounder elit"
    assigned[bottom_id] = "Amatőr / fejlődő"

    remaining = [int(cid) for cid in ordered_by_overall[1:-1]]
    if len(remaining) == 1:
        assigned[remaining[0]] = "Kiegyensúlyozott középmezőny"
    elif len(remaining) >= 2:
        # Distinguish scoring-heavy vs finishing-heavy among middle clusters
        c["finishing_tilt"] = (c["idx_befejezes"] + c["idx_kiszallo"]) - (c["idx_tomegeles"] + c["idx_setup"])
        rem_sorted = sorted(remaining, key=lambda cid: float(c.loc[cid, "finishing_tilt"]))
        assigned[rem_sorted[0]] = "Tömegelő"
        assigned[rem_sorted[-1]] = "Klinikai befejező"
        for mid_idx, cid in enumerate(rem_sorted[1:-1], start=1):
            assigned[cid] = f"Kiegyensúlyozott középmezőny ({mid_idx})" if len(rem_sorted) > 3 else "Kiegyensúlyozott középmezőny"

    return assigned


def _cv_logreg_metrics(df: pd.DataFrame, feature_cols: list[str], target_col: str, n_splits: int = 5) -> dict[str, Any]:
    """Evaluate LogisticRegression with 5-fold StratifiedKFold and return ROC-AUC, LogLoss, and full-fit standardized betas."""
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df[target_col].to_numpy(dtype=int)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(df), dtype=np.float64)

    for tr_idx, va_idx in skf.split(X, y):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_idx])
        X_va = scaler.transform(X[va_idx])
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(X_tr, y[tr_idx])
        oof_probs[va_idx] = clf.predict_proba(X_va)[:, 1]

    auc = float(roc_auc_score(y, oof_probs))
    ll = float(log_loss(y, oof_probs))

    scaler_full = StandardScaler()
    X_full = scaler_full.fit_transform(X)
    clf_full = LogisticRegression(max_iter=1000, random_state=42)
    clf_full.fit(X_full, y)
    betas = {col: round(float(b), 4) for col, b in zip(feature_cols, clf_full.coef_[0])}

    return {
        "n_samples": int(len(df)),
        "roc_auc": round(auc, 4),
        "log_loss": round(ll, 4),
        "standardized_betas": betas,
    }


def evaluate_outcome_benchmarks(
    legs_wide: pd.DataFrame,
    matches_wide: pd.DataFrame,
) -> dict[str, Any]:
    """Run Leg-level and Match-level Logistic Regression benchmark comparisons."""
    # Leg-level
    leg_valid = legs_wide.dropna(
        subset=["leg_winner", "ppr_diff", "starting_advantage"] + [f"d_idx_{ph}" for ph in PHASE_ORDER] + ["d_idx_osszesitett"]
    ).copy()

    leg_specs: dict[str, list[str]] = {
        "PPR különbség": ["ppr_diff"],
        "Kezdőelőny (Starting adv.)": ["starting_advantage"],
        "Tömegelés index": ["d_idx_tomegeles"],
        "Setup index": ["d_idx_setup"],
        "Kiszálló index": ["d_idx_kiszallo"],
        "Befejezés index": ["d_idx_befejezes"],
        "4 Fázis együtt": [f"d_idx_{ph}" for ph in PHASE_ORDER],
        "Összesített + PPR + Kezdő": ["d_idx_osszesitett", "ppr_diff", "starting_advantage"],
    }
    leg_results = {name: _cv_logreg_metrics(leg_valid, cols, "leg_winner") for name, cols in leg_specs.items()}

    # Match-level
    match_valid = matches_wide.dropna(
        subset=["home_win", "ppr_diff"] + [f"d_idx_{ph}" for ph in PHASE_ORDER] + ["d_idx_osszesitett"]
    ).copy()

    match_specs: dict[str, list[str]] = {
        "PPR különbség": ["ppr_diff"],
        "Tömegelés index": ["d_idx_tomegeles"],
        "Setup index": ["d_idx_setup"],
        "Kiszálló index": ["d_idx_kiszallo"],
        "Befejezés index": ["d_idx_befejezes"],
        "4 Fázis együtt": [f"d_idx_{ph}" for ph in PHASE_ORDER],
        "Összesített + PPR": ["d_idx_osszesitett", "ppr_diff"],
    }
    match_results = {name: _cv_logreg_metrics(match_valid, cols, "home_win") for name, cols in match_specs.items()}

    # PDC Elite vs WDF standardized betas for the 4 phases
    is_pdc_match = match_valid["tournament_id"].astype(str).str.lower().str.startswith("pdc")
    match_pdc = match_valid[is_pdc_match]
    match_wdf = match_valid[~is_pdc_match]

    pdc_mi_set = set(matches_wide.loc[matches_wide["tournament_id"].astype(str).str.lower().str.startswith("pdc"), "mi"])
    is_pdc_leg = leg_valid["mi"].isin(pdc_mi_set)
    leg_pdc = leg_valid[is_pdc_leg]
    leg_wdf = leg_valid[~is_pdc_leg]

    phase_cols = [f"d_idx_{ph}" for ph in PHASE_ORDER]
    betas_by_tier = {
        "leg_all": leg_results["4 Fázis együtt"]["standardized_betas"],
        "leg_pdc": _cv_logreg_metrics(leg_pdc, phase_cols, "leg_winner")["standardized_betas"],
        "leg_wdf": _cv_logreg_metrics(leg_wdf, phase_cols, "leg_winner")["standardized_betas"],
        "match_all": match_results["4 Fázis együtt"]["standardized_betas"],
        "match_pdc": _cv_logreg_metrics(match_pdc, phase_cols, "home_win")["standardized_betas"],
        "match_wdf": _cv_logreg_metrics(match_wdf, phase_cols, "home_win")["standardized_betas"],
    }

    return {
        "leg_level": leg_results,
        "match_level": match_results,
        "standardized_betas_by_tier": betas_by_tier,
        "tier_sample_counts": {
            "leg_pdc": int(len(leg_pdc)),
            "leg_wdf": int(len(leg_wdf)),
            "match_pdc": int(len(match_pdc)),
            "match_wdf": int(len(match_wdf)),
        },
    }


def compute_temporal_stability(
    pm_df: pd.DataFrame,
    matches_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute chronological match-to-next-match lag-1 autocorrelation (r) per metric."""
    home_hist = matches_df[["mi", "match_start_date", "fetched_at", "home_id", "home_ppr"]].rename(
        columns={"home_id": "player_id", "home_ppr": "ppr"}
    ).assign(side="home")
    away_hist = matches_df[["mi", "match_start_date", "fetched_at", "away_id", "away_ppr"]].rename(
        columns={"away_id": "player_id", "away_ppr": "ppr"}
    ).assign(side="away")
    hist = pd.concat([home_hist, away_hist], ignore_index=True)

    hist = hist.merge(
        pm_df[["mi", "side", "idx_tomegeles", "idx_setup", "idx_kiszallo", "idx_befejezes", "idx_osszesitett"]],
        on=["mi", "side"],
        how="inner",
    )
    hist = hist[hist["player_id"].notna() & (hist["player_id"].astype(str).str.len() > 0)].copy()
    hist = hist.sort_values(["player_id", "match_start_date", "fetched_at", "mi"]).reset_index(drop=True)

    metrics = ["ppr", "idx_tomegeles", "idx_setup", "idx_kiszallo", "idx_befejezes", "idx_osszesitett"]
    stability: dict[str, dict[str, Any]] = {}

    for col in metrics:
        next_col = hist.groupby("player_id", sort=False)[col].shift(-1)
        pairs = pd.DataFrame({"curr": hist[col], "next": next_col}).dropna()
        r = float(pairs["curr"].corr(pairs["next"])) if len(pairs) >= 10 else 0.0
        stability[col] = {
            "lag1_r": round(r, 4),
            "n_pairs": int(len(pairs)),
        }

    return stability


# ---------------------------------------------------------------------------
# Plotting (4 clean 180-dpi Hungarian-labeled charts)
# ---------------------------------------------------------------------------

def plot_clusters_heatmap(cluster_info: dict[str, Any], out_path: Path) -> None:
    """Plot cluster profiles across the 4 phase indices as a clean annotated heatmap."""
    _setup_plot_style()
    clusters = cluster_info["clusters"]
    labels = [f"{c['cluster_label']}\n(n={c['players_count']:,}, PPR={c['mean_ppr']:.1f})" for c in clusters]
    cols = ["idx_tomegeles", "idx_setup", "idx_kiszallo", "idx_befejezes"]
    col_labels = ["Tömegelés\n(>200)", "Setup\n(101–200)", "Kiszálló\n(41–100)", "Befejezés\n(≤40)"]

    mat = np.array([[c[col] for col in cols] for c in clusters], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=35, vmax=75)

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontweight="bold")
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    ax.grid(False)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            text_color = "white" if val > 58 else "#0F172A"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", color=text_color, fontsize=11, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("Fázis Index (0–100 skála, 50 = átlag)")

    ax.set_title(
        f"Játékos-klaszterek 4-fázisú profilja (K-Means k={cluster_info['selected_k']}, "
        f"Silhouette={cluster_info['selected_silhouette']:.3f}, n={cluster_info['eligible_players']:,} játékos)",
        pad=14,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_outcome_benchmarks(benchmarks: dict[str, Any], out_path: Path) -> None:
    """Plot ROC-AUC comparison on Leg & Match outcomes."""
    _setup_plot_style()
    leg_res = benchmarks["leg_level"]
    match_res = benchmarks["match_level"]

    models = [
        ("PPR különbség", "PPR\nkülönbség"),
        ("Tömegelés index", "Tömegelés\nindex"),
        ("Setup index", "Setup\nindex"),
        ("Kiszálló index", "Kiszálló\nindex"),
        ("Befejezés index", "Befejezés\nindex"),
        ("4 Fázis együtt", "4 Fázis\negyütt"),
    ]
    x = np.arange(len(models))
    width = 0.36

    leg_aucs = [leg_res[k]["roc_auc"] for k, _ in models]
    match_aucs = [match_res[k]["roc_auc"] for k, _ in models]

    leg_n = leg_res["PPR különbség"]["n_samples"]
    match_n = match_res["PPR különbség"]["n_samples"]

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=180)
    bars1 = ax.bar(x - width / 2, leg_aucs, width, label=f"Leg kimenetel (n={leg_n:,})".replace(",", " "), color=_PALETTE["teal"], edgecolor="white")
    bars2 = ax.bar(x + width / 2, match_aucs, width, label=f"Meccs kimenetel (n={match_n:,})".replace(",", " "), color=_PALETTE["navy"], edgecolor="white")

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in models])
    ax.set_ylabel("ROC-AUC (5-szörös keresztvalidáció)")
    ax.set_ylim(0.50, 1.03)
    ax.axhline(0.50, color=_PALETTE["slate"], linestyle=":", linewidth=1.0)
    ax.legend(loc="lower right")
    ax.set_title("Leg és Meccs kimenetel előrejelző ereje: PPR benchmark vs. 4 Fázis Index", pad=12)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_importance_betas(benchmarks: dict[str, Any], out_path: Path) -> None:
    """Plot standardized Logistic Regression betas for PDC Elite vs WDF on Leg and Match win."""
    _setup_plot_style()
    betas = benchmarks["standardized_betas_by_tier"]
    phase_keys = [f"d_idx_{ph}" for ph in PHASE_ORDER]
    phase_labels = ["Tömegelés\n(>200)", "Setup\n(101–200)", "Kiszálló\n(41–100)", "Befejezés\n(≤40)"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), dpi=180, sharey=True)
    x = np.arange(len(phase_keys))
    width = 0.35

    panels = [
        (axes[0], "leg_pdc", "leg_wdf", "Leg győzelem – standardizált hatás (Beta)"),
        (axes[1], "match_pdc", "match_wdf", "Meccs győzelem – standardizált hatás (Beta)"),
    ]

    for ax, pdc_k, wdf_k, title in panels:
        pdc_vals = [betas[pdc_k][pk] for pk in phase_keys]
        wdf_vals = [betas[wdf_k][pk] for pk in phase_keys]
        b1 = ax.bar(x - width / 2, pdc_vals, width, label="PDC Elit", color=_PALETTE["navy"], edgecolor="white")
        b2 = ax.bar(x + width / 2, wdf_vals, width, label="WDF / Egyéb", color=_PALETTE["amber"], edgecolor="white")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3 if h >= 0 else -11),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )
        ax.set_xticks(x)
        ax.set_xticklabels(phase_labels)
        ax.axhline(0, color="#334155", linewidth=0.8)
        ax.set_title(title)
        ax.legend(loc="upper left")

    axes[0].set_ylabel("Standardizált Logisztikus Regressziós Beta")
    fig.suptitle("Melyik játékszituációs fázis dönti el a győzelmet? (PDC Elit vs. WDF)", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_stability_lag1(stability: dict[str, Any], out_path: Path) -> None:
    """Plot chronological match-to-next-match lag-1 autocorrelation (r)."""
    _setup_plot_style()
    items = [
        ("ppr", "PPR (3-nyilas átlag)", _PALETTE["slate"]),
        ("idx_tomegeles", "Tömegelés index (>200)", _PALETTE["navy"]),
        ("idx_setup", "Setup index (101–200)", _PALETTE["teal"]),
        ("idx_kiszallo", "Kiszálló index (41–100)", _PALETTE["amber"]),
        ("idx_befejezes", "Befejezés index (≤40)", _PALETTE["coral"]),
        ("idx_osszesitett", "Összesített Fázis Index", _PALETTE["emerald"]),
    ]

    labels = [lbl for _, lbl, _ in items]
    vals = [stability[k]["lag1_r"] for k, _, _ in items]
    colors = [c for _, _, c in items]

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=180)
    y = np.arange(len(items))
    bars = ax.barh(y, vals, color=colors, height=0.58, edgecolor="white")

    for bar, v in zip(bars, vals):
        ax.annotate(
            f"r = {v:.3f}",
            xy=(v, bar.get_y() + bar.get_height() / 2),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.22 if vals else 0.7)
    ax.set_xlabel("Meccsről meccsre történő lag-1 autokorreláció (Pearson r)")
    ax.set_title("Időbeli stabilitás: Mennyire állandóak a fázisindexek meccsről meccsre?", pad=12)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_phase_analysis(
    processed_dir: Path = FULL_PROCESSED_DIR,
    output_dir: Path = PROCESSED_DATA_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Execute full 4-phase turn classification, clustering, benchmarking, and figure generation."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    matches_df = pd.read_parquet(processed_dir / "matches.parquet")
    legs_df = pd.read_parquet(processed_dir / "legs.parquet")
    turns_df = pd.read_parquet(processed_dir / "turns.parquet")

    played_turns = prepare_played_turns(turns_df)
    phase_counts = {
        ph: int((played_turns["phase"] == ph).sum()) for ph in PHASE_ORDER
    }

    pm_df = build_player_match_indices(played_turns, matches_df)
    pm_df, composite_weights = add_outcome_weighted_composite(pm_df, matches_df)

    pl_df = build_player_leg_indices(played_turns, legs_df)

    matches_wide = _pivot_match_sides(pm_df, matches_df)
    legs_wide = _pivot_leg_sides(pl_df, legs_df, composite_weights)

    clusters_df, cluster_info = cluster_players(pm_df, matches_df, min_matches=5, k_candidates=(4, 5))
    clusters_path = output_dir / "player_phase_clusters.parquet"
    clusters_df.to_parquet(clusters_path, index=False)

    benchmarks = evaluate_outcome_benchmarks(legs_wide, matches_wide)
    stability = compute_temporal_stability(pm_df, matches_df)

    # Generate 4 figures
    plot_clusters_heatmap(cluster_info, figures_dir / "phase_clusters_radar_or_heatmap.png")
    plot_outcome_benchmarks(benchmarks, figures_dir / "phase_outcome_benchmarks.png")
    plot_importance_betas(benchmarks, figures_dir / "phase_importance_betas.png")
    plot_stability_lag1(stability, figures_dir / "phase_stability_lag1.png")

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "dataset": {
            "matches": int(len(matches_df)),
            "legs": int(len(legs_df)),
            "turns_total": int(len(turns_df)),
            "turns_played": int(len(played_turns)),
            "phase_turn_counts": phase_counts,
        },
        "composite_outcome_weights": composite_weights,
        "clustering": cluster_info,
        "benchmarks": benchmarks,
        "temporal_stability_lag1": stability,
        "runtime_seconds": elapsed,
    }

    summary_path = output_dir / "phase_analysis_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


if __name__ == "__main__":
    result = run_phase_analysis()
    print(f"Phase analysis complete in {result['runtime_seconds']}s")
    print("Composite weights:", result["composite_outcome_weights"])
    print("Clustering:", json.dumps(result["clustering"], indent=2, ensure_ascii=False))
    print("Match benchmarks:", json.dumps(result["benchmarks"]["match_level"], indent=2, ensure_ascii=False))
    print("Leg benchmarks:", json.dumps(result["benchmarks"]["leg_level"], indent=2, ensure_ascii=False))
    print("Temporal stability:", json.dumps(result["temporal_stability_lag1"], indent=2, ensure_ascii=False))
