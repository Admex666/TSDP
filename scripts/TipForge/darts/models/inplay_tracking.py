"""Within-Match (In-Play) Leg and Match Probability Tracking & Comeback Detector.

Evaluates strictly zero-leakage in-play win probability tracking at two horizons
using ``data/processed/full/*.parquet`` and ``Széles kiszálló`` phase boundaries
(``>240 | 131-240 | 41-130 | <=40``):

1. Leg-level turn-by-turn tracking (``turn_number = 1..5``) on active legs where
   neither player has checked out yet.
2. Match-level leg-by-leg tracking (``leg_num = 1..8``) on undecided matches
   (``n_legs >= k + 1``).
3. "Balszerencsés tömegelő" / Comeback Detector analysis at ``k = 3..6`` legs
   when a player trails by 1 or 2 legs.

Zero future leakage:
- Pre-match EMA priors come strictly from ``build_prematch_phase_timeline()``
  prior to the target match date.
- Live PPR and live 4-phase indices use Bayesian shrinkage combining pre-match
  EMA priors with only the turns/legs observed up to the evaluation point.
- All cross-validation uses 5-fold ``GroupKFold(groups=mi)`` so no match is
  split across training and validation folds.
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from features.eda_full import classify_tournament_stage
from features.phase_boundary_analysis import PDC_STAGES, classify_turn_phase_custom
from features.phase_clustering import (
    FULL_PROCESSED_DIR,
    PHASE_ORDER,
    _PALETTE,
    _setup_plot_style,
    prepare_played_turns,
)
from features.player_profiles import _parse_match_datetime, canonical_player_key
from models.phase_feature_models import (
    NEUTRAL_PHASE_INDEX,
    PhaseTimeline,
    SZELES_KISZALLO_MIN,
    SZELES_SETUP_MIN,
    SZELES_TOMEGELES_MIN,
    build_prematch_phase_timeline,
)

FIGURES_DIR: Path = PROJECT_ROOT / "reports" / "figures"
SUMMARY_PATH: Path = config.PROCESSED_DATA_DIR / "inplay_tracking_summary.json"

LEG_TURNS: tuple[int, ...] = (1, 2, 3, 4, 5)
MATCH_LEGS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)
COMEBACK_LEGS: tuple[int, ...] = (3, 4, 5, 6)

# Phase-appropriate Bayesian pseudo-count weights (in observed turns):
# Tömegelés & Setup stabilize quickly; Befejezés is noisy binary checkout data.
PHASE_PRIOR_WEIGHTS: dict[str, float] = {
    "tomegeles": 12.0,
    "setup": 10.0,
    "kiszallo": 15.0,
    "befejezes": 25.0,
}
PPR_PRIOR_VISITS: float = 15.0

LEG_MODEL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "state_only",
        "label": "Csak az állás",
        "features": ["rem_home", "rem_away", "rem_diff", "starting_advantage"],
    },
    {
        "key": "state_ppr",
        "label": "Állás + Élő PPR",
        "features": [
            "rem_home",
            "rem_away",
            "rem_diff",
            "starting_advantage",
            "live_leg_ppr_diff",
            "live_match_ppr_diff",
        ],
    },
    {
        "key": "state_phase",
        "label": "Állás + Élő Fázis-indexek",
        "features": [
            "rem_home",
            "rem_away",
            "rem_diff",
            "starting_advantage",
            "live_tomegeles_diff",
            "live_setup_diff",
            "live_kiszallo_diff",
            "live_befejezes_diff",
        ],
    },
    {
        "key": "state_phase_ppr",
        "label": "Állás + Élő Fázis-indexek + PPR",
        "features": [
            "rem_home",
            "rem_away",
            "rem_diff",
            "starting_advantage",
            "live_leg_ppr_diff",
            "live_match_ppr_diff",
            "live_tomegeles_diff",
            "live_setup_diff",
            "live_kiszallo_diff",
            "live_befejezes_diff",
        ],
    },
)

MATCH_MODEL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "state_only",
        "label": "Csak az állás",
        "features": ["leg_diff", "abs_leg_diff", "legs_played"],
    },
    {
        "key": "state_ppr",
        "label": "Állás + Élő PPR",
        "features": ["leg_diff", "abs_leg_diff", "legs_played", "live_match_ppr_diff"],
    },
    {
        "key": "state_phase",
        "label": "Állás + Élő Fázis-indexek",
        "features": [
            "leg_diff",
            "abs_leg_diff",
            "legs_played",
            "live_tomegeles_diff",
            "live_setup_diff",
            "live_kiszallo_diff",
            "live_befejezes_diff",
        ],
    },
    {
        "key": "state_phase_ppr",
        "label": "Állás + Élő Fázis-indexek + PPR",
        "features": [
            "leg_diff",
            "abs_leg_diff",
            "legs_played",
            "live_match_ppr_diff",
            "live_tomegeles_diff",
            "live_setup_diff",
            "live_kiszallo_diff",
            "live_befejezes_diff",
        ],
    },
)

COMEBACK_MODEL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "deficit_only",
        "label": "Csak a hátrány",
        "features": ["deficit", "legs_played"],
    },
    {
        "key": "deficit_ppr",
        "label": "Hátrány + Élő PPR",
        "features": ["deficit", "legs_played", "trailing_ppr_diff"],
    },
    {
        "key": "deficit_phase",
        "label": "Hátrány + Élő Fázis-indexek",
        "features": [
            "deficit",
            "legs_played",
            "trailing_tomegeles_diff",
            "trailing_setup_diff",
            "trailing_kiszallo_diff",
            "trailing_befejezes_diff",
        ],
    },
)


def _fit_mean_std(series: pd.Series) -> tuple[float, float]:
    """Compute (mean, std) ignoring NaNs, with safe fallback for constant series."""
    valid = series.dropna()
    if len(valid) < 2:
        return 0.0, 1.0
    mu = float(valid.mean())
    sd = float(valid.std(ddof=0))
    return (mu, sd if sd > 1e-12 else 1.0)


def _apply_zscore(series: pd.Series, mean_std: tuple[float, float]) -> pd.Series:
    """Standardize a Series using pre-computed (mean, std)."""
    mu, sd = mean_std
    return (series - mu) / sd


def extract_prematch_priors(
    matches_df: pd.DataFrame,
    timeline: PhaseTimeline,
    db_path: Path | str | None = config.FULL_DB_PATH,
) -> pd.DataFrame:
    """Extract strictly pre-match EMA priors for every match in ``matches_df``."""
    raw_info_by_mi: dict[str, tuple[str | None, str | None]] = {}
    if db_path is not None and Path(db_path).exists():
        with sqlite3.connect(Path(db_path)) as conn:
            rows = conn.execute(
                "SELECT mi, match_start_date, raw_match_info_json FROM matches"
            ).fetchall()
        raw_info_by_mi = {str(r[0]): (r[1], r[2]) for r in rows}

    records: list[dict[str, Any]] = []
    for row in matches_df.itertuples(index=False):
        mi = str(row.mi)
        if mi in raw_info_by_mi:
            start_d, raw_json = raw_info_by_mi[mi]
        else:
            start_d = getattr(row, "match_start_date", None)
            raw_json = None
        _, date_str = _parse_match_datetime(mi, start_d, raw_json)

        stage = classify_tournament_stage(getattr(row, "tournament_id", None))
        tier = "pdc" if stage in PDC_STAGES else "wdf"

        home_key = canonical_player_key(getattr(row, "home_name", "") or "")
        away_key = canonical_player_key(getattr(row, "away_name", "") or "")
        h_feat = timeline.get_features_before(home_key, date_str, tier=tier)
        a_feat = timeline.get_features_before(away_key, date_str, tier=tier)

        records.append(
            {
                "mi": mi,
                "is_pdc": tier == "pdc",
                "home_ema_ppr": float(h_feat["ema_ppr"]),
                "away_ema_ppr": float(a_feat["ema_ppr"]),
                "home_ema_tomegeles": float(h_feat["ema_tomegeles"]),
                "away_ema_tomegeles": float(a_feat["ema_tomegeles"]),
                "home_ema_setup": float(h_feat["ema_setup"]),
                "away_ema_setup": float(a_feat["ema_setup"]),
                "home_ema_kiszallo": float(h_feat["ema_kiszallo"]),
                "away_ema_kiszallo": float(a_feat["ema_kiszallo"]),
                "home_ema_befejezes": float(h_feat["ema_befejezes"]),
                "away_ema_befejezes": float(a_feat["ema_befejezes"]),
            }
        )
    return pd.DataFrame(records)


def score_turns_szeles(
    turns_df: pd.DataFrame,
    ref_stats: dict[str, tuple[float, float]] | None = None,
) -> tuple[pd.DataFrame, dict[str, tuple[float, float]]]:
    """Classify turns into ``Széles kiszálló`` phases and assign per-turn 0-100 scores.

    Each turn's score depends strictly on its own turn metrics and ``ref_stats``,
    ensuring zero leakage from future turns or future legs.
    """
    played = prepare_played_turns(turns_df)
    played["phase"] = classify_turn_phase_custom(
        played["prev_score"],
        tomegeles_min=SZELES_TOMEGELES_MIN,
        setup_min=SZELES_SETUP_MIN,
        kiszallo_min=SZELES_KISZALLO_MIN,
    )
    played["darts_in_turn"] = np.where(
        played["current_score"] == 0,
        played["notable"].map({"DO (1)": 1.0, "DO (2)": 2.0, "DO (3)": 3.0}).fillna(3.0),
        3.0,
    ).astype(np.float64)

    stats: dict[str, tuple[float, float]] = dict(ref_stats) if ref_stats is not None else {}

    def _stat(key: str, mask: pd.Series, col: str) -> pd.Series:
        if key not in stats:
            stats[key] = _fit_mean_std(played.loc[mask, col])
        return _apply_zscore(played.loc[mask, col], stats[key])

    turn_score = pd.Series(NEUTRAL_PHASE_INDEX, index=played.index, dtype=np.float64)

    # 1. Tömegelés (>240)
    m_tom = played["phase"] == "tomegeles"
    if m_tom.any():
        raw_tom = (
            0.50 * _stat("tom_eff", m_tom, "effective_score")
            + 0.25 * _stat("tom_100", m_tom, "is_100plus")
            + 0.15 * _stat("tom_140", m_tom, "is_140plus")
            + 0.10 * _stat("tom_180", m_tom, "is_180")
            - 0.15 * _stat("tom_low", m_tom, "is_bust_low")
        )
        if "tom_raw" not in stats:
            stats["tom_raw"] = _fit_mean_std(raw_tom)
        z_tom = _apply_zscore(raw_tom, stats["tom_raw"]).fillna(0.0)
        turn_score.loc[m_tom] = np.clip(50.0 + 15.0 * z_tom, 0.0, 100.0)

    # 2. Setup (131-240)
    m_set = played["phase"] == "setup"
    if m_set.any():
        raw_set = (
            0.40 * _stat("set_eff", m_set, "effective_score")
            + 0.40 * _stat("set_reach", m_set, "is_reach_le100")
            + 0.20 * _stat("set_bogey", m_set, "is_avoid_bogey")
        )
        if "set_raw" not in stats:
            stats["set_raw"] = _fit_mean_std(raw_set)
        z_set = _apply_zscore(raw_set, stats["set_raw"]).fillna(0.0)
        turn_score.loc[m_set] = np.clip(50.0 + 15.0 * z_set, 0.0, 100.0)

    # 3. Kiszálló (41-130)
    m_kis = played["phase"] == "kiszallo"
    if m_kis.any():
        z_leave = _stat("kis_leave", m_kis, "is_leave_le40_miss").fillna(0.0)
        raw_kis = 0.65 * _stat("kis_co", m_kis, "is_checkout") + 0.35 * z_leave
        if "kis_raw" not in stats:
            stats["kis_raw"] = _fit_mean_std(raw_kis)
        z_kis = _apply_zscore(raw_kis, stats["kis_raw"]).fillna(0.0)
        turn_score.loc[m_kis] = np.clip(50.0 + 15.0 * z_kis, 0.0, 100.0)

    # 4. Befejezés (<=40)
    m_bef = played["phase"] == "befejezes"
    if m_bef.any():
        z_speed = _stat("bef_speed", m_bef, "do_speed").fillna(0.0)
        raw_bef = 0.75 * _stat("bef_co", m_bef, "is_checkout") + 0.25 * z_speed
        if "bef_raw" not in stats:
            stats["bef_raw"] = _fit_mean_std(raw_bef)
        z_bef = _apply_zscore(raw_bef, stats["bef_raw"]).fillna(0.0)
        turn_score.loc[m_bef] = np.clip(50.0 + 15.0 * z_bef, 0.0, 100.0)

    played["turn_phase_score"] = turn_score
    for ph in PHASE_ORDER:
        is_ph = (played["phase"] == ph).astype(np.float64)
        played[f"n_{ph}"] = is_ph
        played[f"sum_{ph}"] = is_ph * played["turn_phase_score"]

    return played, stats


def _compute_bayesian_live_diffs(
    df: pd.DataFrame,
    phase_weights: dict[str, float],
    ppr_prior_visits: float,
) -> pd.DataFrame:
    """Compute Bayesian-updated live PPR and 4-phase diffs (home - away)."""
    out = df.copy()
    for side in ("home", "away"):
        cum_visits = out[f"{side}_cum_visits"]
        cum_darts = out[f"{side}_cum_darts"].clip(lower=1.0)
        obs_match_ppr = 3.0 * out[f"{side}_cum_pts"] / cum_darts
        out[f"{side}_live_match_ppr"] = (
            ppr_prior_visits * out[f"{side}_ema_ppr"] + cum_visits * obs_match_ppr
        ) / (ppr_prior_visits + cum_visits)

        for ph in PHASE_ORDER:
            w = phase_weights[ph]
            n_ph = out[f"{side}_cum_n_{ph}"]
            s_ph = out[f"{side}_cum_sum_{ph}"]
            out[f"{side}_live_{ph}"] = (w * out[f"{side}_ema_{ph}"] + s_ph) / (w + n_ph)

    out["live_match_ppr_diff"] = out["home_live_match_ppr"] - out["away_live_match_ppr"]
    for ph in PHASE_ORDER:
        out[f"live_{ph}_diff"] = out[f"home_live_{ph}"] - out[f"away_live_{ph}"]
    return out


def build_leg_turn_snapshots(
    played_turns: pd.DataFrame,
    legs_df: pd.DataFrame,
    prematch_df: pd.DataFrame,
    turns_range: tuple[int, ...] = LEG_TURNS,
    phase_weights: dict[str, float] = PHASE_PRIOR_WEIGHTS,
    ppr_prior_visits: float = PPR_PRIOR_VISITS,
) -> dict[int, pd.DataFrame]:
    """Build active leg snapshots at each completed turn ``t`` in ``turns_range``."""
    leg_meta = legs_df[["id", "mi", "leg_index", "winner_index", "starting_opponent_index"]].rename(
        columns={"id": "leg_id"}
    )
    df = played_turns.merge(leg_meta, on=["leg_id", "mi"], how="inner")
    df = df.sort_values(["mi", "side", "leg_index", "turn_number"]).reset_index(drop=True)

    # Cumulative match stats strictly up to (leg_index, turn_number)
    g_match = df.groupby(["mi", "side"], sort=False)
    df["cum_pts"] = g_match["effective_score"].cumsum()
    df["cum_darts"] = g_match["darts_in_turn"].cumsum()
    df["cum_visits"] = g_match.cumcount() + 1.0
    for ph in PHASE_ORDER:
        df[f"cum_n_{ph}"] = g_match[f"n_{ph}"].cumsum()
        df[f"cum_sum_{ph}"] = g_match[f"sum_{ph}"].cumsum()

    # Cumulative leg stats strictly up to turn_number
    g_leg = df.groupby(["leg_id", "side"], sort=False)
    df["leg_cum_pts"] = g_leg["effective_score"].cumsum()
    df["leg_cum_darts"] = g_leg["darts_in_turn"].cumsum()
    df["live_leg_ppr"] = 3.0 * df["leg_cum_pts"] / df["leg_cum_darts"].clip(lower=1.0)

    # Keep only turns needed for snapshots
    max_t = max(turns_range)
    sub = df[df["turn_number"].isin(turns_range) & (df["turn_number"] <= max_t)].copy()

    keep_cols = [
        "leg_id",
        "mi",
        "turn_number",
        "current_score",
        "live_leg_ppr",
        "cum_pts",
        "cum_darts",
        "cum_visits",
    ] + [f"cum_n_{ph}" for ph in PHASE_ORDER] + [f"cum_sum_{ph}" for ph in PHASE_ORDER]

    home_sub = sub[sub["side"] == "home"][keep_cols].rename(
        columns={c: f"home_{c}" for c in keep_cols if c not in ("leg_id", "mi", "turn_number")}
    )
    away_sub = sub[sub["side"] == "away"][keep_cols].rename(
        columns={c: f"away_{c}" for c in keep_cols if c not in ("leg_id", "mi", "turn_number")}
    )

    merged = home_sub.merge(away_sub, on=["leg_id", "mi", "turn_number"], how="inner")
    # Active legs only: neither player has checked out at or before turn t
    merged = merged[
        (merged["home_current_score"] > 0) & (merged["away_current_score"] > 0)
    ].copy()

    merged = merged.merge(
        leg_meta[["leg_id", "winner_index", "starting_opponent_index"]],
        on="leg_id",
        how="inner",
    )
    merged = merged.merge(prematch_df, on="mi", how="inner")

    merged["rem_home"] = merged["home_current_score"].astype(np.float64)
    merged["rem_away"] = merged["away_current_score"].astype(np.float64)
    merged["rem_diff"] = merged["rem_away"] - merged["rem_home"]
    merged["starting_advantage"] = np.where(
        merged["starting_opponent_index"] == 0, 1.0, -1.0
    )
    merged["live_leg_ppr_diff"] = merged["home_live_leg_ppr"] - merged["away_live_leg_ppr"]
    merged["leg_winner"] = (merged["winner_index"] == 0).astype(int)

    merged = _compute_bayesian_live_diffs(merged, phase_weights, ppr_prior_visits)

    snapshots: dict[int, pd.DataFrame] = {}
    for t in turns_range:
        snapshots[t] = merged[merged["turn_number"] == t].reset_index(drop=True)
    return snapshots


def build_match_leg_snapshots(
    played_turns: pd.DataFrame,
    legs_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    prematch_df: pd.DataFrame,
    legs_range: tuple[int, ...] = MATCH_LEGS,
    phase_weights: dict[str, float] = PHASE_PRIOR_WEIGHTS,
    ppr_prior_visits: float = PPR_PRIOR_VISITS,
) -> dict[int, pd.DataFrame]:
    """Build undecided match snapshots after ``k`` completed legs for ``k`` in ``legs_range``."""
    valid_matches = matches_df[matches_df["match_winner"].isin([0.0, 1.0])][
        ["mi", "match_winner"]
    ].copy()
    valid_matches["home_win"] = (valid_matches["match_winner"] == 0.0).astype(int)

    leg_counts = legs_df.groupby("mi")["id"].count().rename("n_legs").reset_index()
    valid_matches = valid_matches.merge(leg_counts, on="mi", how="inner")

    df = played_turns.merge(
        legs_df[["id", "mi", "leg_index"]].rename(columns={"id": "leg_id"}),
        on=["leg_id", "mi"],
        how="inner",
    )

    agg_dict: dict[str, tuple[str, str]] = {
        "pts": ("effective_score", "sum"),
        "darts": ("darts_in_turn", "sum"),
        "visits": ("effective_score", "count"),
    }
    for ph in PHASE_ORDER:
        agg_dict[f"n_{ph}"] = (f"n_{ph}", "sum")
        agg_dict[f"sum_{ph}"] = (f"sum_{ph}", "sum")

    per_leg = (
        df.groupby(["mi", "side", "leg_index"], as_index=False)
        .agg(**agg_dict)
        .sort_values(["mi", "side", "leg_index"])
        .reset_index(drop=True)
    )

    # Ensure every leg in legs_df is represented for both home and away (even if 0 turns)
    all_leg_sides = pd.concat(
        [
            legs_df[["mi", "leg_index"]].assign(side="home"),
            legs_df[["mi", "leg_index"]].assign(side="away"),
        ],
        ignore_index=True,
    )
    per_leg = all_leg_sides.merge(per_leg, on=["mi", "side", "leg_index"], how="left")
    fill_cols = ["pts", "darts", "visits"] + [f"n_{ph}" for ph in PHASE_ORDER] + [f"sum_{ph}" for ph in PHASE_ORDER]
    per_leg[fill_cols] = per_leg[fill_cols].fillna(0.0)
    per_leg = per_leg.sort_values(["mi", "side", "leg_index"]).reset_index(drop=True)

    g = per_leg.groupby(["mi", "side"], sort=False)
    per_leg["cum_pts"] = g["pts"].cumsum()
    per_leg["cum_darts"] = g["darts"].cumsum()
    per_leg["cum_visits"] = g["visits"].cumsum()
    for ph in PHASE_ORDER:
        per_leg[f"cum_n_{ph}"] = g[f"n_{ph}"].cumsum()
        per_leg[f"cum_sum_{ph}"] = g[f"sum_{ph}"].cumsum()
    per_leg["legs_played"] = per_leg["leg_index"] + 1

    # Cumulative legs won
    leg_wins = legs_df[["mi", "leg_index", "winner_index"]].sort_values(["mi", "leg_index"]).copy()
    leg_wins["home_leg_win"] = (leg_wins["winner_index"] == 0).astype(int)
    leg_wins["away_leg_win"] = (leg_wins["winner_index"] == 1).astype(int)
    leg_wins["home_legs_won"] = leg_wins.groupby("mi", sort=False)["home_leg_win"].cumsum()
    leg_wins["away_legs_won"] = leg_wins.groupby("mi", sort=False)["away_leg_win"].cumsum()
    leg_wins["legs_played"] = leg_wins["leg_index"] + 1

    sub = per_leg[per_leg["legs_played"].isin(legs_range)].copy()
    cum_cols = ["cum_pts", "cum_darts", "cum_visits"] + [f"cum_n_{ph}" for ph in PHASE_ORDER] + [f"cum_sum_{ph}" for ph in PHASE_ORDER]
    home_sub = sub[sub["side"] == "home"][["mi", "legs_played"] + cum_cols].rename(
        columns={c: f"home_{c}" for c in cum_cols}
    )
    away_sub = sub[sub["side"] == "away"][["mi", "legs_played"] + cum_cols].rename(
        columns={c: f"away_{c}" for c in cum_cols}
    )

    merged = home_sub.merge(away_sub, on=["mi", "legs_played"], how="inner")
    merged = merged.merge(
        leg_wins[["mi", "legs_played", "home_legs_won", "away_legs_won"]],
        on=["mi", "legs_played"],
        how="inner",
    )
    merged = merged.merge(valid_matches[["mi", "home_win", "n_legs"]], on="mi", how="inner")
    # Undecided matches only: match lasted at least k + 1 legs
    merged = merged[merged["n_legs"] >= merged["legs_played"] + 1].copy()
    merged = merged.merge(prematch_df, on="mi", how="inner")

    merged["leg_diff"] = (merged["home_legs_won"] - merged["away_legs_won"]).astype(np.float64)
    merged["abs_leg_diff"] = merged["leg_diff"].abs()
    merged["legs_played"] = merged["legs_played"].astype(np.float64)
    merged = _compute_bayesian_live_diffs(merged, phase_weights, ppr_prior_visits)

    snapshots: dict[int, pd.DataFrame] = {}
    for k in legs_range:
        snapshots[k] = merged[merged["legs_played"] == float(k)].reset_index(drop=True)
    return snapshots


def evaluate_group_cv_models(
    df: pd.DataFrame,
    model_specs: tuple[dict[str, Any], ...],
    target_col: str,
    group_col: str = "mi",
    n_splits: int = 5,
) -> dict[str, dict[str, Any]]:
    """Evaluate LogisticRegression models using 5-fold GroupKFold(groups=mi)."""
    all_req = sorted({c for spec in model_specs for c in spec["features"]})
    valid = df.dropna(subset=[target_col, group_col] + all_req).reset_index(drop=True)
    n_groups = int(valid[group_col].nunique())
    y = valid[target_col].to_numpy(dtype=int)

    results: dict[str, dict[str, Any]] = {}
    if len(valid) < 25 or n_groups < 2 or len(np.unique(y)) < 2:
        for spec in model_specs:
            results[spec["key"]] = {
                "label": spec["label"],
                "n_samples": int(len(valid)),
                "n_matches": n_groups,
                "roc_auc": None,
                "log_loss": None,
            }
        return results

    splits = min(n_splits, n_groups)
    gkf = GroupKFold(n_splits=splits)
    groups = valid[group_col].to_numpy()

    for spec in model_specs:
        X = valid[spec["features"]].to_numpy(dtype=np.float64)
        oof_probs = np.zeros(len(valid), dtype=np.float64)
        for tr_idx, va_idx in gkf.split(X, y, groups=groups):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[tr_idx])
            X_va = scaler.transform(X[va_idx])
            clf = LogisticRegression(max_iter=1000, random_state=42)
            clf.fit(X_tr, y[tr_idx])
            oof_probs[va_idx] = clf.predict_proba(X_va)[:, 1]

        results[spec["key"]] = {
            "label": spec["label"],
            "n_samples": int(len(valid)),
            "n_matches": n_groups,
            "roc_auc": round(float(roc_auc_score(y, oof_probs)), 4),
            "log_loss": round(float(log_loss(y, oof_probs)), 4),
        }
    return results


def run_leg_tracking_eval(leg_snapshots: dict[int, pd.DataFrame]) -> dict[str, Any]:
    """Evaluate leg-win models across turns 1..5 for Overall and PDC subsets."""
    out: dict[str, dict[str, Any]] = {"overall": {}, "pdc": {}}
    for t, df_t in leg_snapshots.items():
        out["overall"][str(t)] = evaluate_group_cv_models(
            df_t, LEG_MODEL_SPECS, target_col="leg_winner"
        )
        pdc_df = df_t[df_t["is_pdc"]].reset_index(drop=True)
        out["pdc"][str(t)] = evaluate_group_cv_models(
            pdc_df, LEG_MODEL_SPECS, target_col="leg_winner"
        )
    return out


def run_match_tracking_eval(match_snapshots: dict[int, pd.DataFrame]) -> dict[str, Any]:
    """Evaluate match-win models across completed legs 1..8 for Overall and PDC subsets."""
    out: dict[str, dict[str, Any]] = {"overall": {}, "pdc": {}}
    for k, df_k in match_snapshots.items():
        out["overall"][str(k)] = evaluate_group_cv_models(
            df_k, MATCH_MODEL_SPECS, target_col="home_win"
        )
        pdc_df = df_k[df_k["is_pdc"]].reset_index(drop=True)
        out["pdc"][str(k)] = evaluate_group_cv_models(
            pdc_df, MATCH_MODEL_SPECS, target_col="home_win"
        )
    return out


def run_comeback_detector(
    match_snapshots: dict[int, pd.DataFrame],
    legs_range: tuple[int, ...] = COMEBACK_LEGS,
) -> dict[str, Any]:
    """Analyze 'Balszerencsés tömegelő' comebacks at k = 3..6 when trailing by 1-2 legs."""
    frames = [match_snapshots[k] for k in legs_range if k in match_snapshots]
    if not frames:
        return {"error": "No snapshots available for comeback analysis."}
    snap = pd.concat(frames, ignore_index=True)
    trailing = snap[snap["leg_diff"].isin([-2.0, -1.0, 1.0, 2.0])].copy()

    # Flip perspective to the trailing player
    home_trailing = trailing["leg_diff"] < 0
    sign = np.where(home_trailing, 1.0, -1.0)

    trailing["deficit"] = trailing["leg_diff"].abs()
    trailing["trailing_won"] = np.where(
        home_trailing, trailing["home_win"], 1 - trailing["home_win"]
    ).astype(int)
    trailing["trailing_ppr_diff"] = sign * trailing["live_match_ppr_diff"]
    for ph in PHASE_ORDER:
        trailing[f"trailing_{ph}_diff"] = sign * trailing[f"live_{ph}_diff"]

    trailing["trailing_tom_setup_adv"] = 0.5 * (
        trailing["trailing_tomegeles_diff"] + trailing["trailing_setup_diff"]
    )
    trailing["is_unlucky_scorer"] = trailing["trailing_tom_setup_adv"] > 0.0

    def _rate_block(sub: pd.DataFrame) -> dict[str, Any]:
        pos = sub[sub["is_unlucky_scorer"]]
        neg = sub[~sub["is_unlucky_scorer"]]
        pos_rate = float(pos["trailing_won"].mean()) if len(pos) > 0 else None
        neg_rate = float(neg["trailing_won"].mean()) if len(neg) > 0 else None
        lift_pp = (
            round((pos_rate - neg_rate) * 100.0, 2)
            if pos_rate is not None and neg_rate is not None
            else None
        )
        return {
            "n_total": int(len(sub)),
            "unlucky_scorer_n": int(len(pos)),
            "unlucky_scorer_win_rate": round(pos_rate, 4) if pos_rate is not None else None,
            "weaker_play_n": int(len(neg)),
            "weaker_play_win_rate": round(neg_rate, 4) if neg_rate is not None else None,
            "lift_percentage_points": lift_pp,
        }

    overall_rates = _rate_block(trailing)
    by_deficit = {
        "1": _rate_block(trailing[trailing["deficit"] == 1.0]),
        "2": _rate_block(trailing[trailing["deficit"] == 2.0]),
    }
    pdc_rates = _rate_block(trailing[trailing["is_pdc"]])

    cv_overall = evaluate_group_cv_models(
        trailing, COMEBACK_MODEL_SPECS, target_col="trailing_won"
    )
    cv_pdc = evaluate_group_cv_models(
        trailing[trailing["is_pdc"]].reset_index(drop=True),
        COMEBACK_MODEL_SPECS,
        target_col="trailing_won",
    )

    return {
        "legs_range": list(legs_range),
        "rates_overall": overall_rates,
        "rates_by_deficit": by_deficit,
        "rates_pdc": pdc_rates,
        "cv_models_overall": cv_overall,
        "cv_models_pdc": cv_pdc,
    }


def _plot_model_curves(
    ax_auc: plt.Axes,
    ax_ll: plt.Axes,
    results_by_step: dict[str, Any],
    steps: tuple[int, ...],
    model_specs: tuple[dict[str, Any], ...],
    title_prefix: str,
    xlabel: str,
) -> None:
    """Helper to plot ROC-AUC and LogLoss curves for the 4 model families."""
    colors = {
        "state_only": _PALETTE["slate"],
        "state_ppr": _PALETTE["amber"],
        "state_phase": _PALETTE["teal"],
        "state_phase_ppr": _PALETTE["navy"],
    }
    markers = {
        "state_only": "o",
        "state_ppr": "s",
        "state_phase": "^",
        "state_phase_ppr": "D",
    }
    x = list(steps)
    for spec in model_specs:
        key = spec["key"]
        aucs = [results_by_step[str(s)][key]["roc_auc"] for s in steps]
        lls = [results_by_step[str(s)][key]["log_loss"] for s in steps]
        lw = 2.4 if key == "state_phase_ppr" else 1.8
        ls = "--" if key == "state_only" else "-"
        ax_auc.plot(
            x,
            aucs,
            label=spec["label"],
            color=colors[key],
            marker=markers[key],
            linewidth=lw,
            linestyle=ls,
            markersize=5.5,
        )
        ax_ll.plot(
            x,
            lls,
            label=spec["label"],
            color=colors[key],
            marker=markers[key],
            linewidth=lw,
            linestyle=ls,
            markersize=5.5,
        )

    ax_auc.set_title(f"{title_prefix} — Pontosság (ROC-AUC)", fontsize=11)
    ax_auc.set_xlabel(xlabel)
    ax_auc.set_ylabel("ROC-AUC (magasabb a jobb)")
    ax_auc.set_xticks(x)

    ax_ll.set_title(f"{title_prefix} — Valószínűségi hiba (LogLoss)", fontsize=11)
    ax_ll.set_xlabel(xlabel)
    ax_ll.set_ylabel("LogLoss (alacsonyabb a jobb)")
    ax_ll.set_xticks(x)


def plot_leg_turn_curve(leg_results: dict[str, Any], out_path: Path) -> None:
    """Generate 180-dpi leg-win ROC-AUC & LogLoss curve across turns 1..5."""
    _setup_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), dpi=180)
    _plot_model_curves(
        axes[0, 0],
        axes[0, 1],
        leg_results["overall"],
        LEG_TURNS,
        LEG_MODEL_SPECS,
        "Teljes mezőny",
        "Befejezett körök száma a legben",
    )
    _plot_model_curves(
        axes[1, 0],
        axes[1, 1],
        leg_results["pdc"],
        LEG_TURNS,
        LEG_MODEL_SPECS,
        "PDC Profi",
        "Befejezett körök száma a legben",
    )
    fig.suptitle(
        "Élő leg-győzelmi előrejelzés pontossága az első 5 körben",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        fontsize=9.5,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_match_leg_curve(match_results: dict[str, Any], out_path: Path) -> None:
    """Generate 180-dpi match-win ROC-AUC & LogLoss curve across completed legs 1..8."""
    _setup_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), dpi=180)
    _plot_model_curves(
        axes[0, 0],
        axes[0, 1],
        match_results["overall"],
        MATCH_LEGS,
        MATCH_MODEL_SPECS,
        "Teljes mezőny",
        "Lejátszott legek száma",
    )
    _plot_model_curves(
        axes[1, 0],
        axes[1, 1],
        match_results["pdc"],
        MATCH_LEGS,
        MATCH_MODEL_SPECS,
        "PDC Profi",
        "Lejátszott legek száma",
    )
    fig.suptitle(
        "Élő mérkőzés-győzelmi előrejelzés alakulása 1–8 leg után",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        fontsize=9.5,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_comeback_detector(comeback_results: dict[str, Any], out_path: Path) -> None:
    """Generate 180-dpi 'Balszerencsés tömegelő' comeback rate & ROC-AUC figure."""
    _setup_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=180)

    # Panel 1: Comeback win rates by deficit & overall
    groups = [
        ("Összes (1–2 leg hátrány)", comeback_results["rates_overall"]),
        ("1 leg hátrány", comeback_results["rates_by_deficit"]["1"]),
        ("2 leg hátrány", comeback_results["rates_by_deficit"]["2"]),
    ]
    x = np.arange(len(groups))
    width = 0.34
    pos_rates = [(g[1]["unlucky_scorer_win_rate"] or 0.0) * 100.0 for g in groups]
    neg_rates = [(g[1]["weaker_play_win_rate"] or 0.0) * 100.0 for g in groups]

    bars1 = ax1.bar(
        x - width / 2,
        pos_rates,
        width,
        label="Balszerencsés tömegelő (Tömegelés+Setup előny > 0)",
        color=_PALETTE["teal"],
    )
    bars2 = ax1.bar(
        x + width / 2,
        neg_rates,
        width,
        label="Gyengébb játék (Tömegelés+Setup előny ≤ 0)",
        color=_PALETTE["slate"],
    )
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.8,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups])
    ax1.set_ylabel("Fordítási esély (%)")
    ax1.set_ylim(0, max(pos_rates + neg_rates) * 1.22 + 2)
    ax1.set_title("Fordítási arány 3–6. leg utáni hátrányból")
    ax1.legend(loc="upper right", fontsize=8)

    # Panel 2: Comeback ROC-AUC comparison
    cv_all = comeback_results["cv_models_overall"]
    cv_pdc = comeback_results["cv_models_pdc"]
    keys = [s["key"] for s in COMEBACK_MODEL_SPECS]
    labels = [s["label"] for s in COMEBACK_MODEL_SPECS]
    x2 = np.arange(len(keys))
    aucs_all = [cv_all[k]["roc_auc"] or 0.0 for k in keys]
    aucs_pdc = [cv_pdc[k]["roc_auc"] or 0.0 for k in keys]

    b1 = ax2.bar(x2 - width / 2, aucs_all, width, label="Teljes mezőny", color=_PALETTE["navy"])
    b2 = ax2.bar(x2 + width / 2, aucs_pdc, width, label="PDC Profi", color=_PALETTE["amber"])
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.004,
            f"{h:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Fordítási ROC-AUC")
    min_auc = min(aucs_all + aucs_pdc)
    max_auc = max(aucs_all + aucs_pdc)
    ax2.set_ylim(max(0.45, min_auc - 0.04), min(1.0, max_auc + 0.04))
    ax2.set_title("Fordítás előrejelzése: Állás vs. Élő PPR vs. Élő Fázis-indexek")
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(
        "„Balszerencsés tömegelő” elemzés: Mikor tud fordítani a hátrányban lévő játékos?",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_inplay_tracking_pipeline(
    processed_dir: Path = FULL_PROCESSED_DIR,
    db_path: Path | str | None = config.FULL_DB_PATH,
    summary_path: Path = SUMMARY_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Run the full within-match in-play tracking analysis, export JSON and 3 charts."""
    t0 = time.perf_counter()
    matches_df = pd.read_parquet(processed_dir / "matches.parquet")
    legs_df = pd.read_parquet(processed_dir / "legs.parquet")
    turns_df = pd.read_parquet(processed_dir / "turns.parquet")

    timeline = build_prematch_phase_timeline(db_path=db_path or config.FULL_DB_PATH, processed_dir=processed_dir)
    prematch_df = extract_prematch_priors(matches_df, timeline, db_path=db_path)
    played_turns, _ = score_turns_szeles(turns_df)

    leg_snapshots = build_leg_turn_snapshots(played_turns, legs_df, prematch_df)
    match_snapshots = build_match_leg_snapshots(played_turns, legs_df, matches_df, prematch_df)

    leg_results = run_leg_tracking_eval(leg_snapshots)
    match_results = run_match_tracking_eval(match_snapshots)
    comeback_results = run_comeback_detector(match_snapshots)

    plot_leg_turn_curve(leg_results, figures_dir / "inplay_leg_turn_curve.png")
    plot_match_leg_curve(match_results, figures_dir / "inplay_match_leg_curve.png")
    plot_comeback_detector(comeback_results, figures_dir / "inplay_comeback_detector.png")

    elapsed = round(time.perf_counter() - t0, 2)
    summary: dict[str, Any] = {
        "metadata": {
            "n_matches_total": int(len(matches_df)),
            "n_legs_total": int(len(legs_df)),
            "n_played_turns": int(len(played_turns)),
            "boundaries": "Széles kiszálló (>240 | 131-240 | 41-130 | <=40)",
            "phase_prior_weights": PHASE_PRIOR_WEIGHTS,
            "ppr_prior_visits": PPR_PRIOR_VISITS,
            "cv_scheme": "5-fold GroupKFold(groups=mi)",
            "runtime_seconds": elapsed,
        },
        "leg_tracking": leg_results,
        "match_tracking": match_results,
        "comeback_detector": comeback_results,
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    """CLI entrypoint for within-match in-play tracking analysis."""
    summary = run_inplay_tracking_pipeline()
    meta = summary["metadata"]
    print(
        f"[inplay_tracking] Done in {meta['runtime_seconds']}s | "
        f"matches={meta['n_matches_total']}, legs={meta['n_legs_total']}, turns={meta['n_played_turns']}"
    )
    print("\n--- Leg-Level Tracking (Overall ROC-AUC) ---")
    for t in LEG_TURNS:
        row = summary["leg_tracking"]["overall"][str(t)]
        print(
            f"  t={t} (n={row['state_only']['n_samples']}): "
            f"state={row['state_only']['roc_auc']} | "
            f"+PPR={row['state_ppr']['roc_auc']} | "
            f"+Phase={row['state_phase']['roc_auc']} | "
            f"+All={row['state_phase_ppr']['roc_auc']}"
        )
    print("\n--- Match-Level Tracking (Overall ROC-AUC) ---")
    for k in MATCH_LEGS:
        row = summary["match_tracking"]["overall"][str(k)]
        print(
            f"  k={k} (n={row['state_only']['n_samples']}): "
            f"state={row['state_only']['roc_auc']} | "
            f"+PPR={row['state_ppr']['roc_auc']} | "
            f"+Phase={row['state_phase']['roc_auc']} | "
            f"+All={row['state_phase_ppr']['roc_auc']}"
        )
    cb = summary["comeback_detector"]
    ro = cb["rates_overall"]
    print(
        f"\n--- Comeback Detector (k=3..6, trailing by 1-2 legs, n={ro['n_total']}) ---\n"
        f"  Balszerencsés tömegelő: {ro['unlucky_scorer_win_rate']} (n={ro['unlucky_scorer_n']}) vs "
        f"Gyengébb játék: {ro['weaker_play_win_rate']} (n={ro['weaker_play_n']}) | "
        f"Lift: {ro['lift_percentage_points']} pp"
    )
    cv = cb["cv_models_overall"]
    print(
        f"  Comeback ROC-AUC: Hátrány={cv['deficit_only']['roc_auc']} | "
        f"+PPR={cv['deficit_ppr']['roc_auc']} | "
        f"+Fázis={cv['deficit_phase']['roc_auc']}"
    )


if __name__ == "__main__":
    main()
