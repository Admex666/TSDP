"""Pre-Match EMA Phase Features, PCA, and 7-Model Walk-Forward Backtest.

Evaluates strictly pre-match EMA 4-phase indices (``Széles kiszálló`` boundaries:
``>240 | 131-240 | 41-130 | <=40``), ``ema_ppr``, PCA compression, and the Monte Carlo
match simulator in a strict chronological expanding-window Walk-Forward backtest on
``data/raw/dartconnect_full.db`` (aligned to the exact OddsPortal matches from
``models.full_backtest``).

Zero future leakage:
1. Per-player EMA phase features and tier-separated field priors (PDC vs. WDF) are
   computed strictly before each DartConnect match (``dc_match_date < odds_match_date``).
2. ``StandardScaler``, ``PCA``, and ``LogisticRegression`` are fit strictly inside each
   Walk-Forward training fold.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
import json
import math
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
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from features.eda_full import classify_tournament_stage
from features.phase_boundary_analysis import (
    PDC_STAGES,
    classify_turn_phase_custom,
)
from features.phase_clustering import (
    FULL_PROCESSED_DIR,
    _PALETTE,
    _setup_plot_style,
    build_player_match_indices,
    prepare_played_turns,
)
from features.player_profiles import _parse_match_datetime, _shrink, canonical_player_key
from models.calibrate_and_bet import evaluate_betting_strategy
from models.full_backtest import build_full_matched_dataset

FIGURES_DIR: Path = PROJECT_ROOT / "reports" / "figures"
SUMMARY_PATH: Path = config.PROCESSED_DATA_DIR / "phase_models_summary.json"

# "Széles kiszálló" boundaries (>240 | 131-240 | 41-130 | <=40)
SZELES_TOMEGELES_MIN: int = 241
SZELES_SETUP_MIN: int = 131
SZELES_KISZALLO_MIN: int = 41

# Phase-specific EMA decay alphas tuned to temporal stability
EMA_ALPHAS: dict[str, float] = {
    "ppr": 0.15,
    "tomegeles": 0.15,
    "setup": 0.15,
    "kiszallo": 0.10,
    "befejezes": 0.06,
    "osszesitett": 0.15,
}
PRIOR_WEIGHT: int = 5
NEUTRAL_PHASE_INDEX: float = 50.0
DEFAULT_TIER_PPR_PRIOR: dict[str, float] = {
    "pdc": 90.0,
    "wdf": 70.0,
}

PHASE_FEATURE_COLS: tuple[str, ...] = (
    "d_ema_ppr",
    "d_ema_tomegeles",
    "d_ema_setup",
    "d_ema_kiszallo",
    "d_ema_befejezes",
)

MODEL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "market",
        "label": "Market (Closing Odds)",
        "short_label": "Market",
        "type": "direct",
        "prob_col": "p_mkt_home",
        "features": [],
    },
    {
        "key": "raw_sim",
        "label": "Raw Monte Carlo Sim",
        "short_label": "Raw Sim",
        "type": "direct",
        "prob_col": "p_sim_home",
        "features": [],
    },
    {
        "key": "model_a_ppr",
        "label": "Model A: PPR only",
        "short_label": "Model A (PPR)",
        "type": "logreg",
        "features": ["d_ema_ppr"],
    },
    {
        "key": "model_b_phases",
        "label": "Model B: 4 Fázis-index",
        "short_label": "Model B (4 Fázis)",
        "type": "logreg",
        "features": [
            "d_ema_tomegeles",
            "d_ema_setup",
            "d_ema_kiszallo",
            "d_ema_befejezes",
        ],
    },
    {
        "key": "model_c_pca",
        "label": "Model C: PCA (Fázisok + PPR -> 3 PC)",
        "short_label": "Model C (PCA 3)",
        "type": "pca_logreg",
        "n_components": 3,
        "features": list(PHASE_FEATURE_COLS),
    },
    {
        "key": "model_d_pure",
        "label": "Model D: Pure Model (Sim + 4 Fázis + PPR)",
        "short_label": "Model D (Pure)",
        "type": "logreg",
        "features": ["logit_sim_home", *PHASE_FEATURE_COLS],
    },
    {
        "key": "model_e_hybrid",
        "label": "Model E: Hibrid (Piac + Sim + 4 Fázis + PPR)",
        "short_label": "Model E (Hibrid)",
        "type": "logreg",
        "features": ["logit_mkt_home", "logit_sim_home", *PHASE_FEATURE_COLS],
    },
)


@dataclass(slots=True)
class _PlayerPhaseState:
    """Mutable chronological EMA state for one DartConnect player."""

    matches_played: int = 0
    ema_ppr: float | None = None
    ema_tomegeles: float | None = None
    ema_setup: float | None = None
    ema_kiszallo: float | None = None
    ema_befejezes: float | None = None
    ema_osszesitett: float | None = None

    def snapshot(self) -> dict[str, float | int | None]:
        return {
            "matches_played": self.matches_played,
            "ema_ppr": self.ema_ppr,
            "ema_tomegeles": self.ema_tomegeles,
            "ema_setup": self.ema_setup,
            "ema_kiszallo": self.ema_kiszallo,
            "ema_befejezes": self.ema_befejezes,
            "ema_osszesitett": self.ema_osszesitett,
        }


def _update_ema(prev: float | None, obs: float | None, alpha: float) -> float | None:
    """Update exponential moving average ignoring missing/non-finite observations."""
    if obs is None or not math.isfinite(obs):
        return prev
    if prev is None:
        return float(obs)
    return alpha * float(obs) + (1.0 - alpha) * prev


def _classify_dc_tier(tournament_id: str | None) -> str:
    """Map DartConnect tournament_id into 'pdc' or 'wdf' tier."""
    stage = classify_tournament_stage(tournament_id)
    return "pdc" if stage in PDC_STAGES else "wdf"


def _shrink_state(
    state: dict[str, float | int | None],
    prior_ppr: float,
    prior_weight: int = PRIOR_WEIGHT,
    neutral_phase: float = NEUTRAL_PHASE_INDEX,
) -> dict[str, float]:
    """Apply empirical-Bayes shrinkage toward tier-separated prior."""
    n = int(state["matches_played"])
    raw_ppr = state["ema_ppr"] if state["ema_ppr"] is not None else prior_ppr
    out: dict[str, float] = {
        "matches_played": float(n),
        "ema_ppr": _shrink(float(raw_ppr), n, prior_ppr, prior_weight),
    }
    for ph in ("tomegeles", "setup", "kiszallo", "befejezes", "osszesitett"):
        key = f"ema_{ph}"
        raw_val = state[key] if state[key] is not None else neutral_phase
        out[key] = _shrink(float(raw_val), n, neutral_phase, prior_weight)
    return out


class PhaseTimeline:
    """Chronological index of strictly pre-match EMA phase states per DartConnect player."""

    def __init__(
        self,
        dates: dict[str, list[str]],
        states: dict[str, list[dict[str, float | int | None]]],
        latest_states: dict[str, dict[str, float | int | None]],
        tier_priors_by_date: dict[str, list[tuple[str, float]]],
    ) -> None:
        self._dates = dates
        self._states = states
        self._latest = latest_states
        # Sorted list of (date_str, running_ppr_prior) per tier
        self._tier_dates: dict[str, list[str]] = {}
        self._tier_priors: dict[str, list[float]] = {}
        for tier, items in tier_priors_by_date.items():
            self._tier_dates[tier] = [d for d, _ in items]
            self._tier_priors[tier] = [p for _, p in items]

    def get_tier_prior_before(self, tier: str, match_date: str) -> float:
        """Return running tier PPR prior strictly before `match_date`."""
        dates = self._tier_dates.get(tier)
        if not dates:
            return DEFAULT_TIER_PPR_PRIOR.get(tier, 80.0)
        idx = bisect_left(dates, match_date)
        if idx < len(dates):
            return self._tier_priors[tier][idx]
        return self._tier_priors[tier][-1]

    def get_features_before(
        self,
        player_key: str,
        match_date: str,
        tier: str = "pdc",
        prior_weight: int = PRIOR_WEIGHT,
    ) -> dict[str, float]:
        """Return shrunk pre-match EMA features strictly BEFORE `match_date`."""
        prior_ppr = self.get_tier_prior_before(tier, match_date)
        dates = self._dates.get(player_key)
        if not dates:
            empty_state: dict[str, float | int | None] = {
                "matches_played": 0,
                "ema_ppr": None,
                "ema_tomegeles": None,
                "ema_setup": None,
                "ema_kiszallo": None,
                "ema_befejezes": None,
                "ema_osszesitett": None,
            }
            return _shrink_state(empty_state, prior_ppr, prior_weight=prior_weight)

        idx = bisect_left(dates, match_date)
        if idx < len(dates):
            raw_state = self._states[player_key][idx]
        else:
            raw_state = self._latest[player_key]
        return _shrink_state(raw_state, prior_ppr, prior_weight=prior_weight)


def compute_szeles_match_phase_indices(
    matches_df: pd.DataFrame,
    turns_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute per-(mi, side) 4-phase indices using 'Széles kiszálló' boundaries."""
    played = prepare_played_turns(turns_df)
    played["phase"] = classify_turn_phase_custom(
        played["prev_score"],
        tomegeles_min=SZELES_TOMEGELES_MIN,
        setup_min=SZELES_SETUP_MIN,
        kiszallo_min=SZELES_KISZALLO_MIN,
    )
    return build_player_match_indices(played, matches_df)


def build_prematch_phase_timeline(
    db_path: Path | str = config.FULL_DB_PATH,
    processed_dir: Path = FULL_PROCESSED_DIR,
) -> PhaseTimeline:
    """Build strictly chronological pre-match EMA phase timeline with tier-separated priors."""
    matches_df = pd.read_parquet(processed_dir / "matches.parquet")
    turns_df = pd.read_parquet(processed_dir / "turns.parquet")
    pm_df = compute_szeles_match_phase_indices(matches_df, turns_df)

    # Index per-(mi, side) phase indices for O(1) lookup
    pm_lookup: dict[tuple[str, str], dict[str, float]] = {}
    for row in pm_df.itertuples(index=False):
        pm_lookup[(str(row.mi), str(row.side))] = {
            "tomegeles": float(row.idx_tomegeles),
            "setup": float(row.idx_setup),
            "kiszallo": float(row.idx_kiszallo),
            "befejezes": float(row.idx_befejezes),
            "osszesitett": float(row.idx_osszesitett_equal),
        }

    with sqlite3.connect(Path(db_path)) as conn:
        db_rows = conn.execute(
            """
            SELECT mi, tournament_id, home_name, away_name,
                   home_ppr, away_ppr, match_start_date, raw_match_info_json
            FROM matches
            """
        ).fetchall()

    enriched: list[tuple[Any, str, str, tuple[Any, ...]]] = []
    for row in db_rows:
        dt, date_str = _parse_match_datetime(row[0], row[6], row[7])
        enriched.append((dt, str(row[0]), date_str, row))
    enriched.sort(key=lambda item: (item[0], item[1]))

    player_states: dict[str, _PlayerPhaseState] = {}
    dates: dict[str, list[str]] = defaultdict(list)
    states: dict[str, list[dict[str, float | int | None]]] = defaultdict(list)

    tier_ppr_sum: dict[str, float] = {"pdc": 0.0, "wdf": 0.0}
    tier_ppr_cnt: dict[str, int] = {"pdc": 0, "wdf": 0}
    tier_priors_by_date: dict[str, list[tuple[str, float]]] = {"pdc": [], "wdf": []}

    for _, mi, date_str, row in enriched:
        _, tournament_id, home_name, away_name, home_ppr, away_ppr, _, _ = row
        tier = _classify_dc_tier(tournament_id)

        current_prior_ppr = (
            tier_ppr_sum[tier] / tier_ppr_cnt[tier]
            if tier_ppr_cnt[tier] > 0
            else DEFAULT_TIER_PPR_PRIOR[tier]
        )
        tier_priors_by_date[tier].append((date_str, current_prior_ppr))

        home_key = canonical_player_key(home_name or "")
        away_key = canonical_player_key(away_name or "")
        home_st = player_states.setdefault(home_key, _PlayerPhaseState())
        away_st = player_states.setdefault(away_key, _PlayerPhaseState())

        # Record strictly pre-match snapshots BEFORE updating with match `mi`
        dates[home_key].append(date_str)
        states[home_key].append(home_st.snapshot())
        dates[away_key].append(date_str)
        states[away_key].append(away_st.snapshot())

        # Update player EMA states with match `mi`
        for p_st, side, ppr_obs in (
            (home_st, "home", home_ppr),
            (away_st, "away", away_ppr),
        ):
            ppr_val = float(ppr_obs) if ppr_obs is not None and np.isfinite(ppr_obs) and ppr_obs > 0 else None
            p_st.ema_ppr = _update_ema(p_st.ema_ppr, ppr_val, EMA_ALPHAS["ppr"])

            ph_obs = pm_lookup.get((mi, side), {})
            p_st.ema_tomegeles = _update_ema(p_st.ema_tomegeles, ph_obs.get("tomegeles"), EMA_ALPHAS["tomegeles"])
            p_st.ema_setup = _update_ema(p_st.ema_setup, ph_obs.get("setup"), EMA_ALPHAS["setup"])
            p_st.ema_kiszallo = _update_ema(p_st.ema_kiszallo, ph_obs.get("kiszallo"), EMA_ALPHAS["kiszallo"])
            p_st.ema_befejezes = _update_ema(p_st.ema_befejezes, ph_obs.get("befejezes"), EMA_ALPHAS["befejezes"])
            p_st.ema_osszesitett = _update_ema(p_st.ema_osszesitett, ph_obs.get("osszesitett"), EMA_ALPHAS["osszesitett"])
            p_st.matches_played += 1

            if ppr_val is not None:
                tier_ppr_sum[tier] += ppr_val
                tier_ppr_cnt[tier] += 1

    latest_states = {k: st.snapshot() for k, st in player_states.items()}
    return PhaseTimeline(
        dates=dates,
        states=states,
        latest_states=latest_states,
        tier_priors_by_date=tier_priors_by_date,
    )


def attach_prematch_phase_features(
    matched_df: pd.DataFrame,
    phase_timeline: PhaseTimeline,
) -> pd.DataFrame:
    """Attach strictly pre-match EMA phase differential features to matched OddsPortal rows."""
    df = matched_df.copy()
    feat_rows: list[dict[str, float]] = []

    for row in df.itertuples(index=False):
        tier = "wdf" if row.tournament_group == "WDF" else "pdc"
        h_feat = phase_timeline.get_features_before(str(row.home_key), str(row.match_date), tier=tier)
        a_feat = phase_timeline.get_features_before(str(row.away_key), str(row.match_date), tier=tier)
        feat_rows.append(
            {
                "home_ema_ppr": h_feat["ema_ppr"],
                "away_ema_ppr": a_feat["ema_ppr"],
                "d_ema_ppr": h_feat["ema_ppr"] - a_feat["ema_ppr"],
                "d_ema_tomegeles": h_feat["ema_tomegeles"] - a_feat["ema_tomegeles"],
                "d_ema_setup": h_feat["ema_setup"] - a_feat["ema_setup"],
                "d_ema_kiszallo": h_feat["ema_kiszallo"] - a_feat["ema_kiszallo"],
                "d_ema_befejezes": h_feat["ema_befejezes"] - a_feat["ema_befejezes"],
                "d_ema_osszesitett": h_feat["ema_osszesitett"] - a_feat["ema_osszesitett"],
            }
        )

    feat_df = pd.DataFrame(feat_rows, index=df.index)
    return pd.concat([df, feat_df], axis=1)


def run_walk_forward_pipeline(
    df: pd.DataFrame,
    spec: dict[str, Any],
    min_train_size: int = 150,
    step_size: int = 50,
    c_reg: float = 1.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run strict chronological Walk-Forward evaluation for one model spec.

    Fits StandardScaler / PCA / LogisticRegression ONLY inside each training fold.
    """
    n_total = len(df)
    if n_total <= min_train_size:
        raise ValueError(f"Dataset too small ({n_total}) for min_train_size={min_train_size}.")

    model_type = spec["type"]
    feature_cols: list[str] = spec.get("features", [])

    if model_type == "direct":
        oos_df = df.iloc[min_train_size:].copy().reset_index(drop=True)
        oos_df["p_model_home"] = np.clip(
            oos_df[spec["prob_col"]].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6
        )
        return oos_df, {"n_folds": 0, "coefs_mean": {}, "pca_explained_variance_ratio_mean": []}

    oos_chunks: list[pd.DataFrame] = []
    fold_coefs: list[np.ndarray] = []
    fold_pca_var: list[np.ndarray] = []

    for fold_idx, start in enumerate(range(min_train_size, n_total, step_size)):
        end = min(start + step_size, n_total)
        train_df = df.iloc[:start]
        test_df = df.iloc[start:end].copy()

        if "match_timestamp" in df.columns:
            if train_df["match_timestamp"].max() > test_df["match_timestamp"].min():
                raise ValueError(f"Chronological violation in fold {fold_idx}.")

        x_train = train_df[feature_cols].to_numpy(dtype=float)
        y_train = train_df["home_win"].to_numpy(dtype=int)
        x_test = test_df[feature_cols].to_numpy(dtype=float)

        if len(np.unique(y_train)) < 2:
            p_pred = np.full(len(test_df), float(y_train[0]), dtype=float)
        else:
            if model_type == "pca_logreg":
                n_comp = min(int(spec.get("n_components", 3)), x_train.shape[1], x_train.shape[0])
                pipe = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("pca", PCA(n_components=n_comp)),
                        ("clf", LogisticRegression(C=c_reg, penalty="l2", solver="lbfgs", max_iter=1000)),
                    ]
                )
                pipe.fit(x_train, y_train)
                p_pred = pipe.predict_proba(x_test)[:, 1]
                fold_pca_var.append(pipe.named_steps["pca"].explained_variance_ratio_)
                fold_coefs.append(pipe.named_steps["clf"].coef_[0])
            else:
                pipe = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", LogisticRegression(C=c_reg, penalty="l2", solver="lbfgs", max_iter=1000)),
                    ]
                )
                pipe.fit(x_train, y_train)
                p_pred = pipe.predict_proba(x_test)[:, 1]
                fold_coefs.append(pipe.named_steps["clf"].coef_[0])

        test_df["p_model_home"] = np.clip(p_pred, 1e-6, 1.0 - 1e-6)
        test_df["wf_fold"] = fold_idx
        oos_chunks.append(test_df)

    oos_df = pd.concat(oos_chunks, axis=0).reset_index(drop=True)

    coefs_mean: dict[str, float] = {}
    if fold_coefs and model_type == "logreg":
        mean_c = np.mean(np.vstack(fold_coefs), axis=0)
        coefs_mean = {col: round(float(val), 4) for col, val in zip(feature_cols, mean_c)}

    pca_var_mean: list[float] = []
    if fold_pca_var:
        pca_var_mean = [round(float(v), 4) for v in np.mean(np.vstack(fold_pca_var), axis=0)]

    meta = {
        "n_folds": len(oos_chunks),
        "coefs_mean": coefs_mean,
        "pca_explained_variance_ratio_mean": pca_var_mean,
        "pca_cumulative_variance_mean": round(float(sum(pca_var_mean)), 4) if pca_var_mean else None,
    }
    return oos_df, meta


def _compute_model_metrics(oos_df: pd.DataFrame) -> dict[str, Any]:
    """Compute probabilistic and economic metrics on OOS DataFrame with `p_model_home`."""
    y = oos_df["home_win"].to_numpy(dtype=int)
    p = oos_df["p_model_home"].to_numpy(dtype=float)
    p_mkt = oos_df["p_mkt_home"].to_numpy(dtype=float)

    overall = {
        "n": int(len(oos_df)),
        "logloss": round(float(log_loss(y, p, labels=[0, 1])), 5),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "roc_auc": round(float(roc_auc_score(y, p)), 5),
        "corr_with_mkt": round(float(np.corrcoef(p, p_mkt)[0, 1]), 5),
    }

    warm_df = oos_df[oos_df["is_warm"]]
    if not warm_df.empty and warm_df["home_win"].nunique() > 1:
        y_w = warm_df["home_win"].to_numpy(dtype=int)
        p_w = warm_df["p_model_home"].to_numpy(dtype=float)
        warm = {
            "n": int(len(warm_df)),
            "logloss": round(float(log_loss(y_w, p_w, labels=[0, 1])), 5),
            "brier": round(float(brier_score_loss(y_w, p_w)), 5),
            "roc_auc": round(float(roc_auc_score(y_w, p_w)), 5),
        }
    else:
        warm = {"n": int(len(warm_df))}

    b2, bets_2_df = evaluate_betting_strategy(oos_df, edge_threshold=0.02, prob_col="p_model_home")
    b5, _ = evaluate_betting_strategy(oos_df, edge_threshold=0.05, prob_col="p_model_home")

    uk_df = oos_df[oos_df["tournament_group"] == "UK Open"]
    uk_b2, _ = evaluate_betting_strategy(uk_df, edge_threshold=0.02, prob_col="p_model_home")
    uk_b5, _ = evaluate_betting_strategy(uk_df, edge_threshold=0.05, prob_col="p_model_home")

    return {
        "overall": overall,
        "warm_ge10": warm,
        "betting": {
            "edge_0.02": {
                "n_bets": b2["n_bets"],
                "roi_pct": round(float(b2["roi_pct"]), 2),
                "z_score": round(float(b2["z_score"]), 2),
                "total_profit": round(float(b2["total_profit"]), 2),
            },
            "edge_0.05": {
                "n_bets": b5["n_bets"],
                "roi_pct": round(float(b5["roi_pct"]), 2),
                "z_score": round(float(b5["z_score"]), 2),
                "total_profit": round(float(b5["total_profit"]), 2),
            },
            "uk_open_edge_0.02": {
                "n_bets": uk_b2["n_bets"],
                "roi_pct": round(float(uk_b2["roi_pct"]), 2),
                "z_score": round(float(uk_b2["z_score"]), 2),
                "total_profit": round(float(uk_b2["total_profit"]), 2),
            },
            "uk_open_edge_0.05": {
                "n_bets": uk_b5["n_bets"],
                "roi_pct": round(float(uk_b5["roi_pct"]), 2),
                "z_score": round(float(uk_b5["z_score"]), 2),
                "total_profit": round(float(uk_b5["total_profit"]), 2),
            },
        },
        "_bets_2_df": bets_2_df,
    }


def plot_phase_models_comparison(
    model_results: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot LogLoss and ROC-AUC across all 7 models (Overall & Warm) at 180 dpi."""
    _setup_plot_style()
    labels = [r["short_label"] for r in model_results]
    x = np.arange(len(labels))
    width = 0.36

    ll_all = [r["metrics"]["overall"]["logloss"] for r in model_results]
    ll_warm = [r["metrics"]["warm_ge10"]["logloss"] for r in model_results]
    auc_all = [r["metrics"]["overall"]["roc_auc"] for r in model_results]
    auc_warm = [r["metrics"]["warm_ge10"]["roc_auc"] for r in model_results]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), dpi=180)

    # Panel 1: LogLoss (lower is better)
    ax1 = axes[0]
    b1 = ax1.bar(x - width / 2, ll_all, width, label="Összes OOS", color=_PALETTE["navy"])
    b2 = ax1.bar(x + width / 2, ll_warm, width, label="Warm (≥10 meccs)", color=_PALETTE["teal"])
    ax1.axhline(ll_all[0], color=_PALETTE["coral"], linestyle="--", linewidth=1.1, label="Piac (LogLoss)")
    ax1.set_title("Walk-Forward OOS LogLoss (alacsonyabb a jobb)")
    ax1.set_ylabel("LogLoss")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right")
    ax1.set_ylim(0.55, max(max(ll_all), max(ll_warm)) * 1.06)
    ax1.legend(loc="upper right", fontsize=8)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7)

    # Panel 2: ROC-AUC (higher is better)
    ax2 = axes[1]
    b3 = ax2.bar(x - width / 2, auc_all, width, label="Összes OOS", color=_PALETTE["indigo"])
    b4 = ax2.bar(x + width / 2, auc_warm, width, label="Warm (≥10 meccs)", color=_PALETTE["emerald"])
    ax2.axhline(auc_all[0], color=_PALETTE["coral"], linestyle="--", linewidth=1.1, label="Piac (ROC-AUC)")
    ax2.set_title("Walk-Forward OOS ROC-AUC (magasabb a jobb)")
    ax2.set_ylabel("ROC-AUC")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=28, ha="right")
    ax2.set_ylim(0.50, min(0.85, max(max(auc_all), max(auc_warm)) * 1.08))
    ax2.legend(loc="lower right", fontsize=8)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        ax2.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7)

    fig.suptitle(
        "Fázis-alapú pre-match modellek összehasonlítása (Walk-Forward OOS)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_phase_models_roi(
    bets_by_model: dict[str, tuple[str, pd.DataFrame, dict[str, Any]]],
    output_path: Path,
) -> Path:
    """Plot cumulative Walk-Forward OOS profit curves at edge >= 0.02 (180 dpi)."""
    _setup_plot_style()
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=180)
    colors = {
        "model_b_phases": _PALETTE["amber"],
        "model_d_pure": _PALETTE["teal"],
        "model_e_hybrid": _PALETTE["navy"],
    }

    for key, (label, bets_df, stats) in bets_by_model.items():
        if bets_df.empty:
            continue
        x_vals = np.arange(1, len(bets_df) + 1)
        y_vals = bets_df["cum_flat_profit"].to_numpy(dtype=float)
        legend_lbl = (
            f"{label} (n={stats['n_bets']}, ROI={stats['roi_pct']:+.1f}%, Z={stats['z_score']:+.2f})"
        )
        ax.plot(x_vals, y_vals, linewidth=2.0, color=colors.get(key, _PALETTE["slate"]), label=legend_lbl)

    ax.axhline(0.0, color="#475569", linestyle="--", linewidth=1.0)
    ax.set_title("Kumulatív Walk-Forward OOS profit (Flat 1 egység, Edge ≥ 2%)")
    ax.set_xlabel("Fogadások sorszáma (kronologikus OOS)")
    ax.set_ylabel("Kumulatív profit (egység)")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_phase_feature_models(
    db_path: Path | str = config.FULL_DB_PATH,
    processed_dir: Path = FULL_PROCESSED_DIR,
    min_train_size: int = 150,
    step_size: int = 50,
    n_legs_sim: int = 3_000,
    n_matches_mc: int = 8_000,
    summary_path: Path = SUMMARY_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Execute end-to-end pre-match EMA phase timeline & 7-model Walk-Forward evaluation."""
    t0 = time.perf_counter()

    matched_df, counts = build_full_matched_dataset(
        db_path=db_path,
        n_legs_sim=n_legs_sim,
        n_matches_mc=n_matches_mc,
    )
    phase_timeline = build_prematch_phase_timeline(db_path=db_path, processed_dir=processed_dir)
    df = attach_prematch_phase_features(matched_df, phase_timeline)

    model_results: list[dict[str, Any]] = []
    bets_for_plot: dict[str, tuple[str, pd.DataFrame, dict[str, Any]]] = {}

    for spec in MODEL_SPECS:
        oos_df, meta = run_walk_forward_pipeline(
            df,
            spec=spec,
            min_train_size=min_train_size,
            step_size=step_size,
            c_reg=1.0,
        )
        metrics = _compute_model_metrics(oos_df)
        bets_2_df = metrics.pop("_bets_2_df")
        if spec["key"] in ("model_b_phases", "model_d_pure", "model_e_hybrid"):
            bets_for_plot[spec["key"]] = (
                spec["short_label"],
                bets_2_df,
                metrics["betting"]["edge_0.02"],
            )

        model_results.append(
            {
                "key": spec["key"],
                "label": spec["label"],
                "short_label": spec["short_label"],
                "features": spec["features"],
                "metrics": metrics,
                "meta": meta,
            }
        )

    fig1 = plot_phase_models_comparison(
        model_results, figures_dir / "full_phase_models_comparison.png"
    )
    fig2 = plot_phase_models_roi(
        bets_for_plot, figures_dir / "full_phase_models_roi.png"
    )

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "dataset": {
            "n_matched": int(len(df)),
            "n_walkforward_oos": int(len(df) - min_train_size),
            "n_warm_matched": counts["n_warm_matches"],
            "n_cold_matched": counts["n_cold_matches"],
            "min_train_size": min_train_size,
            "step_size": step_size,
            "boundaries_szeles_kiszallo": {
                "tomegeles_min": SZELES_TOMEGELES_MIN,
                "setup_min": SZELES_SETUP_MIN,
                "kiszallo_min": SZELES_KISZALLO_MIN,
            },
            "ema_alphas": EMA_ALPHAS,
            "prior_weight": PRIOR_WEIGHT,
        },
        "models": model_results,
        "figures": [str(fig1), str(fig2)],
        "elapsed_seconds": elapsed,
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    summary = run_phase_feature_models()
    print(f"Completed in {summary['elapsed_seconds']}s | OOS n={summary['dataset']['n_walkforward_oos']}")
    for m in summary["models"]:
        ov = m["metrics"]["overall"]
        wm = m["metrics"]["warm_ge10"]
        b2 = m["metrics"]["betting"]["edge_0.02"]
        print(
            f"{m['label']:45s} | LL={ov['logloss']:.5f} | AUC={ov['roc_auc']:.5f} "
            f"| WarmLL={wm.get('logloss', float('nan')):.5f} | ROI@2%={b2['roi_pct']:+.2f}% (n={b2['n_bets']}, Z={b2['z_score']:+.2f})"
        )


if __name__ == "__main__":
    main()
