"""Phase 4 & 5: Market Comparison, L2 Calibration & Chronological Walk-Forward Backtest.

Connects pre-match player profiles (`features.player_profiles.build_prematch_dataset`),
Monte Carlo leg/match simulation (`models.leg_simulator.simulate_match`), and
OddsPortal closing odds (`scrapers.oddsportal_darts.match_odds_to_dartconnect`) on
UK Open 2024 (`pdcuko24`) and UK Open 2025 (`pdcuko25`).

Performs strict chronological expanding-window Walk-Forward validation using
L2-regularized Logistic Regression, evaluates probabilistic accuracy (LogLoss,
Brier score, calibration bins) and economic performance (flat 1-unit & 0.25x Kelly
at +2% and +5% edge thresholds), saves `data/processed/backtest_summary.json`,
and generates 2 180-dpi Hungarian-labeled figures in `reports/figures/`.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from features.player_profiles import build_prematch_dataset
from models.leg_simulator import simulate_match
from scrapers.oddsportal_darts import match_odds_to_dartconnect

FIGURES_DIR: Path = PROJECT_ROOT / "reports" / "figures"
SUMMARY_PATH: Path = config.PROCESSED_DATA_DIR / "backtest_summary.json"

DEFAULT_TOURNAMENTS: tuple[tuple[str, str], ...] = (
    ("pdcuko24", "uk-open-2024"),
    ("pdcuko25", "uk-open-2025"),
)


def remove_overround(home_odds: float, away_odds: float) -> tuple[float, float]:
    """Compute margin-removed (fair) implied probabilities from decimal odds."""
    if home_odds <= 1.0 or away_odds <= 1.0:
        raise ValueError(
            f"Decimal odds must be > 1.0, got home_odds={home_odds}, away_odds={away_odds}"
        )
    raw_home = 1.0 / float(home_odds)
    raw_away = 1.0 / float(away_odds)
    overround = raw_home + raw_away
    return raw_home / overround, raw_away / overround


def safe_logit(probs: np.ndarray | float, eps: float = 1e-6) -> np.ndarray | float:
    """Compute numerically stable log-odds logit(p) = log(p / (1 - p))."""
    clipped = np.clip(probs, eps, 1.0 - eps)
    result = np.log(clipped / (1.0 - clipped))
    if np.ndim(probs) == 0:
        return float(result)
    return result


def build_matched_simulation_dataset(
    db_path: Path | str = config.DEFAULT_DB_PATH,
    tournaments: tuple[tuple[str, str], ...] = DEFAULT_TOURNAMENTS,
    n_legs_sim: int = 4_000,
    n_matches_mc: int = 10_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Build chronologically sorted matched dataset with pre-match sims and market odds."""
    prematch_df, _ = build_prematch_dataset(db_path=db_path)

    odds_records: list[dict[str, Any]] = []
    for tournament_id, tournament_slug in tournaments:
        res = match_odds_to_dartconnect(
            db_path=db_path,
            tournament_id=tournament_id,
            tournament_slug=tournament_slug,
        )
        for item in res["matched"]:
            h_odds = item.get("home_odds")
            a_odds = item.get("away_odds")
            if h_odds is None or a_odds is None or h_odds <= 1.0 or a_odds <= 1.0:
                continue
            p_mkt_home, p_mkt_away = remove_overround(float(h_odds), float(a_odds))
            odds_records.append(
                {
                    "mi": item["mi"],
                    "tournament_slug": tournament_slug,
                    "round_label": item.get("round_label"),
                    "stage": item.get("stage"),
                    "home_odds": float(h_odds),
                    "away_odds": float(a_odds),
                    "p_mkt_home": p_mkt_home,
                    "p_mkt_away": p_mkt_away,
                }
            )

    if not odds_records:
        raise ValueError("No matched odds records found for the specified tournaments.")

    odds_df = pd.DataFrame(odds_records).drop_duplicates(subset=["mi"], keep="first")

    merged = prematch_df.merge(odds_df, on="mi", how="inner")
    merged = merged.sort_values(
        by=["match_timestamp", "mi"], ascending=[True, True]
    ).reset_index(drop=True)

    p_sim_home_list: list[float] = []
    p_hold_a_list: list[float] = []
    p_hold_b_list: list[float] = []
    target_legs_list: list[int] = []

    for idx, row in merged.iterrows():
        h_score = int(row["home_score"] or 0)
        a_score = int(row["away_score"] or 0)
        target = max(h_score, a_score, 1)
        sim_res = simulate_match(
            profile_a=row["home_profile"],
            profile_b=row["away_profile"],
            format_type="first_to_legs",
            target=target,
            n_legs_sim=n_legs_sim,
            n_matches_mc=n_matches_mc,
            seed=seed + int(idx),
        )
        p_sim_home_list.append(float(sim_res["p_home_win"]))
        p_hold_a_list.append(float(sim_res["p_hold_a"]))
        p_hold_b_list.append(float(sim_res["p_hold_b"]))
        target_legs_list.append(target)

    merged["target_legs"] = target_legs_list
    merged["p_sim_home"] = p_sim_home_list
    merged["p_sim_away"] = 1.0 - merged["p_sim_home"]
    merged["p_hold_a"] = p_hold_a_list
    merged["p_hold_b"] = p_hold_b_list
    merged["logit_sim_home"] = safe_logit(merged["p_sim_home"].to_numpy(dtype=float))
    merged["logit_mkt_home"] = safe_logit(merged["p_mkt_home"].to_numpy(dtype=float))
    merged["is_tv_int"] = merged["is_tv"].astype(int)

    return merged


def run_walk_forward_calibration(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    min_train_size: int = 80,
    step_size: int = 25,
    c_reg: float = 1.0,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run strict chronological expanding-window Walk-Forward L2 Logistic Regression.

    Expects `df` to be sorted chronologically. Never leaks future rows into training.
    Returns `(oos_df, fold_metadata)`.
    """
    if feature_cols is None:
        feature_cols = ["logit_sim_home", "logit_mkt_home"]

    n_total = len(df)
    if n_total <= min_train_size:
        raise ValueError(
            f"Dataset too small ({n_total} rows) for min_train_size={min_train_size}."
        )
    if step_size <= 0:
        raise ValueError(f"step_size must be positive, got {step_size}.")

    oos_chunks: list[pd.DataFrame] = []
    fold_metadata: list[dict[str, Any]] = []

    for fold_idx, start in enumerate(range(min_train_size, n_total, step_size)):
        end = min(start + step_size, n_total)
        train_df = df.iloc[:start]
        test_df = df.iloc[start:end].copy()

        # Verify strict chronological ordering (train <= test)
        if "match_timestamp" in df.columns:
            max_train_ts = train_df["match_timestamp"].max()
            min_test_ts = test_df["match_timestamp"].min()
            if max_train_ts > min_test_ts:
                raise ValueError(
                    f"Chronological violation in fold {fold_idx}: "
                    f"max_train_ts={max_train_ts} > min_test_ts={min_test_ts}"
                )

        x_train = train_df[feature_cols].to_numpy(dtype=float)
        y_train = train_df["home_win"].to_numpy(dtype=int)
        x_test = test_df[feature_cols].to_numpy(dtype=float)

        unique_classes = np.unique(y_train)
        if len(unique_classes) < 2:
            # Fallback if synthetic test fold has only one class
            p_cal = np.full(len(test_df), float(unique_classes[0]), dtype=float)
            coefs: list[float] = [0.0] * len(feature_cols)
            intercept = 0.0
        else:
            clf = LogisticRegression(
                C=c_reg,
                penalty="l2",
                solver="lbfgs",
                max_iter=1000,
            )
            clf.fit(x_train, y_train)
            p_cal = clf.predict_proba(x_test)[:, 1]
            coefs = [float(c) for c in clf.coef_[0]]
            intercept = float(clf.intercept_[0])

        test_df["p_cal_home"] = np.clip(p_cal, 1e-6, 1.0 - 1e-6)
        test_df["p_cal_away"] = 1.0 - test_df["p_cal_home"]
        test_df["wf_fold"] = fold_idx
        oos_chunks.append(test_df)

        fold_metadata.append(
            {
                "fold": fold_idx,
                "train_start_idx": 0,
                "train_end_idx": start - 1,
                "test_start_idx": start,
                "test_end_idx": end - 1,
                "n_train": len(train_df),
                "n_test": len(test_df),
                "intercept": intercept,
                "coefs": dict(zip(feature_cols, coefs)),
            }
        )

    oos_df = pd.concat(oos_chunks, axis=0).reset_index(drop=True)
    return oos_df, fold_metadata


def compute_calibration_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 8,
) -> list[dict[str, Any]]:
    """Compute reliability diagram bins (predicted mean vs actual win rate)."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []

    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (y_prob_arr >= lo) & (y_prob_arr <= hi)
        else:
            mask = (y_prob_arr >= lo) & (y_prob_arr < hi)
        count = int(mask.sum())
        if count > 0:
            bins.append(
                {
                    "bin_lower": lo,
                    "bin_upper": hi,
                    "count": count,
                    "mean_pred": float(y_prob_arr[mask].mean()),
                    "actual_win_rate": float(y_true_arr[mask].mean()),
                }
            )
    return bins


def evaluate_betting_strategy(
    oos_df: pd.DataFrame,
    edge_threshold: float,
    prob_col: str = "p_cal_home",
    kelly_fraction: float = 0.25,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate flat 1-unit and fractional Kelly betting on OOS matches.

    For each match, evaluates both Home and Away against offered decimal odds:
    `edge = p_model - (1.0 / odds)` (equivalently positive-EV probability margin
    over bookmaker implied probability). Selects at most 1 side per match (the
    higher edge side) when `edge >= edge_threshold`.
    """
    bet_rows: list[dict[str, Any]] = []

    for _, row in oos_df.iterrows():
        p_home = float(row[prob_col])
        p_away = 1.0 - p_home
        h_odds = float(row["home_odds"])
        a_odds = float(row["away_odds"])
        y_home = int(row["home_win"])

        edge_home = p_home - (1.0 / h_odds)
        edge_away = p_away - (1.0 / a_odds)

        if edge_home >= edge_away and edge_home >= edge_threshold:
            side = "home"
            p_bet = p_home
            odds_bet = h_odds
            edge_bet = edge_home
            won = y_home == 1
        elif edge_away > edge_home and edge_away >= edge_threshold:
            side = "away"
            p_bet = p_away
            odds_bet = a_odds
            edge_bet = edge_away
            won = y_home == 0
        else:
            continue

        flat_profit = (odds_bet - 1.0) if won else -1.0
        # Full Kelly fraction: (p * odds - 1) / (odds - 1)
        full_kelly = max(0.0, (p_bet * odds_bet - 1.0) / (odds_bet - 1.0))
        k_stake = kelly_fraction * full_kelly
        k_profit = k_stake * ((odds_bet - 1.0) if won else -1.0)

        bet_rows.append(
            {
                "mi": row["mi"],
                "match_date": row.get("match_date"),
                "side": side,
                "p_bet": p_bet,
                "odds": odds_bet,
                "edge": edge_bet,
                "won": int(won),
                "flat_profit": flat_profit,
                "kelly_stake": k_stake,
                "kelly_profit": k_profit,
            }
        )

    bets_df = pd.DataFrame(bet_rows)
    if bets_df.empty:
        summary = {
            "edge_threshold": edge_threshold,
            "n_bets": 0,
            "wins": 0,
            "win_rate": 0.0,
            "total_staked": 0.0,
            "total_profit": 0.0,
            "roi_pct": 0.0,
            "z_score": 0.0,
            "kelly_fraction": kelly_fraction,
            "kelly_total_staked": 0.0,
            "kelly_total_profit": 0.0,
            "kelly_roi_pct": 0.0,
        }
        return summary, bets_df

    bets_df["cum_flat_profit"] = bets_df["flat_profit"].cumsum()
    bets_df["cum_kelly_profit"] = bets_df["kelly_profit"].cumsum()

    n_bets = int(len(bets_df))
    wins = int(bets_df["won"].sum())
    total_staked = float(n_bets)
    total_profit = float(bets_df["flat_profit"].sum())
    roi_pct = 100.0 * total_profit / total_staked

    # Exact analytical Z-score under H0: fair odds (E[profit_i] = 0, Var = odds_i - 1)
    null_var = float((bets_df["odds"] - 1.0).sum())
    z_score = total_profit / math.sqrt(null_var) if null_var > 0.0 else 0.0

    kelly_staked = float(bets_df["kelly_stake"].sum())
    kelly_profit = float(bets_df["kelly_profit"].sum())
    kelly_roi_pct = (100.0 * kelly_profit / kelly_staked) if kelly_staked > 0.0 else 0.0

    summary = {
        "edge_threshold": edge_threshold,
        "n_bets": n_bets,
        "wins": wins,
        "win_rate": float(wins / n_bets),
        "total_staked": total_staked,
        "total_profit": total_profit,
        "roi_pct": roi_pct,
        "z_score": z_score,
        "kelly_fraction": kelly_fraction,
        "kelly_total_staked": kelly_staked,
        "kelly_total_profit": kelly_profit,
        "kelly_roi_pct": kelly_roi_pct,
    }
    return summary, bets_df


def plot_calibration_and_probs(
    oos_df: pd.DataFrame,
    bins_sim: list[dict[str, Any]],
    bins_cal: list[dict[str, Any]],
    bins_mkt: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Generate 180-dpi Hungarian-labeled reliability diagram + p_sim vs p_mkt scatter."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=180)

    # Left: Calibration reliability diagram
    ax0 = axes[0]
    ax0.plot([0, 1], [0, 1], linestyle="--", color="#444444", linewidth=1.2, label="Tökéletes kalibráció (y=x)")

    for label, bins, color, marker in [
        ("Nyers szimulátor", bins_sim, "#e67e22", "o"),
        ("Kalibrált modell (OOS)", bins_cal, "#1f77b4", "s"),
        ("Piac (margin-tisztított)", bins_mkt, "#2ca02c", "^"),
    ]:
        if bins:
            xs = [b["mean_pred"] for b in bins]
            ys = [b["actual_win_rate"] for b in bins]
            ax0.plot(xs, ys, marker=marker, linewidth=1.8, markersize=6, color=color, label=label)

    ax0.set_title("Kalibrációs megbízhatósági diagram (Walk-Forward OOS)", fontsize=11, fontweight="bold")
    ax0.set_xlabel("Becsült hazai győzelmi valószínűség", fontsize=10)
    ax0.set_ylabel("Tényleges győzelmi arány", fontsize=10)
    ax0.set_xlim(0.0, 1.0)
    ax0.set_ylim(0.0, 1.0)
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="upper left", fontsize=8.5)

    # Right: Scatter p_sim vs p_mkt
    ax1 = axes[1]
    wins_mask = oos_df["home_win"] == 1
    ax1.scatter(
        oos_df.loc[wins_mask, "p_mkt_home"],
        oos_df.loc[wins_mask, "p_sim_home"],
        c="#1f77b4",
        alpha=0.65,
        s=28,
        label="Hazai győzelem",
    )
    ax1.scatter(
        oos_df.loc[~wins_mask, "p_mkt_home"],
        oos_df.loc[~wins_mask, "p_sim_home"],
        c="#d62728",
        alpha=0.65,
        s=28,
        label="Vendég győzelem",
    )
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#444444", linewidth=1.2, label="y = x")

    corr = float(oos_df["p_sim_home"].corr(oos_df["p_mkt_home"]))
    ax1.set_title(f"Nyers szimulátor vs. Piac (r = {corr:.3f})", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Piaci fair valószínűség (p_mkt_home)", fontsize=10)
    ax1.set_ylabel("Szimulátor valószínűség (p_sim_home)", fontsize=10)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_cumulative_roi(
    bets_2pct: pd.DataFrame,
    summary_2pct: dict[str, Any],
    bets_5pct: pd.DataFrame,
    summary_5pct: dict[str, Any],
    output_path: Path,
) -> Path:
    """Generate 180-dpi Hungarian-labeled cumulative flat-stake profit curve."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.0, 5.0), dpi=180)

    ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.1, label="Nullszaldó (0 egység)")

    if not bets_2pct.empty:
        x2 = np.arange(1, len(bets_2pct) + 1)
        lbl2 = (
            f"Edge >= +2% (n={summary_2pct['n_bets']}, "
            f"ROI={summary_2pct['roi_pct']:+.2f}%, Z={summary_2pct['z_score']:+.2f})"
        )
        ax.plot(x2, bets_2pct["cum_flat_profit"], color="#1f77b4", linewidth=2.0, label=lbl2)

    if not bets_5pct.empty:
        x5 = np.arange(1, len(bets_5pct) + 1)
        lbl5 = (
            f"Edge >= +5% (n={summary_5pct['n_bets']}, "
            f"ROI={summary_5pct['roi_pct']:+.2f}%, Z={summary_5pct['z_score']:+.2f})"
        )
        ax.plot(x5, bets_5pct["cum_flat_profit"], color="#2ca02c", linewidth=2.0, label=lbl5)

    ax.set_title(
        "Kumulatív flat-stake profit (Walk-Forward OOS fogadások)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Időrendi fogadások sorszáma (#)", fontsize=10)
    ax.set_ylabel("Kumulatív profit (egység)", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)

    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def run_pipeline(
    db_path: Path | str = config.DEFAULT_DB_PATH,
    min_train_size: int = 80,
    step_size: int = 25,
    n_legs_sim: int = 4_000,
    n_matches_mc: int = 10_000,
    summary_path: Path = SUMMARY_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Execute full Phase 4 & 5 pipeline and persist summary + figures."""
    t0 = time.perf_counter()
    df = build_matched_simulation_dataset(
        db_path=db_path,
        n_legs_sim=n_legs_sim,
        n_matches_mc=n_matches_mc,
    )

    oos_df, fold_metadata = run_walk_forward_calibration(
        df,
        feature_cols=["logit_sim_home", "logit_mkt_home"],
        min_train_size=min_train_size,
        step_size=step_size,
        c_reg=1.0,
    )
    # Also evaluate pure-simulator calibration (logit_sim_home only) for reference
    oos_sim_only_df, _ = run_walk_forward_calibration(
        df,
        feature_cols=["logit_sim_home"],
        min_train_size=min_train_size,
        step_size=step_size,
        c_reg=1.0,
    )

    y_oos = oos_df["home_win"].to_numpy(dtype=int)
    p_mkt_oos = oos_df["p_mkt_home"].to_numpy(dtype=float)
    p_sim_oos = oos_df["p_sim_home"].to_numpy(dtype=float)
    p_cal_oos = oos_df["p_cal_home"].to_numpy(dtype=float)
    p_cal_sim_only_oos = oos_sim_only_df["p_cal_home"].to_numpy(dtype=float)

    logloss_market = float(log_loss(y_oos, p_mkt_oos, labels=[0, 1]))
    logloss_raw_sim = float(log_loss(y_oos, p_sim_oos, labels=[0, 1]))
    logloss_calibrated_oos = float(log_loss(y_oos, p_cal_oos, labels=[0, 1]))
    logloss_sim_only_calibrated_oos = float(
        log_loss(y_oos, p_cal_sim_only_oos, labels=[0, 1])
    )

    brier_market = float(brier_score_loss(y_oos, p_mkt_oos))
    brier_raw_sim = float(brier_score_loss(y_oos, p_sim_oos))
    brier_calibrated_oos = float(brier_score_loss(y_oos, p_cal_oos))

    bins_sim = compute_calibration_bins(y_oos, p_sim_oos, n_bins=8)
    bins_cal = compute_calibration_bins(y_oos, p_cal_oos, n_bins=8)
    bins_mkt = compute_calibration_bins(y_oos, p_mkt_oos, n_bins=8)

    bet_2pct, bets_2pct_df = evaluate_betting_strategy(
        oos_df, edge_threshold=0.02, prob_col="p_cal_home", kelly_fraction=0.25
    )
    bet_5pct, bets_5pct_df = evaluate_betting_strategy(
        oos_df, edge_threshold=0.05, prob_col="p_cal_home", kelly_fraction=0.25
    )

    # Also compute pure-simulator betting for transparency
    bet_2pct_sim_only, _ = evaluate_betting_strategy(
        oos_sim_only_df, edge_threshold=0.02, prob_col="p_cal_home", kelly_fraction=0.25
    )
    bet_5pct_sim_only, _ = evaluate_betting_strategy(
        oos_sim_only_df, edge_threshold=0.05, prob_col="p_cal_home", kelly_fraction=0.25
    )

    # Top-5 largest model-vs-market discrepancies on OOS
    oos_with_diff = oos_df.copy()
    oos_with_diff["abs_sim_mkt_diff"] = (
        oos_with_diff["p_sim_home"] - oos_with_diff["p_mkt_home"]
    ).abs()
    top5_df = oos_with_diff.sort_values("abs_sim_mkt_diff", ascending=False).head(5)
    top5_discrepancies = [
        {
            "mi": str(r["mi"]),
            "match_date": str(r["match_date"]),
            "round_label": str(r.get("round_label") or ""),
            "home_name": str(r["home_name"]),
            "away_name": str(r["away_name"]),
            "home_score": int(r["home_score"]),
            "away_score": int(r["away_score"]),
            "home_win": int(r["home_win"]),
            "home_odds": float(r["home_odds"]),
            "away_odds": float(r["away_odds"]),
            "p_mkt_home": float(r["p_mkt_home"]),
            "p_sim_home": float(r["p_sim_home"]),
            "p_cal_home": float(r["p_cal_home"]),
            "abs_diff": float(r["abs_sim_mkt_diff"]),
        }
        for _, r in top5_df.iterrows()
    ]

    fig1_path = plot_calibration_and_probs(
        oos_df,
        bins_sim=bins_sim,
        bins_cal=bins_cal,
        bins_mkt=bins_mkt,
        output_path=figures_dir / "backtest_calibration_and_probs.png",
    )
    fig2_path = plot_cumulative_roi(
        bets_2pct_df,
        bet_2pct,
        bets_5pct_df,
        bet_5pct,
        output_path=figures_dir / "backtest_cumulative_roi.png",
    )

    elapsed_sec = time.perf_counter() - t0
    summary: dict[str, Any] = {
        "n_matched_total": int(len(df)),
        "n_walkforward_oos": int(len(oos_df)),
        "min_train_size": min_train_size,
        "step_size": step_size,
        "logloss_market": logloss_market,
        "logloss_raw_sim": logloss_raw_sim,
        "logloss_calibrated_oos": logloss_calibrated_oos,
        "logloss_sim_only_calibrated_oos": logloss_sim_only_calibrated_oos,
        "brier_market": brier_market,
        "brier_raw_sim": brier_raw_sim,
        "brier_calibrated_oos": brier_calibrated_oos,
        "calibration_bins": {
            "raw_sim": bins_sim,
            "calibrated_oos": bins_cal,
            "market": bins_mkt,
        },
        "economic_backtest": {
            "edge_0.02": bet_2pct,
            "edge_0.05": bet_5pct,
            "sim_only_edge_0.02": bet_2pct_sim_only,
            "sim_only_edge_0.05": bet_5pct_sim_only,
        },
        "top5_discrepancies": top5_discrepancies,
        "walkforward_folds": fold_metadata,
        "figures": [str(fig1_path), str(fig2_path)],
        "elapsed_seconds": round(elapsed_sec, 2),
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    summary = run_pipeline()
    print(json.dumps(
        {
            "n_matched_total": summary["n_matched_total"],
            "n_walkforward_oos": summary["n_walkforward_oos"],
            "logloss_market": round(summary["logloss_market"], 4),
            "logloss_raw_sim": round(summary["logloss_raw_sim"], 4),
            "logloss_calibrated_oos": round(summary["logloss_calibrated_oos"], 4),
            "logloss_sim_only_calibrated_oos": round(summary["logloss_sim_only_calibrated_oos"], 4),
            "brier_market": round(summary["brier_market"], 4),
            "brier_raw_sim": round(summary["brier_raw_sim"], 4),
            "brier_calibrated_oos": round(summary["brier_calibrated_oos"], 4),
            "edge_0.02": summary["economic_backtest"]["edge_0.02"],
            "edge_0.05": summary["economic_backtest"]["edge_0.05"],
            "elapsed_seconds": summary["elapsed_seconds"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
