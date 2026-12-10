"""Full-Dataset Pre-Match Pipeline, TV Major Cross-Domain Bridge & Walk-Forward Backtest.

Connects:
- `features.player_profiles.build_prematch_dataset` (strictly chronological DartConnect profiles)
- `scrapers.oddsportal_darts` (OddsPortal name normalization & matching rules)
- `models.leg_simulator.simulate_match` (Monte Carlo 501 leg/set simulation)
- `models.calibrate_and_bet` (overround removal, L2 Walk-Forward calibration, betting & bins)

Zero future leakage: for every OddsPortal match at `match_date`, each player's profile
is retrieved strictly BEFORE `match_date` (`dc_match_date < odds_match_date`).
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from datetime import datetime
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from features.player_profiles import PlayerProfile, build_prematch_dataset
from models.calibrate_and_bet import (
    compute_calibration_bins,
    evaluate_betting_strategy,
    remove_overround,
    run_walk_forward_calibration,
    safe_logit,
)
from models.leg_simulator import simulate_match
from scrapers.oddsportal_darts import normalize_oddsportal_name

FIGURES_DIR: Path = PROJECT_ROOT / "reports" / "figures"
SUMMARY_PATH: Path = config.PROCESSED_DATA_DIR / "backtest_full_summary.json"

_SET_FORMAT_PREFIXES: tuple[str, ...] = (
    "pdc-world-championship",
    "wdf-world-championship",
    "world-grand-prix",
)


class ProfileTimeline:
    """Chronological index of strictly pre-match PlayerProfiles per DartConnect player_key."""

    def __init__(
        self,
        prematch_df: pd.DataFrame,
        latest_profiles: dict[str, PlayerProfile],
    ) -> None:
        self._dates: dict[str, list[str]] = defaultdict(list)
        self._profiles: dict[str, list[PlayerProfile]] = defaultdict(list)
        self._latest: dict[str, PlayerProfile] = latest_profiles

        # prematch_df is expected in chronological order; sort defensively if needed.
        ordered = prematch_df.sort_values(
            by=["match_date", "mi"], ascending=[True, True]
        )
        for row in ordered.itertuples(index=False):
            mdate = str(row.match_date)
            self._dates[row.home_key].append(mdate)
            self._profiles[row.home_key].append(row.home_profile)
            self._dates[row.away_key].append(mdate)
            self._profiles[row.away_key].append(row.away_profile)

        self._dc_keys: list[str] = sorted(latest_profiles.keys())
        self._by_surname_initial: dict[tuple[str, str | None], list[str]] = defaultdict(list)
        self._by_surname: dict[str, list[str]] = defaultdict(list)
        for dk in self._dc_keys:
            parts = dk.split()
            if not parts:
                continue
            self._by_surname[dk].append(dk)
            # Also index by suffix tokens for multi-word surnames like "van gerwen"
            first_initial = dk[0]
            for i in range(1, len(parts)):
                surname_part = " ".join(parts[i:])
                self._by_surname[surname_part].append(dk)
                self._by_surname_initial[(surname_part, first_initial)].append(dk)

    @property
    def player_keys(self) -> list[str]:
        return self._dc_keys

    def resolve_oddsportal_player(self, op_name: str) -> str | None:
        """Resolve an OddsPortal player name (e.g. 'Littler L.') to a unique DartConnect key."""
        surname, initial = normalize_oddsportal_name(op_name)
        if not surname:
            return None

        # Exact surname-only match in DartConnect (e.g. "littler", "van gerwen")
        candidates: list[str] = []
        if surname in self._latest:
            candidates.append(surname)

        if initial is not None:
            for dk in self._by_surname_initial.get((surname, initial), ()):
                if dk not in candidates:
                    candidates.append(dk)
        else:
            for dk in self._by_surname.get(surname, ()):
                if dk not in candidates:
                    candidates.append(dk)

        if len(candidates) == 1:
            return candidates[0]
        return None

    def get_profile_before(self, player_key: str, match_date: str) -> PlayerProfile | None:
        """Return the latest PlayerProfile strictly BEFORE `match_date` (`dc_date < match_date`).

        Because `prematch_df` stores the profile *before* each match `i`, the profile stored
        at the first match `i` with `dc_date >= match_date` is the exact state built from
        all DartConnect matches strictly before `match_date`. If all matches of `player_key`
        occurred strictly before `match_date`, returns `latest_profiles[player_key]`.
        """
        dates = self._dates.get(player_key)
        if not dates:
            return None
        idx = bisect_left(dates, match_date)
        if idx < len(dates):
            return self._profiles[player_key][idx]
        return self._latest.get(player_key)


def infer_match_format(tournament_slug: str, home_score: int, away_score: int) -> tuple[str, int]:
    """Infer simulator format_type and target from OddsPortal slug and final score."""
    slug_l = (tournament_slug or "").lower()
    format_type = (
        "best_of_sets"
        if any(slug_l.startswith(prefix) for prefix in _SET_FORMAT_PREFIXES)
        else "first_to_legs"
    )
    target = max(int(home_score), int(away_score), 1)
    return format_type, target


def classify_tournament_group(tournament_slug: str) -> str:
    """Group OddsPortal tournaments into UK Open, WDF, or PDC TV Majors."""
    slug_l = (tournament_slug or "").lower()
    if slug_l.startswith("uk-open"):
        return "UK Open"
    if slug_l.startswith("wdf-"):
        return "WDF"
    return "PDC TV Majors"


def build_full_matched_dataset(
    db_path: Path | str = config.FULL_DB_PATH,
    n_legs_sim: int = 3_000,
    n_matches_mc: int = 8_000,
    seed: int = 42,
    warm_threshold: int = 10,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build strictly chronological matched OddsPortal + pre-match simulation dataset."""
    prematch_df, latest_profiles = build_prematch_dataset(db_path=db_path)
    timeline = ProfileTimeline(prematch_df=prematch_df, latest_profiles=latest_profiles)

    with sqlite3.connect(Path(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        odds_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, tournament_slug, match_date, stage,
                       home_player, away_player, home_score, away_score,
                       home_odds, away_odds
                FROM odds
                ORDER BY match_date ASC, id ASC
                """
            ).fetchall()
        ]

    counts = {
        "n_odds_total": len(odds_rows),
        "n_invalid_score_or_date": 0,
        "n_player_unmatched": 0,
        "n_zero_prior_excluded": 0,
        "n_matched_to_profiles": 0,
        "n_warm_matches": 0,
        "n_cold_matches": 0,
    }

    records: list[dict[str, Any]] = []
    for idx, row in enumerate(odds_rows):
        mdate = row.get("match_date")
        h_score = row.get("home_score")
        a_score = row.get("away_score")
        h_odds = row.get("home_odds")
        a_odds = row.get("away_odds")

        if (
            not mdate
            or h_score is None
            or a_score is None
            or int(h_score) == int(a_score)
            or h_odds is None
            or a_odds is None
            or float(h_odds) <= 1.0
            or float(a_odds) <= 1.0
        ):
            counts["n_invalid_score_or_date"] += 1
            continue

        home_key = timeline.resolve_oddsportal_player(row["home_player"])
        away_key = timeline.resolve_oddsportal_player(row["away_player"])
        if not home_key or not away_key:
            counts["n_player_unmatched"] += 1
            continue

        home_prof = timeline.get_profile_before(home_key, str(mdate))
        away_prof = timeline.get_profile_before(away_key, str(mdate))
        if home_prof is None or away_prof is None:
            counts["n_zero_prior_excluded"] += 1
            continue

        min_prior = min(home_prof.matches_played, away_prof.matches_played)
        if min_prior < 1:
            counts["n_zero_prior_excluded"] += 1
            continue

        is_warm = min_prior >= warm_threshold
        counts["n_matched_to_profiles"] += 1
        if is_warm:
            counts["n_warm_matches"] += 1
        else:
            counts["n_cold_matches"] += 1

        slug = str(row["tournament_slug"])
        fmt, target = infer_match_format(slug, int(h_score), int(a_score))
        sim_res = simulate_match(
            profile_a=home_prof,
            profile_b=away_prof,
            format_type=fmt,
            target=target,
            legs_per_set=3,
            n_legs_sim=n_legs_sim,
            n_matches_mc=n_matches_mc,
            seed=seed + idx,
        )

        p_mkt_home, p_mkt_away = remove_overround(float(h_odds), float(a_odds))
        p_sim_home = float(sim_res["p_home_win"])

        records.append(
            {
                "mi": f"op_{row['id']}",
                "odds_id": int(row["id"]),
                "tournament_slug": slug,
                "tournament_group": classify_tournament_group(slug),
                "match_date": str(mdate),
                "match_timestamp": datetime.strptime(str(mdate), "%Y-%m-%d"),
                "stage": row.get("stage") or "",
                "home_player": str(row["home_player"]),
                "away_player": str(row["away_player"]),
                "home_key": home_key,
                "away_key": away_key,
                "home_score": int(h_score),
                "away_score": int(a_score),
                "home_win": int(int(h_score) > int(a_score)),
                "format_type": fmt,
                "target": target,
                "home_odds": float(h_odds),
                "away_odds": float(a_odds),
                "p_mkt_home": p_mkt_home,
                "p_mkt_away": p_mkt_away,
                "p_sim_home": p_sim_home,
                "p_sim_away": 1.0 - p_sim_home,
                "p_hold_a": float(sim_res["p_hold_a"]),
                "p_hold_b": float(sim_res["p_hold_b"]),
                "home_prior_matches": int(home_prof.matches_played),
                "away_prior_matches": int(away_prof.matches_played),
                "min_prior_matches": int(min_prior),
                "is_warm": bool(is_warm),
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("No matched OddsPortal rows with prior DartConnect profiles found.")

    df = df.sort_values(
        by=["match_timestamp", "tournament_slug", "odds_id"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    df["logit_sim_home"] = safe_logit(df["p_sim_home"].to_numpy(dtype=float))
    df["logit_mkt_home"] = safe_logit(df["p_mkt_home"].to_numpy(dtype=float))
    return df, counts


def _subset_prob_metrics(sub_df: pd.DataFrame) -> dict[str, Any]:
    """Compute probabilistic metrics (LogLoss, Brier, correlation) on a DataFrame slice."""
    if sub_df.empty:
        return {"n": 0}
    y = sub_df["home_win"].to_numpy(dtype=int)
    p_mkt = sub_df["p_mkt_home"].to_numpy(dtype=float)
    p_sim = sub_df["p_sim_home"].to_numpy(dtype=float)
    p_cal = sub_df["p_cal_home"].to_numpy(dtype=float)
    corr = float(sub_df["p_sim_home"].corr(sub_df["p_mkt_home"])) if len(sub_df) > 1 else 0.0
    return {
        "n": int(len(sub_df)),
        "logloss_market": float(log_loss(y, p_mkt, labels=[0, 1])),
        "logloss_raw_sim": float(log_loss(y, p_sim, labels=[0, 1])),
        "logloss_calibrated_oos": float(log_loss(y, p_cal, labels=[0, 1])),
        "brier_market": float(brier_score_loss(y, p_mkt)),
        "brier_raw_sim": float(brier_score_loss(y, p_sim)),
        "brier_calibrated_oos": float(brier_score_loss(y, p_cal)),
        "corr_sim_mkt": corr,
    }


def plot_full_calibration_and_probs(
    oos_df: pd.DataFrame,
    bins_sim: list[dict[str, Any]],
    bins_cal: list[dict[str, Any]],
    bins_mkt: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Generate 180-dpi Hungarian-labeled reliability diagram + Warm/Cold p_sim vs p_mkt scatter."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), dpi=180)

    # Left: Calibration reliability diagram
    ax0 = axes[0]
    ax0.plot(
        [0, 1], [0, 1],
        linestyle="--", color="#444444", linewidth=1.2,
        label="Tökéletes kalibráció (y=x)",
    )
    for label, bins, color, marker in [
        ("Nyers szimulátor", bins_sim, "#e67e22", "o"),
        ("Kalibrált modell (OOS)", bins_cal, "#1f77b4", "s"),
        ("Piac (margin-tisztított)", bins_mkt, "#2ca02c", "^"),
    ]:
        if bins:
            xs = [b["mean_pred"] for b in bins]
            ys = [b["actual_win_rate"] for b in bins]
            ax0.plot(xs, ys, marker=marker, linewidth=1.8, markersize=6, color=color, label=label)

    ax0.set_title(
        "Teljes adatbázis: Kalibrációs diagram (Walk-Forward OOS)",
        fontsize=11,
        fontweight="bold",
    )
    ax0.set_xlabel("Becsült hazai győzelmi valószínűség", fontsize=10)
    ax0.set_ylabel("Tényleges győzelmi arány", fontsize=10)
    ax0.set_xlim(0.0, 1.0)
    ax0.set_ylim(0.0, 1.0)
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="upper left", fontsize=8.5)

    # Right: Scatter p_sim vs p_mkt colored by Warm vs Cold
    ax1 = axes[1]
    cold_mask = ~oos_df["is_warm"]
    warm_mask = oos_df["is_warm"]

    corr_all = float(oos_df["p_sim_home"].corr(oos_df["p_mkt_home"]))
    corr_warm = (
        float(oos_df.loc[warm_mask, "p_sim_home"].corr(oos_df.loc[warm_mask, "p_mkt_home"]))
        if int(warm_mask.sum()) > 1
        else 0.0
    )
    corr_cold = (
        float(oos_df.loc[cold_mask, "p_sim_home"].corr(oos_df.loc[cold_mask, "p_mkt_home"]))
        if int(cold_mask.sum()) > 1
        else 0.0
    )

    ax1.scatter(
        oos_df.loc[cold_mask, "p_mkt_home"],
        oos_df.loc[cold_mask, "p_sim_home"],
        c="#95a5a6",
        alpha=0.45,
        s=20,
        label=f"Cold (<10 meccs, n={int(cold_mask.sum())}, r={corr_cold:.3f})",
    )
    ax1.scatter(
        oos_df.loc[warm_mask, "p_mkt_home"],
        oos_df.loc[warm_mask, "p_sim_home"],
        c="#1f77b4",
        alpha=0.70,
        s=26,
        label=f"Warm (>=10 meccs, n={int(warm_mask.sum())}, r={corr_warm:.3f})",
    )
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#444444", linewidth=1.2, label="y = x")

    ax1.set_title(
        f"Nyers szimulátor vs. Piac — Warm vs. Cold (össz. r = {corr_all:.3f})",
        fontsize=11,
        fontweight="bold",
    )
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


def plot_full_cumulative_roi(
    bets_2pct: pd.DataFrame,
    summary_2pct: dict[str, Any],
    bets_5pct: pd.DataFrame,
    summary_5pct: dict[str, Any],
    output_path: Path,
) -> Path:
    """Generate 180-dpi Hungarian-labeled cumulative flat-stake PnL curve across OOS bets."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=180)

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
        "Teljes adatbázis: Kumulatív flat-stake profit (Walk-Forward OOS fogadások)",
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


def run_full_backtest(
    db_path: Path | str = config.FULL_DB_PATH,
    min_train_size: int = 150,
    step_size: int = 50,
    n_legs_sim: int = 3_000,
    n_matches_mc: int = 8_000,
    summary_path: Path = SUMMARY_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Execute full-dataset bridge, simulation, Walk-Forward calibration, and reporting."""
    t0 = time.perf_counter()

    df, counts = build_full_matched_dataset(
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
    oos_sim_only_df, _ = run_walk_forward_calibration(
        df,
        feature_cols=["logit_sim_home"],
        min_train_size=min_train_size,
        step_size=step_size,
        c_reg=1.0,
    )

    overall_metrics = _subset_prob_metrics(oos_df)
    y_oos = oos_df["home_win"].to_numpy(dtype=int)
    p_sim_oos = oos_df["p_sim_home"].to_numpy(dtype=float)
    p_cal_oos = oos_df["p_cal_home"].to_numpy(dtype=float)
    p_mkt_oos = oos_df["p_mkt_home"].to_numpy(dtype=float)
    logloss_sim_only_cal = float(
        log_loss(y_oos, oos_sim_only_df["p_cal_home"].to_numpy(dtype=float), labels=[0, 1])
    )

    # Warm vs. Cold breakdown on OOS
    warm_oos = oos_df[oos_df["is_warm"]]
    cold_oos = oos_df[~oos_df["is_warm"]]
    warm_vs_cold = {
        "warm_ge10": _subset_prob_metrics(warm_oos),
        "cold_lt10": _subset_prob_metrics(cold_oos),
    }

    # By-tournament-group breakdown on OOS
    by_tournament_group: dict[str, Any] = {}
    for grp in ("UK Open", "PDC TV Majors", "WDF"):
        sub = oos_df[oos_df["tournament_group"] == grp]
        grp_metrics = _subset_prob_metrics(sub)
        if not sub.empty:
            b2, _ = evaluate_betting_strategy(sub, edge_threshold=0.02, prob_col="p_cal_home")
            b5, _ = evaluate_betting_strategy(sub, edge_threshold=0.05, prob_col="p_cal_home")
            grp_metrics["edge_0.02"] = b2
            grp_metrics["edge_0.05"] = b5
        by_tournament_group[grp] = grp_metrics

    # Economic backtest: overall & Warm
    bet_2pct, bets_2pct_df = evaluate_betting_strategy(
        oos_df, edge_threshold=0.02, prob_col="p_cal_home", kelly_fraction=0.25
    )
    bet_5pct, bets_5pct_df = evaluate_betting_strategy(
        oos_df, edge_threshold=0.05, prob_col="p_cal_home", kelly_fraction=0.25
    )
    bet_2pct_warm, _ = evaluate_betting_strategy(
        warm_oos, edge_threshold=0.02, prob_col="p_cal_home", kelly_fraction=0.25
    )
    bet_5pct_warm, _ = evaluate_betting_strategy(
        warm_oos, edge_threshold=0.05, prob_col="p_cal_home", kelly_fraction=0.25
    )

    bins_sim = compute_calibration_bins(y_oos, p_sim_oos, n_bins=8)
    bins_cal = compute_calibration_bins(y_oos, p_cal_oos, n_bins=8)
    bins_mkt = compute_calibration_bins(y_oos, p_mkt_oos, n_bins=8)

    # Top-5 largest discrepancies
    oos_diff = oos_df.copy()
    oos_diff["abs_diff"] = (oos_diff["p_sim_home"] - oos_diff["p_mkt_home"]).abs()
    top5_df = oos_diff.sort_values("abs_diff", ascending=False).head(5)
    top5_discrepancies = [
        {
            "mi": str(r["mi"]),
            "tournament_slug": str(r["tournament_slug"]),
            "match_date": str(r["match_date"]),
            "home_player": str(r["home_player"]),
            "away_player": str(r["away_player"]),
            "home_score": int(r["home_score"]),
            "away_score": int(r["away_score"]),
            "home_win": int(r["home_win"]),
            "home_odds": float(r["home_odds"]),
            "away_odds": float(r["away_odds"]),
            "p_mkt_home": float(r["p_mkt_home"]),
            "p_sim_home": float(r["p_sim_home"]),
            "p_cal_home": float(r["p_cal_home"]),
            "abs_diff": float(r["abs_diff"]),
            "min_prior_matches": int(r["min_prior_matches"]),
            "is_warm": bool(r["is_warm"]),
        }
        for _, r in top5_df.iterrows()
    ]

    fig1_path = plot_full_calibration_and_probs(
        oos_df,
        bins_sim=bins_sim,
        bins_cal=bins_cal,
        bins_mkt=bins_mkt,
        output_path=figures_dir / "full_backtest_calibration_and_probs.png",
    )
    fig2_path = plot_full_cumulative_roi(
        bets_2pct_df,
        bet_2pct,
        bets_5pct_df,
        bet_5pct,
        output_path=figures_dir / "full_backtest_cumulative_roi.png",
    )

    elapsed_sec = round(time.perf_counter() - t0, 2)
    summary: dict[str, Any] = {
        "n_odds_total": counts["n_odds_total"],
        "n_invalid_score_or_date": counts["n_invalid_score_or_date"],
        "n_player_unmatched": counts["n_player_unmatched"],
        "n_zero_prior_excluded": counts["n_zero_prior_excluded"],
        "n_matched_to_profiles": counts["n_matched_to_profiles"],
        "n_warm_matches": counts["n_warm_matches"],
        "n_cold_matches": counts["n_cold_matches"],
        "n_walkforward_oos": int(len(oos_df)),
        "min_train_size": min_train_size,
        "step_size": step_size,
        "logloss_market": overall_metrics["logloss_market"],
        "logloss_raw_sim": overall_metrics["logloss_raw_sim"],
        "logloss_calibrated_oos": overall_metrics["logloss_calibrated_oos"],
        "logloss_sim_only_calibrated_oos": logloss_sim_only_cal,
        "brier_market": overall_metrics["brier_market"],
        "brier_raw_sim": overall_metrics["brier_raw_sim"],
        "brier_calibrated_oos": overall_metrics["brier_calibrated_oos"],
        "corr_sim_mkt": overall_metrics["corr_sim_mkt"],
        "warm_vs_cold_oos": warm_vs_cold,
        "by_tournament_group_oos": by_tournament_group,
        "economic_backtest": {
            "overall": {
                "edge_0.02": bet_2pct,
                "edge_0.05": bet_5pct,
            },
            "warm_ge10": {
                "edge_0.02": bet_2pct_warm,
                "edge_0.05": bet_5pct_warm,
            },
        },
        "calibration_bins": {
            "raw_sim": bins_sim,
            "calibrated_oos": bins_cal,
            "market": bins_mkt,
        },
        "top5_discrepancies": top5_discrepancies,
        "n_walkforward_folds": len(fold_metadata),
        "figures": [str(fig1_path), str(fig2_path)],
        "elapsed_seconds": elapsed_sec,
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    summary = run_full_backtest()
    print(
        json.dumps(
            {
                "n_odds_total": summary["n_odds_total"],
                "n_matched_to_profiles": summary["n_matched_to_profiles"],
                "n_warm_matches": summary["n_warm_matches"],
                "n_cold_matches": summary["n_cold_matches"],
                "n_walkforward_oos": summary["n_walkforward_oos"],
                "logloss_market": round(summary["logloss_market"], 4),
                "logloss_raw_sim": round(summary["logloss_raw_sim"], 4),
                "logloss_calibrated_oos": round(summary["logloss_calibrated_oos"], 4),
                "brier_market": round(summary["brier_market"], 4),
                "brier_raw_sim": round(summary["brier_raw_sim"], 4),
                "brier_calibrated_oos": round(summary["brier_calibrated_oos"], 4),
                "corr_sim_mkt": round(summary["corr_sim_mkt"], 4),
                "warm_vs_cold_oos": summary["warm_vs_cold_oos"],
                "economic_backtest": summary["economic_backtest"],
                "elapsed_seconds": summary["elapsed_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
