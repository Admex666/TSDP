"""Approximate In-Play Betting Backtest: Phase-Index Model vs. Simulated Live Bookmaker.

Evaluates whether our strictly zero-leakage ``Állás + Élő Fázis-indexek`` model
generates positive out-of-sample betting value against a simulated live bookmaker
that prices off scoreboard state + live 3-dart average (``Állás + Élő PPR``) with
a 6% overround (``margin = 1.06``).

Key safeguards against leakage and dependence:
- All predictions use 5-fold ``GroupKFold(groups=mi)`` so no match is split
  between training and out-of-fold validation.
- At most 1 bet per match (``mi``): for each strategy and edge threshold, we take
  the earliest leg snapshot ``k`` where ``edge >= threshold`` so all bets are
  statistically independent across matches.
"""

from __future__ import annotations

import json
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
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from features.phase_clustering import FULL_PROCESSED_DIR, _PALETTE, _setup_plot_style
from features.player_profiles import _parse_match_datetime
from models.calibrate_and_bet import evaluate_betting_strategy
from models.inplay_tracking import (
    COMEBACK_LEGS,
    MATCH_LEGS,
    PHASE_PRIOR_WEIGHTS,
    PPR_PRIOR_VISITS,
    build_match_leg_snapshots,
    build_prematch_phase_timeline,
    extract_prematch_priors,
    score_turns_szeles,
)

FIGURES_DIR: Path = PROJECT_ROOT / "reports" / "figures"
SUMMARY_PATH: Path = config.PROCESSED_DATA_DIR / "inplay_backtest_summary.json"

BOOKIE_MARGIN: float = 1.06
MIN_ODDS: float = 1.01
EDGE_THRESHOLDS: tuple[float, ...] = (0.02, 0.03, 0.05)

BOOKIE_FEATURES: tuple[str, ...] = (
    "leg_diff",
    "abs_leg_diff",
    "legs_played",
    "live_match_ppr_diff",
)
PHASE_FEATURES: tuple[str, ...] = (
    "leg_diff",
    "abs_leg_diff",
    "legs_played",
    "live_tomegeles_diff",
    "live_setup_diff",
    "live_kiszallo_diff",
    "live_befejezes_diff",
)

SEGMENTS: tuple[dict[str, Any], ...] = (
    {
        "key": "overall",
        "label": "Teljes mezőny",
        "pdc_only": False,
        "comeback_only": False,
    },
    {
        "key": "pdc",
        "label": "PDC Profi",
        "pdc_only": True,
        "comeback_only": False,
    },
    {
        "key": "comeback",
        "label": "Balszerencsés tömegelő",
        "pdc_only": False,
        "comeback_only": True,
    },
    {
        "key": "pdc_comeback",
        "label": "PDC Balszerencsés tömegelő",
        "pdc_only": True,
        "comeback_only": True,
    },
)


def compute_overround_odds(
    p_fair: np.ndarray | float,
    margin: float = BOOKIE_MARGIN,
    min_odds: float = MIN_ODDS,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Convert fair home win probability into decimal odds with multiplicative overround."""
    if margin <= 0.0:
        raise ValueError(f"margin must be > 0, got {margin}")
    p_clip = np.clip(p_fair, 1e-6, 1.0 - 1e-6)
    home_odds = np.maximum(min_odds, 1.0 / (p_clip * margin))
    away_odds = np.maximum(min_odds, 1.0 / ((1.0 - p_clip) * margin))
    if np.ndim(p_fair) == 0:
        return float(home_odds), float(away_odds)
    return home_odds, away_odds


def attach_match_chronology(
    match_snapshots: dict[int, pd.DataFrame],
    matches_df: pd.DataFrame,
) -> dict[int, pd.DataFrame]:
    """Attach ``match_timestamp`` and ``match_date`` to each snapshot DataFrame."""
    chrono_rows: list[dict[str, Any]] = []
    for row in matches_df.itertuples(index=False):
        mi = str(row.mi)
        start_d = getattr(row, "match_start_date", None)
        ts, date_str = _parse_match_datetime(mi, start_d, None)
        chrono_rows.append(
            {
                "mi": mi,
                "match_timestamp": float(ts.timestamp()) if ts is not None else 0.0,
                "match_date": date_str,
            }
        )
    chrono_df = pd.DataFrame(chrono_rows).drop_duplicates(subset=["mi"], keep="first")

    out: dict[int, pd.DataFrame] = {}
    for k, df_k in match_snapshots.items():
        merged = df_k.copy()
        if "match_timestamp" not in merged.columns or "match_date" not in merged.columns:
            drop_cols = [c for c in ("match_timestamp", "match_date") if c in merged.columns]
            if drop_cols:
                merged = merged.drop(columns=drop_cols)
            merged = merged.merge(chrono_df, on="mi", how="left")
        out[k] = merged
    return out


def _fit_oof_logistic(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
) -> np.ndarray:
    """Compute strictly out-of-fold probabilities using GroupKFold + StandardScaler."""
    n_groups = int(len(np.unique(groups)))
    splits = min(n_splits, n_groups)
    gkf = GroupKFold(n_splits=splits)
    oof_probs = np.zeros(len(y), dtype=np.float64)

    for tr_idx, va_idx in gkf.split(X, y, groups=groups):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_idx])
        X_va = scaler.transform(X[va_idx])
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(X_tr, y[tr_idx])
        oof_probs[va_idx] = clf.predict_proba(X_va)[:, 1]
    return oof_probs


def generate_oof_inplay_predictions(
    match_snapshots: dict[int, pd.DataFrame],
    n_splits: int = 5,
    margin: float = BOOKIE_MARGIN,
    comeback_legs: tuple[int, ...] = COMEBACK_LEGS,
) -> pd.DataFrame:
    """Generate out-of-fold bookmaker and phase-model probabilities across legs k=1..8."""
    req_cols = sorted(set(BOOKIE_FEATURES) | set(PHASE_FEATURES) | {"home_win", "mi"})
    frames: list[pd.DataFrame] = []

    for k in sorted(match_snapshots.keys()):
        df_k = match_snapshots[k]
        valid = df_k.dropna(subset=req_cols).reset_index(drop=True)
        if len(valid) < 10 or valid["mi"].nunique() < 2 or valid["home_win"].nunique() < 2:
            continue

        y = valid["home_win"].to_numpy(dtype=int)
        groups = valid["mi"].to_numpy()
        X_bookie = valid[list(BOOKIE_FEATURES)].to_numpy(dtype=np.float64)
        X_phase = valid[list(PHASE_FEATURES)].to_numpy(dtype=np.float64)

        p_bookie_fair = _fit_oof_logistic(X_bookie, y, groups, n_splits=n_splits)
        p_phase_model = _fit_oof_logistic(X_phase, y, groups, n_splits=n_splits)
        home_odds, away_odds = compute_overround_odds(p_bookie_fair, margin=margin)

        out_k = valid.copy()
        out_k["p_bookie_fair"] = p_bookie_fair
        out_k["p_phase_model"] = p_phase_model
        out_k["home_odds"] = home_odds
        out_k["away_odds"] = away_odds

        edge_home = p_phase_model - (1.0 / home_odds)
        edge_away = (1.0 - p_phase_model) - (1.0 / away_odds)
        out_k["edge_home"] = edge_home
        out_k["edge_away"] = edge_away
        out_k["best_side"] = np.where(edge_home >= edge_away, "home", "away")
        out_k["best_edge"] = np.maximum(edge_home, edge_away)

        # Comeback detector ("Balszerencsés tömegelő") candidate flag
        home_trailing = out_k["leg_diff"] < 0.0
        trailing_side = np.where(home_trailing, "home", "away")
        sign = np.where(home_trailing, 1.0, -1.0)
        tom_setup_adv = 0.5 * sign * (
            out_k["live_tomegeles_diff"] + out_k["live_setup_diff"]
        )
        out_k["trailing_tom_setup_adv"] = tom_setup_adv
        out_k["is_comeback_candidate"] = (
            out_k["legs_played"].isin([float(c) for c in comeback_legs])
            & out_k["abs_leg_diff"].isin([1.0, 2.0])
            & (tom_setup_adv > 0.0)
            & (out_k["best_side"] == trailing_side)
        )
        frames.append(out_k)

    if not frames:
        return pd.DataFrame()

    pooled = pd.concat(frames, ignore_index=True)
    sort_cols = [c for c in ("match_timestamp", "mi", "legs_played") if c in pooled.columns]
    if sort_cols:
        pooled = pooled.sort_values(sort_cols, ascending=True).reset_index(drop=True)
    return pooled


def deduplicate_match_bets(
    oof_df: pd.DataFrame,
    edge_threshold: float,
    pdc_only: bool = False,
    comeback_only: bool = False,
) -> pd.DataFrame:
    """Select at most 1 bet per match (earliest leg k where edge >= edge_threshold)."""
    if oof_df.empty:
        return oof_df.copy()

    mask = oof_df["best_edge"] >= float(edge_threshold)
    if pdc_only:
        mask = mask & oof_df["is_pdc"].astype(bool)
    if comeback_only:
        mask = mask & oof_df["is_comeback_candidate"].astype(bool)

    filtered = oof_df[mask].copy()
    if filtered.empty:
        return filtered

    # Take the earliest leg k per match mi
    filtered = filtered.sort_values(["mi", "legs_played"], ascending=[True, True])
    dedup = filtered.drop_duplicates(subset=["mi"], keep="first").copy()

    # Re-sort chronologically for cumulative profit curve
    chrono_cols = [c for c in ("match_timestamp", "mi") if c in dedup.columns]
    if chrono_cols:
        dedup = dedup.sort_values(chrono_cols, ascending=True).reset_index(drop=True)
    return dedup


def evaluate_segment_strategy(
    oof_df: pd.DataFrame,
    edge_threshold: float,
    pdc_only: bool = False,
    comeback_only: bool = False,
    kelly_fraction: float = 0.25,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate de-duplicated match-level betting strategy for a segment and threshold."""
    dedup_df = deduplicate_match_bets(
        oof_df,
        edge_threshold=edge_threshold,
        pdc_only=pdc_only,
        comeback_only=comeback_only,
    )
    summary, bets_df = evaluate_betting_strategy(
        dedup_df,
        edge_threshold=edge_threshold,
        prob_col="p_phase_model",
        kelly_fraction=kelly_fraction,
    )
    avg_odds = float(bets_df["odds"].mean()) if not bets_df.empty else 0.0
    result = {
        "edge_threshold": float(edge_threshold),
        "n_bets": int(summary["n_bets"]),
        "wins": int(summary["wins"]),
        "win_rate": round(float(summary["win_rate"]), 4),
        "avg_odds": round(avg_odds, 4),
        "total_profit": round(float(summary["total_profit"]), 2),
        "roi_pct": round(float(summary["roi_pct"]), 2),
        "z_score": round(float(summary["z_score"]), 2),
        "kelly_roi_pct": round(float(summary["kelly_roi_pct"]), 2),
    }
    return result, bets_df


def plot_roi_curves(
    curves: list[tuple[str, str, dict[str, Any], pd.DataFrame]],
    out_path: Path,
) -> Path:
    """Plot cumulative flat-stake profit curves for key in-play strategies (180 dpi)."""
    _setup_plot_style()
    fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=180)
    ax.axhline(0.0, color=_PALETTE["slate"], linestyle="--", linewidth=1.1, label="Nullszaldó (0 egység)")

    for label, color, summary, bets_df in curves:
        if bets_df.empty:
            continue
        x = np.arange(1, len(bets_df) + 1)
        full_label = (
            f"{label} — n={summary['n_bets']:,}, "
            f"ROI={summary['roi_pct']:+.2f}%, Z={summary['z_score']:+.2f}"
        )
        ax.plot(x, bets_df["cum_flat_profit"], color=color, linewidth=2.1, label=full_label)

    ax.set_title(
        "Élő fázis-modell kumulatív profitgörbék (szimulált 6%-os bukmékeri árrés ellen)",
        fontsize=12.0,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Időrendi meccsek sorszáma (#, legfeljebb 1 fogadás / meccs)", fontsize=10)
    ax.set_ylabel("Kumulatív flat-stake profit (egység)", fontsize=10)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=1,
        frameon=True,
        fontsize=9.2,
    )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_edge_buckets(
    strategies_summary: dict[str, dict[str, Any]],
    out_path: Path,
    thresholds: tuple[float, ...] = EDGE_THRESHOLDS,
) -> Path:
    """Plot grouped bar chart of ROI (%) and Z-score across edge thresholds (180 dpi)."""
    _setup_plot_style()
    fig, (ax_roi, ax_z) = plt.subplots(1, 2, figsize=(12.0, 5.2), dpi=180)

    segments_to_plot = (
        ("overall", "Teljes mezőny", _PALETTE["navy"]),
        ("pdc", "PDC Profi", _PALETTE["teal"]),
        ("comeback", "Balszerencsés tömegelő", _PALETTE["amber"]),
    )

    x = np.arange(len(thresholds))
    width = 0.25
    threshold_labels = [f"+{int(round(t * 100))}% előny" for t in thresholds]

    for idx, (seg_key, seg_label, color) in enumerate(segments_to_plot):
        offset = (idx - 1) * width
        rois = [strategies_summary[seg_key][f"{t:.2f}"]["roi_pct"] for t in thresholds]
        z_scores = [strategies_summary[seg_key][f"{t:.2f}"]["z_score"] for t in thresholds]

        bars_roi = ax_roi.bar(x + offset, rois, width=width, label=seg_label, color=color, alpha=0.9)
        bars_z = ax_z.bar(x + offset, z_scores, width=width, label=seg_label, color=color, alpha=0.9)

        for bar, val in zip(bars_roi, rois):
            va = "bottom" if val >= 0 else "top"
            dy = 0.25 if val >= 0 else -0.25
            ax_roi.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + dy,
                f"{val:+.1f}%",
                ha="center",
                va=va,
                fontsize=7.8,
            )
        for bar, val in zip(bars_z, z_scores):
            va = "bottom" if val >= 0 else "top"
            dy = 0.12 if val >= 0 else -0.12
            ax_z.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + dy,
                f"{val:+.2f}",
                ha="center",
                va=va,
                fontsize=7.8,
            )

    ax_roi.axhline(0.0, color=_PALETTE["slate"], linestyle="--", linewidth=1.0)
    ax_roi.set_title("Flat-stake megtérülés (ROI %)", fontsize=11)
    ax_roi.set_xticks(x)
    ax_roi.set_xticklabels(threshold_labels)
    ax_roi.set_ylabel("ROI (%)")

    ax_z.axhline(0.0, color=_PALETTE["slate"], linestyle="--", linewidth=1.0)
    ax_z.axhline(1.96, color=_PALETTE["coral"], linestyle=":", linewidth=1.0, label="p < 0.05 küszöb (Z=1.96)")
    ax_z.set_title("Statisztikai szignifikancia (Z-score)", fontsize=11)
    ax_z.set_xticks(x)
    ax_z.set_xticklabels(threshold_labels)
    ax_z.set_ylabel("Z-score")

    handles, labels = ax_z.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=4,
        frameon=True,
        fontsize=9.0,
    )
    fig.suptitle(
        "Élő fázis-modell teljesítménye előny-küszöbök szerint (meccsenként max. 1 fogadás)",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )

    fig.tight_layout(rect=[0, 0.06, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_inplay_backtest_pipeline(
    processed_dir: Path = FULL_PROCESSED_DIR,
    db_path: Path | str | None = config.FULL_DB_PATH,
    summary_path: Path = SUMMARY_PATH,
    figures_dir: Path = FIGURES_DIR,
    margin: float = BOOKIE_MARGIN,
    thresholds: tuple[float, ...] = EDGE_THRESHOLDS,
) -> dict[str, Any]:
    """Run the full approximate in-play betting backtest, save JSON and 2 charts."""
    t0 = time.perf_counter()
    matches_df = pd.read_parquet(processed_dir / "matches.parquet")
    legs_df = pd.read_parquet(processed_dir / "legs.parquet")
    turns_df = pd.read_parquet(processed_dir / "turns.parquet")

    timeline = build_prematch_phase_timeline(
        db_path=db_path or config.FULL_DB_PATH,
        processed_dir=processed_dir,
    )
    prematch_df = extract_prematch_priors(matches_df, timeline, db_path=db_path)
    played_turns, _ = score_turns_szeles(turns_df)

    match_snapshots = build_match_leg_snapshots(
        played_turns,
        legs_df,
        matches_df,
        prematch_df,
        legs_range=MATCH_LEGS,
        phase_weights=PHASE_PRIOR_WEIGHTS,
        ppr_prior_visits=PPR_PRIOR_VISITS,
    )
    match_snapshots = attach_match_chronology(match_snapshots, matches_df)

    oof_df = generate_oof_inplay_predictions(match_snapshots, n_splits=5, margin=margin)

    strategies_summary: dict[str, dict[str, Any]] = {}
    bets_cache: dict[tuple[str, str], tuple[dict[str, Any], pd.DataFrame]] = {}

    for seg in SEGMENTS:
        seg_key = seg["key"]
        strategies_summary[seg_key] = {}
        for thr in thresholds:
            thr_key = f"{thr:.2f}"
            res, bets_df = evaluate_segment_strategy(
                oof_df,
                edge_threshold=thr,
                pdc_only=seg["pdc_only"],
                comeback_only=seg["comeback_only"],
                kelly_fraction=0.25,
            )
            strategies_summary[seg_key][thr_key] = res
            bets_cache[(seg_key, thr_key)] = (res, bets_df)

    roi_curves_spec = [
        (
            "Teljes mezőny (+3% előny)",
            _PALETTE["navy"],
            *bets_cache[("overall", "0.03")],
        ),
        (
            "PDC Profi (+3% előny)",
            _PALETTE["teal"],
            *bets_cache[("pdc", "0.03")],
        ),
        (
            "Balszerencsés tömegelő (+2% előny)",
            _PALETTE["amber"],
            *bets_cache[("comeback", "0.02")],
        ),
    ]
    roi_fig_path = plot_roi_curves(
        roi_curves_spec,
        figures_dir / "inplay_backtest_roi_curves.png",
    )
    buckets_fig_path = plot_edge_buckets(
        strategies_summary,
        figures_dir / "inplay_backtest_edge_buckets.png",
        thresholds=thresholds,
    )

    elapsed = round(time.perf_counter() - t0, 2)
    summary: dict[str, Any] = {
        "metadata": {
            "n_matches_total": int(len(matches_df)),
            "n_snapshots_oof": int(len(oof_df)),
            "n_unique_matches_oof": int(oof_df["mi"].nunique()) if not oof_df.empty else 0,
            "legs_range": list(MATCH_LEGS),
            "comeback_legs": list(COMEBACK_LEGS),
            "bookmaker_model": list(BOOKIE_FEATURES),
            "phase_model": list(PHASE_FEATURES),
            "bookmaker_margin": margin,
            "kelly_fraction": 0.25,
            "cv_scheme": "5-fold GroupKFold(groups=mi) per leg k",
            "deduplication": "At most 1 bet per match mi (earliest leg k with edge >= threshold)",
            "runtime_seconds": elapsed,
            "figures": {
                "roi_curves": str(roi_fig_path),
                "edge_buckets": str(buckets_fig_path),
            },
        },
        "strategies": strategies_summary,
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    """CLI entrypoint for approximate in-play betting backtest."""
    summary = run_inplay_backtest_pipeline()
    meta = summary["metadata"]
    print(
        f"[inplay_backtest] Done in {meta['runtime_seconds']}s | "
        f"snapshots={meta['n_snapshots_oof']:,}, unique_matches={meta['n_unique_matches_oof']:,}"
    )
    for seg in SEGMENTS:
        seg_key = seg["key"]
        print(f"  Segment: {seg['label']} ({seg_key})")
        for thr_key, res in summary["strategies"][seg_key].items():
            print(
                f"    edge>={thr_key}: n={res['n_bets']}, wins={res['wins']} "
                f"({res['win_rate']*100:.1f}%), avg_odds={res['avg_odds']:.3f}, "
                f"profit={res['total_profit']:+.2f}u, ROI={res['roi_pct']:+.2f}%, "
                f"Z={res['z_score']:+.2f}, Kelly25_ROI={res['kelly_roi_pct']:+.2f}%"
            )


if __name__ == "__main__":
    main()
