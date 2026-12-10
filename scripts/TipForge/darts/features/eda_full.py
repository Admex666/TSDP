"""Full-Dataset Phase 1: Exploratory Data Analysis (EDA) and Processed Parquet Export.

Exports normalized tables from ``data/raw/dartconnect_full.db`` to
``data/processed/full/*.parquet``, computes comprehensive Phase 1 EDA statistics
into ``data/processed/eda_full_summary.json``, and generates 4 high-resolution
(180 dpi) Hungarian-labeled figures in ``reports/figures/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import FULL_DB_PATH, PROCESSED_DATA_DIR, ensure_directories
from features.eda_pilot import (
    FIGURES_DIR,
    _setup_plot_style,
    compute_checkout_efficiency,
    compute_scoring_distribution,
    enrich_turns_with_prev_score,
    load_and_export_parquet,
    plot_checkout_zones_and_do,
    plot_turn_score_dist,
)

FULL_PROCESSED_DIR: Path = PROCESSED_DATA_DIR / "full"

STAGE_ORDER_FULL: list[str] = [
    "Floor",
    "Challenge_Other_PDC",
    "TV",
    "WDF_Lakeside",
    "WDF_Other",
]

STAGE_LABELS_HU_FULL: dict[str, str] = {
    "Floor": "Floor\n(Players Champ.)",
    "Challenge_Other_PDC": "Challenge Tour\n/ Egyéb PDC",
    "TV": "TV\n(UK Open)",
    "WDF_Lakeside": "WDF\n(Lakeside)",
    "WDF_Other": "WDF\n(Egyéb)",
}


def classify_tournament_stage(tournament_id: str | None, category: str | None = None) -> str:
    """Classify a DartConnect tournament into Floor, Challenge_Other_PDC, TV, WDF_Lakeside, or WDF_Other."""
    if not tournament_id:
        return "WDF_Other"
    tid = str(tournament_id).lower()
    if tid.startswith("pdcpc"):
        return "Floor"
    if tid.startswith("pdcuko"):
        return "TV"
    if tid.startswith("wdflakeside"):
        return "WDF_Lakeside"
    if tid.startswith("pdcct") or (category is not None and str(category).lower() == "pdc"):
        return "Challenge_Other_PDC"
    return "WDF_Other"


def extract_tournament_years(tournaments_df: pd.DataFrame, matches_df: pd.DataFrame) -> pd.Series:
    """Extract tournament year from start_date, falling back to competition_title for missing dates."""
    years = tournaments_df["start_date"].astype("string").str.slice(0, 4)
    missing_mask = tournaments_df["start_date"].isna() | ~years.str.match(r"^\d{4}$", na=False)
    if missing_mask.any():
        title_years = (
            matches_df.groupby("tournament_id")["competition_title"]
            .first()
            .astype("string")
            .str.extract(r"(20\d{2})")[0]
        )
        fallback = tournaments_df.loc[missing_mask, "tournament_id"].map(title_years)
        years = years.mask(missing_mask, fallback).fillna("Unknown")
    return years.astype(str)


def compute_full_dataset_counts(
    tournaments_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    legs_df: pd.DataFrame,
    turns_df: pd.DataFrame,
    odds_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute overall, per-stage, and per-year dataset counts."""
    t_cat_map = tournaments_df.set_index("tournament_id")["category"].to_dict()
    t_stages = pd.Series(
        [classify_tournament_stage(tid, cat) for tid, cat in zip(tournaments_df["tournament_id"], tournaments_df["category"])],
        index=tournaments_df.index,
    )
    m_stages = pd.Series(
        [classify_tournament_stage(tid, t_cat_map.get(tid)) for tid in matches_df["tournament_id"]],
        index=matches_df.index,
    )
    match_stage_map = pd.Series(m_stages.values, index=matches_df["mi"])
    leg_stages = legs_df["mi"].map(match_stage_map)
    turn_stages = turns_df["mi"].map(match_stage_map)

    by_stage: dict[str, dict[str, int]] = {}
    for st in STAGE_ORDER_FULL:
        by_stage[st] = {
            "tournaments": int((t_stages == st).sum()),
            "matches": int((m_stages == st).sum()),
            "legs": int((leg_stages == st).sum()),
            "turns": int((turn_stages == st).sum()),
        }

    t_years = extract_tournament_years(tournaments_df, matches_df)
    t_year_map = pd.Series(t_years.values, index=tournaments_df["tournament_id"]).to_dict()
    m_years = matches_df["tournament_id"].map(t_year_map)
    match_year_map = pd.Series(m_years.values, index=matches_df["mi"])
    leg_years = legs_df["mi"].map(match_year_map)
    turn_years = turns_df["mi"].map(match_year_map)

    by_year: dict[str, dict[str, int]] = {}
    for yr in sorted(t_years.unique()):
        by_year[yr] = {
            "tournaments": int((t_years == yr).sum()),
            "matches": int((m_years == yr).sum()),
            "legs": int((leg_years == yr).sum()),
            "turns": int((turn_years == yr).sum()),
        }

    return {
        "total": {
            "tournaments": int(len(tournaments_df)),
            "matches": int(len(matches_df)),
            "legs": int(len(legs_df)),
            "turns": int(len(turns_df)),
            "odds": int(len(odds_df)),
            "odds_tournaments": int(odds_df["tournament_slug"].nunique()),
        },
        "by_stage": by_stage,
        "by_year": by_year,
    }


def compute_full_phold_stats(
    legs_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    tournaments_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute p_hold (starting_opponent_index == winner_index) overall and by stage."""
    t_cat_map = tournaments_df.set_index("tournament_id")["category"].to_dict()
    match_stage_map = pd.Series(
        [classify_tournament_stage(tid, t_cat_map.get(tid)) for tid in matches_df["tournament_id"]],
        index=matches_df["mi"],
    )
    df = legs_df[["mi", "starting_opponent_index", "winner_index"]].copy()
    df["stage"] = df["mi"].map(match_stage_map)
    df["is_hold"] = df["starting_opponent_index"] == df["winner_index"]

    def _summarize(sub: pd.DataFrame) -> dict[str, Any]:
        n = int(len(sub))
        holds = int(sub["is_hold"].sum())
        p_hold = float(holds / n) if n else 0.0
        return {
            "legs": n,
            "holds": holds,
            "breaks": n - holds,
            "p_hold": round(p_hold, 4),
            "p_break": round(1.0 - p_hold, 4),
        }

    return {
        "overall": _summarize(df),
        "by_stage": {st: _summarize(df[df["stage"] == st]) for st in STAGE_ORDER_FULL},
    }


def compute_full_winning_darts_distribution(
    legs_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    tournaments_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute winning leg darts_thrown distribution overall and by stage."""
    t_cat_map = tournaments_df.set_index("tournament_id")["category"].to_dict()
    match_stage_map = pd.Series(
        [classify_tournament_stage(tid, t_cat_map.get(tid)) for tid in matches_df["tournament_id"]],
        index=matches_df["mi"],
    )
    df = legs_df[["mi", "winner_index", "home_darts_thrown", "away_darts_thrown"]].copy()
    df["stage"] = df["mi"].map(match_stage_map)
    df["win_darts"] = np.where(
        df["winner_index"] == 0, df["home_darts_thrown"], df["away_darts_thrown"]
    )
    df = df[df["win_darts"].notna()].copy()
    df["win_darts"] = df["win_darts"].astype(int)

    bucket_order = ["<=12", "13-15", "16-18", "19-21", "22+"]
    df["bucket"] = pd.cut(
        df["win_darts"],
        bins=[-1, 12, 15, 18, 21, 10_000],
        labels=bucket_order,
    )

    def _summarize(sub: pd.DataFrame) -> dict[str, Any]:
        s = sub["win_darts"]
        n = int(len(s))
        b_counts = sub["bucket"].value_counts().reindex(bucket_order, fill_value=0)
        return {
            "legs": n,
            "mean": round(float(s.mean()), 2) if n else 0.0,
            "median": round(float(s.median()), 2) if n else 0.0,
            "std": round(float(s.std(ddof=1)), 2) if n > 1 else 0.0,
            "min": int(s.min()) if n else 0,
            "max": int(s.max()) if n else 0,
            "buckets": {
                b: {
                    "count": int(b_counts[b]),
                    "pct": round(float(b_counts[b] / n * 100.0), 2) if n else 0.0,
                }
                for b in bucket_order
            },
        }

    return {
        "overall": _summarize(df),
        "by_stage": {st: _summarize(df[df["stage"] == st]) for st in STAGE_ORDER_FULL},
    }


def compute_top_players_by_id(
    matches_df: pd.DataFrame,
    legs_df: pd.DataFrame,
    turns_df: pd.DataFrame,
    top_n: int = 15,
) -> list[dict[str, Any]]:
    """Compute consistency metrics for top N players by matches played (grouped by competitor ID)."""
    home_m = matches_df[["mi", "home_id", "home_name", "home_ppr"]].rename(
        columns={"home_id": "player_id", "home_name": "player_name", "home_ppr": "ppr"}
    )
    home_m["side"] = "home"
    home_m["opp_idx"] = 0

    away_m = matches_df[["mi", "away_id", "away_name", "away_ppr"]].rename(
        columns={"away_id": "player_id", "away_name": "player_name", "away_ppr": "ppr"}
    )
    away_m["side"] = "away"
    away_m["opp_idx"] = 1

    player_matches = pd.concat([home_m, away_m], ignore_index=True)
    player_matches = player_matches[player_matches["player_id"].notna()].copy()

    top_ids = (
        player_matches.groupby("player_id")["mi"]
        .count()
        .sort_values(ascending=False)
        .head(top_n)
        .index.tolist()
    )

    pm_top = player_matches[player_matches["player_id"].isin(top_ids)].copy()

    turns_top = turns_df[["mi", "side", "turn_score", "current_score"]].merge(
        pm_top[["mi", "side", "player_id"]], on=["mi", "side"], how="inner"
    )
    played_non_co = turns_top[
        turns_top["current_score"].notna() & (turns_top["current_score"] != 0)
    ].copy()
    played_non_co["effective_score"] = played_non_co["turn_score"].fillna(0.0)

    legs_start = legs_df[["mi", "starting_opponent_index", "winner_index"]].merge(
        pm_top[["mi", "opp_idx", "player_id"]],
        left_on=["mi", "starting_opponent_index"],
        right_on=["mi", "opp_idx"],
        how="inner",
    )
    legs_start["held"] = legs_start["starting_opponent_index"] == legs_start["winner_index"]

    results: list[dict[str, Any]] = []
    for pid in top_ids:
        pm_sub = pm_top[pm_top["player_id"] == pid]
        t_sub = played_non_co[played_non_co["player_id"] == pid]
        l_sub = legs_start[legs_start["player_id"] == pid]

        display_name = str(pm_sub["player_name"].mode().iloc[0])
        n_visits = int(len(t_sub))
        n_180 = int((t_sub["effective_score"] == 180).sum())
        rate_180 = float(n_180 / n_visits * 100.0) if n_visits else 0.0

        results.append(
            {
                "player_id": str(pid),
                "player_name": display_name,
                "matches_played": int(len(pm_sub)),
                "mean_ppr": round(float(pm_sub["ppr"].mean()), 2),
                "turn_score_std": round(float(t_sub["effective_score"].std(ddof=1)), 2) if n_visits > 1 else 0.0,
                "non_co_visits": n_visits,
                "180_count": n_180,
                "180_rate_pct": round(rate_180, 2),
                "starting_legs": int(len(l_sub)),
                "p_hold": round(float(l_sub["held"].mean()), 4) if len(l_sub) else 0.0,
            }
        )
    return results


def compute_odds_summary(odds_df: pd.DataFrame) -> dict[str, Any]:
    """Compute OddsPortal coverage and bookmaker overround/margin statistics."""
    df = odds_df.copy()
    valid = df[(df["home_odds"] > 1.0) & (df["away_odds"] > 1.0)].copy()
    valid["implied_sum"] = (1.0 / valid["home_odds"]) + (1.0 / valid["away_odds"])
    valid["overround_pct"] = (valid["implied_sum"] - 1.0) * 100.0

    slug_stats = (
        valid.groupby("tournament_slug")
        .agg(
            matches=("id", "count"),
            mean_overround_pct=("overround_pct", "mean"),
        )
        .sort_values("matches", ascending=False)
    )
    top_tournaments = [
        {
            "tournament_slug": str(slug),
            "matches": int(row["matches"]),
            "mean_overround_pct": round(float(row["mean_overround_pct"]), 2),
        }
        for slug, row in slug_stats.head(10).iterrows()
    ]

    dates = df["match_date"].dropna().astype(str)
    return {
        "total_rows": int(len(df)),
        "valid_odds_rows": int(len(valid)),
        "unique_tournaments": int(df["tournament_slug"].nunique()),
        "date_range": {
            "min": str(dates.min()) if not dates.empty else None,
            "max": str(dates.max()) if not dates.empty else None,
        },
        "overround": {
            "mean_implied_prob_sum": round(float(valid["implied_sum"].mean()), 4),
            "mean_overround_pct": round(float(valid["overround_pct"].mean()), 2),
            "median_overround_pct": round(float(valid["overround_pct"].median()), 2),
            "std_overround_pct": round(float(valid["overround_pct"].std(ddof=1)), 2),
            "min_overround_pct": round(float(valid["overround_pct"].min()), 2),
            "max_overround_pct": round(float(valid["overround_pct"].max()), 2),
        },
        "odds_distribution": {
            "home_odds_mean": round(float(valid["home_odds"].mean()), 2),
            "home_odds_median": round(float(valid["home_odds"].median()), 2),
            "away_odds_mean": round(float(valid["away_odds"].mean()), 2),
            "away_odds_median": round(float(valid["away_odds"].median()), 2),
        },
        "top_10_tournaments_by_matches": top_tournaments,
    }


def plot_full_phold_by_stage(phold_stats: dict[str, Any], out_path: Path) -> None:
    """Chart 2: p_hold (With Throw vs Against Throw) across all 5 full-dataset stages."""
    _setup_plot_style()
    stages = STAGE_ORDER_FULL
    stage_labels = [STAGE_LABELS_HU_FULL[s] for s in stages]
    hold_pcts = [phold_stats["by_stage"][s]["p_hold"] * 100.0 for s in stages]
    break_pcts = [phold_stats["by_stage"][s]["p_break"] * 100.0 for s in stages]
    leg_counts = [phold_stats["by_stage"][s]["legs"] for s in stages]

    x = np.arange(len(stages))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11.0, 5.4))
    b1 = ax.bar(
        x - width / 2,
        hold_pcts,
        width,
        label="Kezdéstartás (With Throw / Hold)",
        color="#2E7D32",
        edgecolor="#222222",
        linewidth=0.6,
    )
    b2 = ax.bar(
        x + width / 2,
        break_pcts,
        width,
        label="Brék (Against Throw / Break)",
        color="#C62828",
        edgecolor="#222222",
        linewidth=0.6,
    )

    for bar, val in zip(b1, hold_pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    for bar, val in zip(b2, break_pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    ax.axhline(50.0, color="#666666", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lbl}\n(n = {n:,} leg)" for lbl, n in zip(stage_labels, leg_counts)])
    ax.set_ylim(0, 82)
    ax.set_ylabel("Leg-nyerési arány (%)", fontsize=11)
    ax.set_title(
        f"Kezdési előny (p_hold) tornakategóriánként — Összesített p_hold: "
        f"{phold_stats['overall']['p_hold'] * 100:.2f}% (N = {phold_stats['overall']['legs']:,} leg)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_full_leg_darts_dist(
    legs_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    tournaments_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Chart 4: Winning leg darts_thrown distribution across all 5 stages."""
    _setup_plot_style()
    t_cat_map = tournaments_df.set_index("tournament_id")["category"].to_dict()
    match_stage_map = pd.Series(
        [classify_tournament_stage(tid, t_cat_map.get(tid)) for tid in matches_df["tournament_id"]],
        index=matches_df["mi"],
    )
    df = legs_df[["mi", "winner_index", "home_darts_thrown", "away_darts_thrown"]].copy()
    df["stage"] = df["mi"].map(match_stage_map)
    df["win_darts"] = np.where(
        df["winner_index"] == 0, df["home_darts_thrown"], df["away_darts_thrown"]
    )
    df = df[df["win_darts"].notna() & df["stage"].isin(STAGE_ORDER_FULL)].copy()
    df["win_darts"] = df["win_darts"].astype(int)

    bins = np.arange(9, 38) - 0.5
    stage_colors = {
        "Floor": "#1565C0",
        "Challenge_Other_PDC": "#6A1B9A",
        "TV": "#2E7D32",
        "WDF_Lakeside": "#EF6C00",
        "WDF_Other": "#795548",
    }
    stage_short_hu = {
        "Floor": "Floor (PC)",
        "Challenge_Other_PDC": "Challenge Tour / Egyéb PDC",
        "TV": "TV (UK Open)",
        "WDF_Lakeside": "WDF (Lakeside)",
        "WDF_Other": "WDF (Egyéb)",
    }

    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    for st in STAGE_ORDER_FULL:
        sub = df[df["stage"] == st]["win_darts"]
        if sub.empty:
            continue
        weights = np.ones(len(sub)) / len(sub) * 100.0
        ax.hist(
            sub.clip(upper=36),
            bins=bins,
            weights=weights,
            histtype="step",
            linewidth=2.0,
            color=stage_colors[st],
            label=f"{stage_short_hu[st]} (átlag: {sub.mean():.1f}, medián: {sub.median():.0f}, n={len(sub):,})",
        )
        ax.hist(
            sub.clip(upper=36),
            bins=bins,
            weights=weights,
            alpha=0.10,
            color=stage_colors[st],
        )

    for ref_d in (12, 15, 18, 21):
        ax.axvline(ref_d, color="#888888", linestyle=":", linewidth=0.9)

    ax.set_xticks(range(9, 37, 3))
    ax.set_title(
        "Nyertes leg-hossz eloszlása tornakategóriánként (dobott nyilak száma)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Nyertes játékos által dobott nyilak száma (36+ összevonva)", fontsize=10.5)
    ax.set_ylabel("Legek aránya (%)", fontsize=10.5)
    ax.legend(loc="upper right", frameon=True, fontsize=9.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_eda_full(
    db_path: Path = FULL_DB_PATH,
    processed_dir: Path = FULL_PROCESSED_DIR,
    summary_path: Path = PROCESSED_DATA_DIR / "eda_full_summary.json",
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Execute Full-Dataset Phase 1 EDA pipeline: Parquet export, summary JSON, and 4 charts."""
    ensure_directories()
    figures_dir.mkdir(parents=True, exist_ok=True)

    tables = load_and_export_parquet(db_path, processed_dir)
    tournaments_df = tables["tournaments"]
    matches_df = tables["matches"]
    legs_df = tables["legs"]
    turns_df = enrich_turns_with_prev_score(tables["turns"])
    odds_df = tables["odds"]

    dataset_counts = compute_full_dataset_counts(
        tournaments_df, matches_df, legs_df, turns_df, odds_df
    )
    scoring_dist = compute_scoring_distribution(turns_df)
    phold_stats = compute_full_phold_stats(legs_df, matches_df, tournaments_df)
    checkout_eff = compute_checkout_efficiency(turns_df)
    winning_darts = compute_full_winning_darts_distribution(legs_df, matches_df, tournaments_df)
    top_players = compute_top_players_by_id(matches_df, legs_df, turns_df, top_n=15)
    odds_summary = compute_odds_summary(odds_df)

    summary: dict[str, Any] = {
        "dataset_counts": dataset_counts,
        "scoring_visit_distribution": scoring_dist,
        "p_hold": phold_stats,
        "checkout_efficiency": checkout_eff,
        "winning_darts_distribution": winning_darts,
        "top_15_players_consistency": top_players,
        "oddsportal_summary": odds_summary,
        "data_quality_notes": [
            "MISS and BUST visits have turn_score=NULL and current_score=prev_score; "
            "mapped to 0 for the 0/BUST bucket in scoring_visit_distribution.",
            "Trailing non-played rows (where opponent already checked out) have "
            "turn_score=NULL and current_score=NULL and are excluded.",
            "wdflakeside26 has start_date=NULL in tournaments; year 2026 was inferred from competition_title.",
            "Top 15 players are grouped by DartConnect competitor ID (home_id/away_id) rather than surname "
            "(home_name/away_name) to avoid collisions across players sharing surnames such as Smith or Taylor.",
        ],
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    plot_turn_score_dist(scoring_dist, figures_dir / "full_turn_score_dist.png")
    plot_full_phold_by_stage(phold_stats, figures_dir / "full_phold_by_stage.png")
    plot_checkout_zones_and_do(checkout_eff, figures_dir / "full_checkout_zones_and_do.png")
    plot_full_leg_darts_dist(legs_df, matches_df, tournaments_df, figures_dir / "full_leg_darts_dist.png")

    return summary


if __name__ == "__main__":
    result = run_eda_full()
    print(json.dumps(result, indent=2, ensure_ascii=False))
