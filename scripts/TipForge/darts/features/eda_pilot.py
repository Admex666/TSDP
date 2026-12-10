"""Phase 1: Exploratory Data Analysis (EDA) and Processed Parquet Export.

Exports normalized tables from ``data/raw/dartconnect_test.db`` to
``data/processed/*.parquet``, computes comprehensive Phase 1 EDA statistics
into ``data/processed/eda_summary.json``, and generates 4 high-resolution
Hungarian-labeled figures in ``reports/figures/``.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_DB_PATH, PROCESSED_DATA_DIR, ensure_directories

FIGURES_DIR: Path = PROJECT_ROOT / "reports" / "figures"

STAGE_LABELS_HU: dict[str, str] = {
    "Floor": "Floor (PC 2025)",
    "TV": "TV (UK Open)",
    "WDF": "WDF (Lakeside)",
}

STAGE_ORDER: list[str] = ["Floor", "TV", "WDF"]


def classify_tournament_type(tournament_id: str | None) -> str:
    """Classify a DartConnect tournament_id into Floor, TV, or WDF."""
    if not tournament_id:
        return "Other"
    tid = tournament_id.lower()
    if tid.startswith("pdcpc25e"):
        return "Floor"
    if tid.startswith("pdcuko"):
        return "TV"
    if tid.startswith("wdflakeside"):
        return "WDF"
    return "Other"


def load_and_export_parquet(db_path: Path, processed_dir: Path) -> dict[str, pd.DataFrame]:
    """Load tables from SQLite and export normalized Parquet files."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        tournaments_df = pd.read_sql_query(
            "SELECT tournament_id, category, title, start_date, "
            "matches_completed_count, matches_live_count, fetched_at "
            "FROM tournaments",
            conn,
        )
        matches_df = pd.read_sql_query(
            "SELECT mi, tournament_id, competition_title, event_title, round_label, "
            "home_name, away_name, home_id, away_id, home_score, away_score, "
            "home_ppr, away_ppr, match_winner, ppr_01, total_01_darts_thrown, "
            "match_start_date, match_end_date, fetched_at "
            "FROM matches",
            conn,
        )
        legs_df = pd.read_sql_query("SELECT * FROM legs", conn)
        turns_df = pd.read_sql_query("SELECT * FROM turns", conn)
        odds_df = pd.read_sql_query("SELECT * FROM odds", conn)
    finally:
        conn.close()

    matches_df.to_parquet(processed_dir / "matches.parquet", index=False)
    legs_df.to_parquet(processed_dir / "legs.parquet", index=False)
    turns_df.to_parquet(processed_dir / "turns.parquet", index=False)
    odds_df.to_parquet(processed_dir / "odds.parquet", index=False)

    return {
        "tournaments": tournaments_df,
        "matches": matches_df,
        "legs": legs_df,
        "turns": turns_df,
        "odds": odds_df,
    }


def enrich_turns_with_prev_score(turns_df: pd.DataFrame) -> pd.DataFrame:
    """Sort turns per (leg_id, side, turn_number) and compute prev_score."""
    df = turns_df.sort_values(["leg_id", "side", "turn_number"]).copy()
    # In 501 Double Out, each player starts at 501 on turn_number == 1.
    prev_current = df.groupby(["leg_id", "side"], sort=False)["current_score"].shift(1)
    df["prev_score"] = prev_current.fillna(501.0)
    return df


def compute_dataset_counts(
    tournaments_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    legs_df: pd.DataFrame,
    turns_df: pd.DataFrame,
    odds_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute overall and per-stage dataset counts."""
    t_types = tournaments_df["tournament_id"].map(classify_tournament_type)
    m_types = matches_df["tournament_id"].map(classify_tournament_type)

    match_stage_map = matches_df.set_index("mi")["tournament_id"].map(classify_tournament_type)
    leg_types = legs_df["mi"].map(match_stage_map)
    turn_types = turns_df["mi"].map(match_stage_map)

    by_type: dict[str, dict[str, int]] = {}
    for st in STAGE_ORDER:
        by_type[st] = {
            "tournaments": int((t_types == st).sum()),
            "matches": int((m_types == st).sum()),
            "legs": int((leg_types == st).sum()),
            "turns": int((turn_types == st).sum()),
        }

    return {
        "total": {
            "tournaments": int(len(tournaments_df)),
            "matches": int(len(matches_df)),
            "legs": int(len(legs_df)),
            "turns": int(len(turns_df)),
            "odds": int(len(odds_df)),
        },
        "by_tournament_type": by_type,
    }


def compute_scoring_distribution(turns_df: pd.DataFrame) -> dict[str, Any]:
    """Compute scoring visit distribution for non-checkout played visits."""
    # Played visits: current_score is not null (null current_score = opponent already won).
    # Exclude checkout visits (current_score == 0).
    played_non_co = turns_df[
        turns_df["current_score"].notna() & (turns_df["current_score"] != 0)
    ].copy()

    # In DartConnect, BUST and MISS have turn_score = NULL and current_score = prev_score.
    played_non_co["effective_score"] = played_non_co["turn_score"].fillna(0.0)

    def _bucket(val: float) -> str:
        if val == 0:
            return "0/BUST"
        if val <= 59:
            return "1-59"
        if val <= 99:
            return "60-99"
        if val <= 139:
            return "100-139"
        if val <= 179:
            return "140-179"
        return "180"

    bucket_order = ["0/BUST", "1-59", "60-99", "100-139", "140-179", "180"]
    buckets = played_non_co["effective_score"].map(_bucket)
    counts = buckets.value_counts().reindex(bucket_order, fill_value=0)
    total = int(len(played_non_co))

    bucket_stats = {
        b: {
            "count": int(counts[b]),
            "pct": round(float(counts[b]) / total * 100.0, 2) if total else 0.0,
        }
        for b in bucket_order
    }

    eff_scores = played_non_co["effective_score"]
    non_null_scores = played_non_co["turn_score"].dropna()
    scoring_phase_gt170 = played_non_co[played_non_co["prev_score"] > 170]["effective_score"]

    highlights = {
        "180": {
            "count": int((eff_scores == 180).sum()),
            "pct": round(float((eff_scores == 180).mean() * 100.0), 2),
        },
        "140+": {
            "count": int((eff_scores >= 140).sum()),
            "pct": round(float((eff_scores >= 140).mean() * 100.0), 2),
        },
        "100+": {
            "count": int((eff_scores >= 100).sum()),
            "pct": round(float((eff_scores >= 100).mean() * 100.0), 2),
        },
        "<60": {
            "count": int((eff_scores < 60).sum()),
            "pct": round(float((eff_scores < 60).mean() * 100.0), 2),
        },
    }

    return {
        "total_non_checkout_visits": total,
        "buckets": bucket_stats,
        "highlights": highlights,
        "turn_score_non_null_mean": round(float(non_null_scores.mean()), 2),
        "turn_score_non_null_std": round(float(non_null_scores.std(ddof=1)), 2),
        "effective_score_mean": round(float(eff_scores.mean()), 2),
        "effective_score_std": round(float(eff_scores.std(ddof=1)), 2),
        "scoring_phase_gt170_mean": round(float(scoring_phase_gt170.mean()), 2),
        "scoring_phase_gt170_std": round(float(scoring_phase_gt170.std(ddof=1)), 2),
    }


def compute_phold_stats(legs_df: pd.DataFrame, matches_df: pd.DataFrame) -> dict[str, Any]:
    """Compute p_hold (starting_opponent_index == winner_index) overall and by stage."""
    match_stage = matches_df.set_index("mi")["tournament_id"].map(classify_tournament_type)
    df = legs_df.copy()
    df["stage"] = df["mi"].map(match_stage)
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
        "by_stage": {st: _summarize(df[df["stage"] == st]) for st in STAGE_ORDER},
    }


def compute_checkout_efficiency(turns_df: pd.DataFrame) -> dict[str, Any]:
    """Compute checkout success rate by prev_score zone and DO (1|2|3) shares."""
    played = turns_df[turns_df["current_score"].notna()].copy()
    checkout_zone = played[played["prev_score"] <= 170].copy()

    def _zone(val: float) -> str:
        if val <= 40:
            return "<=40"
        if val <= 100:
            return "41-100"
        return "101-170"

    zone_order = ["<=40", "41-100", "101-170"]
    checkout_zone["zone"] = checkout_zone["prev_score"].map(_zone)
    checkout_zone["is_checkout"] = checkout_zone["current_score"] == 0

    zones_out: dict[str, dict[str, Any]] = {}
    for z in zone_order:
        sub = checkout_zone[checkout_zone["zone"] == z]
        visits = int(len(sub))
        checkouts = int(sub["is_checkout"].sum())
        rate = float(checkouts / visits * 100.0) if visits else 0.0
        zones_out[z] = {
            "visits": visits,
            "checkouts": checkouts,
            "checkout_rate_pct": round(rate, 2),
        }

    winning_co = played[played["current_score"] == 0]
    do_counts = winning_co["notable"].value_counts()
    total_co = int(len(winning_co))
    do_keys = ["DO (1)", "DO (2)", "DO (3)"]
    do_total = sum(int(do_counts.get(k, 0)) for k in do_keys)

    do_breakdown: dict[str, dict[str, Any]] = {}
    for k in do_keys:
        c = int(do_counts.get(k, 0))
        do_breakdown[k] = {
            "count": c,
            "pct_of_all_checkouts": round(float(c / total_co * 100.0), 2) if total_co else 0.0,
            "pct_of_do_tagged": round(float(c / do_total * 100.0), 2) if do_total else 0.0,
        }
    other_co = total_co - do_total
    do_breakdown["other_notable_e_g_100"] = {
        "count": int(other_co),
        "pct_of_all_checkouts": round(float(other_co / total_co * 100.0), 2) if total_co else 0.0,
    }

    return {
        "total_checkout_zone_visits": int(len(checkout_zone)),
        "zones": zones_out,
        "total_winning_checkouts": total_co,
        "do_dart_breakdown": do_breakdown,
    }


def compute_winning_darts_distribution(
    legs_df: pd.DataFrame, matches_df: pd.DataFrame
) -> dict[str, Any]:
    """Compute winning leg darts_thrown distribution overall and by stage."""
    match_stage = matches_df.set_index("mi")["tournament_id"].map(classify_tournament_type)
    df = legs_df.copy()
    df["stage"] = df["mi"].map(match_stage)
    df["win_darts"] = np.where(
        df["winner_index"] == 0, df["home_darts_thrown"], df["away_darts_thrown"]
    )
    df = df[df["win_darts"].notna()].copy()
    df["win_darts"] = df["win_darts"].astype(int)

    bucket_order = ["<=12", "13-15", "16-18", "19-21", "22+"]

    def _dart_bucket(d: int) -> str:
        if d <= 12:
            return "<=12"
        if d <= 15:
            return "13-15"
        if d <= 18:
            return "16-18"
        if d <= 21:
            return "19-21"
        return "22+"

    def _summarize(sub: pd.DataFrame) -> dict[str, Any]:
        s = sub["win_darts"]
        n = int(len(s))
        b_counts = s.map(_dart_bucket).value_counts().reindex(bucket_order, fill_value=0)
        return {
            "legs": n,
            "mean": round(float(s.mean()), 2),
            "median": round(float(s.median()), 2),
            "std": round(float(s.std(ddof=1)), 2),
            "min": int(s.min()),
            "max": int(s.max()),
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
        "by_stage": {st: _summarize(df[df["stage"] == st]) for st in STAGE_ORDER},
    }


def compute_top_players_consistency(
    matches_df: pd.DataFrame, legs_df: pd.DataFrame, turns_df: pd.DataFrame, top_n: int = 10
) -> list[dict[str, Any]]:
    """Compute consistency metrics for top N players by matches played."""
    home_m = matches_df[["mi", "home_name", "home_ppr"]].rename(
        columns={"home_name": "player", "home_ppr": "ppr"}
    )
    home_m["side"] = "home"
    home_m["opp_idx"] = 0

    away_m = matches_df[["mi", "away_name", "away_ppr"]].rename(
        columns={"away_name": "player", "away_ppr": "ppr"}
    )
    away_m["side"] = "away"
    away_m["opp_idx"] = 1

    player_matches = pd.concat([home_m, away_m], ignore_index=True)
    top_players = (
        player_matches.groupby("player")["mi"]
        .count()
        .sort_values(ascending=False)
        .head(top_n)
        .index.tolist()
    )

    pm_top = player_matches[player_matches["player"].isin(top_players)]

    # Map (mi, side) -> player for turns & legs
    mi_side_player = pm_top.set_index(["mi", "side"])["player"]

    turns_top = turns_df.merge(
        pm_top[["mi", "side", "player"]], on=["mi", "side"], how="inner"
    )
    played_non_co = turns_top[
        turns_top["current_score"].notna() & (turns_top["current_score"] != 0)
    ].copy()
    played_non_co["effective_score"] = played_non_co["turn_score"].fillna(0.0)

    # Legs where player was starting_opponent_index
    legs_start = legs_df.merge(
        pm_top[["mi", "opp_idx", "player"]],
        left_on=["mi", "starting_opponent_index"],
        right_on=["mi", "opp_idx"],
        how="inner",
    )
    legs_start["held"] = legs_start["starting_opponent_index"] == legs_start["winner_index"]

    results: list[dict[str, Any]] = []
    for player in top_players:
        pm_sub = pm_top[pm_top["player"] == player]
        t_sub = played_non_co[played_non_co["player"] == player]
        l_sub = legs_start[legs_start["player"] == player]

        n_visits = int(len(t_sub))
        n_180 = int((t_sub["effective_score"] == 180).sum())
        rate_180 = float(n_180 / n_visits * 100.0) if n_visits else 0.0

        results.append(
            {
                "player": player,
                "matches_played": int(len(pm_sub)),
                "mean_ppr": round(float(pm_sub["ppr"].mean()), 2),
                "turn_score_std": round(float(t_sub["effective_score"].std(ddof=1)), 2),
                "non_co_visits": n_visits,
                "180_count": n_180,
                "180_rate_pct": round(rate_180, 2),
                "starting_legs": int(len(l_sub)),
                "p_hold": round(float(l_sub["held"].mean()), 4) if len(l_sub) else 0.0,
            }
        )
    return results


def _setup_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 180
    plt.rcParams["savefig.dpi"] = 180
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.edgecolor"] = "#CCCCCC"
    plt.rcParams["axes.linewidth"] = 0.8


def plot_turn_score_dist(scoring_stats: dict[str, Any], out_path: Path) -> None:
    """Chart 1: Scoring visit distribution (buckets + 180/140+/100+/<60)."""
    _setup_plot_style()
    buckets = scoring_stats["buckets"]
    labels = list(buckets.keys())
    pcts = [buckets[k]["pct"] for k in labels]
    counts = [buckets[k]["count"] for k in labels]

    colors = ["#8C8C8C", "#4C72B0", "#55A868", "#DD8452", "#C44E52", "#8172B3"]

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    bars = ax.bar(labels, pcts, color=colors, edgecolor="#222222", linewidth=0.6, width=0.62)

    for bar, pct, cnt in zip(bars, pcts, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.6,
            f"{pct:.1f}%\n({cnt:,})",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#222222",
        )

    hl = scoring_stats["highlights"]
    summary_text = (
        f"Összesített mutatók (N = {scoring_stats['total_non_checkout_visits']:,} kör):\n"
        f"• 180-as kör: {hl['180']['pct']:.2f}% ({hl['180']['count']:,})\n"
        f"• 140+ kör: {hl['140+']['pct']:.2f}% ({hl['140+']['count']:,})\n"
        f"• 100+ kör: {hl['100+']['pct']:.2f}% ({hl['100+']['count']:,})\n"
        f"• <60 kör: {hl['<60']['pct']:.2f}% ({hl['<60']['count']:,})\n"
        f"• Átlag ± szórás: {scoring_stats['effective_score_mean']:.1f} ± "
        f"{scoring_stats['effective_score_std']:.1f}"
    )
    ax.text(
        0.98,
        0.96,
        summary_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8F9FA", edgecolor="#BBBBBB"),
    )

    ax.set_ylim(0, max(pcts) * 1.24)
    ax.set_title(
        "Körönkénti pontszerzés eloszlása (nem-kiszálló körök)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Körönkénti pontszám kategória", fontsize=11)
    ax.set_ylabel("Arány (%)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_phold_by_stage(phold_stats: dict[str, Any], out_path: Path) -> None:
    """Chart 2: p_hold (With Throw vs Against Throw) across Floor, TV, WDF."""
    _setup_plot_style()
    stages = STAGE_ORDER
    stage_labels = [STAGE_LABELS_HU[s] for s in stages]
    hold_pcts = [phold_stats["by_stage"][s]["p_hold"] * 100.0 for s in stages]
    break_pcts = [phold_stats["by_stage"][s]["p_break"] * 100.0 for s in stages]
    leg_counts = [phold_stats["by_stage"][s]["legs"] for s in stages]

    x = np.arange(len(stages))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9.0, 5.2))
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
            fontsize=10,
            fontweight="bold",
        )
    for bar, val in zip(b2, break_pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.axhline(50.0, color="#666666", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lbl}\n(n = {n:,} leg)" for lbl, n in zip(stage_labels, leg_counts)])
    ax.set_ylim(0, 82)
    ax.set_ylabel("Leg-nyerési arány (%)", fontsize=11)
    ax.set_title(
        f"Kezdési előny (p_hold) tornatípusonként — Összesített p_hold: "
        f"{phold_stats['overall']['p_hold'] * 100:.2f}%",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_checkout_zones_and_do(co_stats: dict[str, Any], out_path: Path) -> None:
    """Chart 3: Checkout success rate by zone and DO (1|2|3) winning dart share."""
    _setup_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.0))

    # Left panel: Checkout rate by zone
    zones = ["<=40", "41-100", "101-170"]
    zone_labels_hu = ["≤ 40\n(2–40)", "41–100", "101–170"]
    rates = [co_stats["zones"][z]["checkout_rate_pct"] for z in zones]
    visits = [co_stats["zones"][z]["visits"] for z in zones]
    z_colors = ["#2E7D32", "#1565C0", "#EF6C00"]

    bars1 = ax1.bar(zone_labels_hu, rates, color=z_colors, edgecolor="#222222", linewidth=0.6, width=0.55)
    for bar, r, v in zip(bars1, rates, visits):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{r:.1f}%\n({v:,} kör)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax1.set_ylim(0, max(rates) * 1.25)
    ax1.set_title("Kiszállási sikeresség zónánként", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Kör előtti maradék pont (prev_score)", fontsize=10.5)
    ax1.set_ylabel("Kiszállási ráta (%)", fontsize=10.5)

    # Right panel: DO (1), DO (2), DO (3) share
    do_keys = ["DO (1)", "DO (2)", "DO (3)"]
    do_labels_hu = ["1. nyíl\nDO (1)", "2. nyíl\nDO (2)", "3. nyíl\nDO (3)"]
    do_pcts = [co_stats["do_dart_breakdown"][k]["pct_of_all_checkouts"] for k in do_keys]
    do_cnts = [co_stats["do_dart_breakdown"][k]["count"] for k in do_keys]
    d_colors = ["#4CAF50", "#42A5F5", "#AB47BC"]

    bars2 = ax2.bar(do_labels_hu, do_pcts, color=d_colors, edgecolor="#222222", linewidth=0.6, width=0.55)
    for bar, p, c in zip(bars2, do_pcts, do_cnts):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{p:.1f}%\n({c:,})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax2.set_ylim(0, max(do_pcts) * 1.25)
    ax2.set_title("Nyertes kiszálló nyíl megoszlása", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Kiszálló nyíl sorszáma a körben", fontsize=10.5)
    ax2.set_ylabel("Összes kiszálló aránya (%)", fontsize=10.5)

    fig.suptitle(
        "Kiszálló-hatékonyság és nyertes dupla eloszlás (501 Double Out)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_leg_darts_dist(
    legs_df: pd.DataFrame, matches_df: pd.DataFrame, out_path: Path
) -> None:
    """Chart 4: Winning leg darts thrown distribution (Floor vs TV vs WDF)."""
    _setup_plot_style()
    match_stage = matches_df.set_index("mi")["tournament_id"].map(classify_tournament_type)
    df = legs_df.copy()
    df["stage"] = df["mi"].map(match_stage)
    df["win_darts"] = np.where(
        df["winner_index"] == 0, df["home_darts_thrown"], df["away_darts_thrown"]
    )
    df = df[df["win_darts"].notna() & df["stage"].isin(STAGE_ORDER)].copy()
    df["win_darts"] = df["win_darts"].astype(int)

    # Focus x-axis on 9..33 darts for crisp readability (note tail >33)
    bins = np.arange(9, 35) - 0.5
    stage_colors = {"Floor": "#1565C0", "TV": "#2E7D32", "WDF": "#EF6C00"}

    fig, ax = plt.subplots(figsize=(10.0, 5.4))
    for st in STAGE_ORDER:
        sub = df[df["stage"] == st]["win_darts"]
        weights = np.ones(len(sub)) / len(sub) * 100.0
        ax.hist(
            sub.clip(upper=33),
            bins=bins,
            weights=weights,
            histtype="step",
            linewidth=2.2,
            color=stage_colors[st],
            label=f"{STAGE_LABELS_HU[st]} (átlag: {sub.mean():.1f}, medián: {sub.median():.0f}, n={len(sub):,})",
        )
        ax.hist(
            sub.clip(upper=33),
            bins=bins,
            weights=weights,
            alpha=0.14,
            color=stage_colors[st],
        )

    for ref_d in (12, 15, 18, 21):
        ax.axvline(ref_d, color="#888888", linestyle=":", linewidth=0.9)

    ax.set_xticks(range(9, 34, 3))
    ax.set_title(
        "Nyertes leg-hossz eloszlása (dobott nyilak száma: Floor vs. TV vs. WDF)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Nyertes játékos által dobott nyilak száma (33+ összevonva)", fontsize=10.5)
    ax.set_ylabel("Legek aránya (%)", fontsize=10.5)
    ax.legend(loc="upper right", frameon=True, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_eda_pilot(
    db_path: Path = DEFAULT_DB_PATH,
    processed_dir: Path = PROCESSED_DATA_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Execute full Phase 1 EDA pipeline: Parquet export, summary JSON, and 4 charts."""
    ensure_directories()
    figures_dir.mkdir(parents=True, exist_ok=True)

    tables = load_and_export_parquet(db_path, processed_dir)
    tournaments_df = tables["tournaments"]
    matches_df = tables["matches"]
    legs_df = tables["legs"]
    turns_df = enrich_turns_with_prev_score(tables["turns"])
    odds_df = tables["odds"]

    dataset_counts = compute_dataset_counts(
        tournaments_df, matches_df, legs_df, turns_df, odds_df
    )
    scoring_dist = compute_scoring_distribution(turns_df)
    phold_stats = compute_phold_stats(legs_df, matches_df)
    checkout_eff = compute_checkout_efficiency(turns_df)
    winning_darts = compute_winning_darts_distribution(legs_df, matches_df)
    top_players = compute_top_players_consistency(matches_df, legs_df, turns_df, top_n=10)

    summary: dict[str, Any] = {
        "dataset_counts": dataset_counts,
        "scoring_visit_distribution": scoring_dist,
        "p_hold": phold_stats,
        "checkout_efficiency": checkout_eff,
        "winning_darts_distribution": winning_darts,
        "top_10_players_consistency": top_players,
        "data_quality_notes": [
            "MISS (579) and BUST (489) visits have turn_score=NULL and current_score=prev_score; "
            "mapped to 0 for the 0/BUST bucket in scoring_visit_distribution.",
            "Trailing non-played rows (8,906) where opponent already checked out have "
            "turn_score=NULL and current_score=NULL and are excluded.",
            "134 checkouts of 100 are tagged notable='100' instead of DO (2)/DO (3).",
            "home_name/away_name use surnames in DartConnect (e.g., 'Smith' spans multiple competitor IDs); "
            "Phase 2 player profiles should resolve full names/IDs.",
        ],
    }

    summary_path = processed_dir / "eda_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    plot_turn_score_dist(scoring_dist, figures_dir / "eda_turn_score_dist.png")
    plot_phold_by_stage(phold_stats, figures_dir / "eda_phold_by_stage.png")
    plot_checkout_zones_and_do(checkout_eff, figures_dir / "eda_checkout_zones_and_do.png")
    plot_leg_darts_dist(legs_df, matches_df, figures_dir / "eda_leg_darts_dist.png")

    return summary


if __name__ == "__main__":
    result = run_eda_pilot()
    print(json.dumps(result, indent=2, ensure_ascii=False))
