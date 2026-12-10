"""Correlation Analysis Across 4 Phase Indices and Boundary Sensitivity Grid Search.

Reuses ``features.phase_clustering`` and ``data/processed/full/*.parquet`` to:
1. Compute 6x6 Pearson correlation matrices (4 phase indices, ``idx_osszesitett``,
   ``ppr``) at player-match level for Overall, PDC, and WDF tiers.
2. Run a 6-configuration boundary sensitivity grid search evaluating:
   - Mean off-diagonal correlation among the 4 phase indices
   - Match-level 5-fold CV ROC-AUC & LogLoss (Overall + PDC)
   - Leg-level 5-fold CV ROC-AUC & LogLoss (Overall + PDC)
   - Lag-1 chronological temporal stability (r) per phase and composite index
3. Export JSON results to ``data/processed/phase_boundary_analysis.json`` and
   2 Hungarian-labeled 180-dpi figures to ``reports/figures/``.
"""

from __future__ import annotations

from dataclasses import dataclass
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import PROCESSED_DATA_DIR
from features.eda_full import classify_tournament_stage
from features.eda_pilot import FIGURES_DIR
from features.phase_clustering import (
    FULL_PROCESSED_DIR,
    PHASE_ORDER,
    _PALETTE,
    _cv_logreg_metrics,
    _pivot_leg_sides,
    _pivot_match_sides,
    _setup_plot_style,
    add_outcome_weighted_composite,
    build_player_leg_indices,
    build_player_match_indices,
    compute_temporal_stability,
    prepare_played_turns,
)

PDC_STAGES: frozenset[str] = frozenset({"Floor", "TV", "Challenge_Other_PDC"})
WDF_STAGES: frozenset[str] = frozenset({"WDF_Lakeside", "WDF_Other"})

CORR_COLS: tuple[str, ...] = (
    "idx_tomegeles",
    "idx_setup",
    "idx_kiszallo",
    "idx_befejezes",
    "idx_osszesitett",
    "ppr",
)
CORR_LABELS_HU: tuple[str, ...] = (
    "Tömegelés",
    "Setup",
    "Kiszálló",
    "Befejezés",
    "Összesített",
    "PPR",
)
PHASE_IDX_COLS: tuple[str, ...] = tuple(f"idx_{ph}" for ph in PHASE_ORDER)


@dataclass(frozen=True)
class BoundaryConfig:
    """Inclusive lower-bound thresholds for the 4 tactical phases."""

    key: str
    label: str
    tomegeles_min: int
    setup_min: int
    kiszallo_min: int

    @property
    def description(self) -> str:
        return (
            f">{self.tomegeles_min - 1} | "
            f"{self.setup_min}-{self.tomegeles_min - 1} | "
            f"{self.kiszallo_min}-{self.setup_min - 1} | "
            f"<={self.kiszallo_min - 1}"
        )


BOUNDARY_GRID: tuple[BoundaryConfig, ...] = (
    BoundaryConfig("baseline", "Baseline (>200 | 101-200 | 41-100 | <=40)", 201, 101, 41),
    BoundaryConfig("170_hatar", "170-es határ (>170 | 101-170 | 41-100 | <=40)", 171, 101, 41),
    BoundaryConfig("250_setup", "250-es setup (>250 | 101-250 | 41-100 | <=40)", 251, 101, 41),
    BoundaryConfig("2_nyilas_kiszallo", "2-nyilas kiszálló (>170 | 99-170 | 41-98 | <=40)", 171, 99, 41),
    BoundaryConfig("60_befejezo", "60-as befejező (>170 | 101-170 | 61-100 | <=60)", 171, 101, 61),
    BoundaryConfig("szeles_kiszallo", "Széles kiszálló (>240 | 131-240 | 41-130 | <=40)", 241, 131, 41),
)


def classify_turn_phase_custom(
    prev_score: pd.Series,
    tomegeles_min: int = 201,
    setup_min: int = 101,
    kiszallo_min: int = 41,
) -> pd.Series:
    """Classify each turn into 4 tactical phases using configurable lower-bound thresholds."""
    if not (tomegeles_min > setup_min > kiszallo_min > 0):
        raise ValueError(
            f"Thresholds must satisfy tomegeles_min > setup_min > kiszallo_min > 0, "
            f"got ({tomegeles_min}, {setup_min}, {kiszallo_min})."
        )
    conditions = [
        prev_score >= tomegeles_min,
        (prev_score >= setup_min) & (prev_score < tomegeles_min),
        (prev_score >= kiszallo_min) & (prev_score < setup_min),
        prev_score < kiszallo_min,
    ]
    choices = ["tomegeles", "setup", "kiszallo", "befejezes"]
    return pd.Series(np.select(conditions, choices, default="tomegeles"), index=prev_score.index)


def attach_player_match_metadata(
    pm_df: pd.DataFrame,
    matches_df: pd.DataFrame,
) -> pd.DataFrame:
    """Join player PPR, tournament_id, and circuit tier onto player-match indices."""
    home_meta = matches_df[["mi", "tournament_id", "home_ppr"]].rename(
        columns={"home_ppr": "ppr"}
    ).assign(side="home")
    away_meta = matches_df[["mi", "tournament_id", "away_ppr"]].rename(
        columns={"away_ppr": "ppr"}
    ).assign(side="away")
    meta = pd.concat([home_meta, away_meta], ignore_index=True)
    meta["stage"] = meta["tournament_id"].map(classify_tournament_stage)
    meta["is_pdc"] = meta["stage"].isin(PDC_STAGES)
    meta["is_wdf"] = meta["stage"].isin(WDF_STAGES)
    return pm_df.merge(meta, on=["mi", "side"], how="inner")


def compute_correlation_summary(
    pm_with_meta: pd.DataFrame,
    cols: tuple[str, ...] = CORR_COLS,
) -> dict[str, Any]:
    """Compute Pearson correlation matrix and 4-phase off-diagonal summary statistics."""
    corr_df = pm_with_meta[list(cols)].corr(method="pearson")

    phase_cols = list(PHASE_IDX_COLS)
    pairs: list[dict[str, Any]] = []
    for i in range(len(phase_cols)):
        for j in range(i + 1, len(phase_cols)):
            c1, c2 = phase_cols[i], phase_cols[j]
            pairs.append(
                {
                    "pair": f"{c1} vs {c2}",
                    "r": round(float(corr_df.loc[c1, c2]), 4),
                }
            )

    pairs_sorted = sorted(pairs, key=lambda item: item["r"])
    r_values = [p["r"] for p in pairs]
    mean_off_diag = float(np.mean(r_values))
    mean_abs_off_diag = float(np.mean(np.abs(r_values)))

    matrix_dict = {
        row: {col: round(float(corr_df.loc[row, col]), 4) for col in cols}
        for row in cols
    }

    ppr_corrs = {
        col: round(float(corr_df.loc[col, "ppr"]), 4)
        for col in cols
        if col != "ppr"
    }

    return {
        "n_player_matches": int(len(pm_with_meta)),
        "columns": list(cols),
        "matrix": matrix_dict,
        "phase_4x4_off_diag_pairs": pairs,
        "phase_4x4_mean_off_diag_r": round(mean_off_diag, 4),
        "phase_4x4_mean_abs_off_diag_r": round(mean_abs_off_diag, 4),
        "phase_4x4_lowest_pair": pairs_sorted[0],
        "phase_4x4_highest_pair": pairs_sorted[-1],
        "ppr_correlations": ppr_corrs,
    }


def analyze_correlations_by_tier(pm_with_meta: pd.DataFrame) -> dict[str, Any]:
    """Compute correlation summaries for Overall, PDC, and WDF player-matches."""
    return {
        "all": compute_correlation_summary(pm_with_meta),
        "pdc": compute_correlation_summary(pm_with_meta[pm_with_meta["is_pdc"]]),
        "wdf": compute_correlation_summary(pm_with_meta[pm_with_meta["is_wdf"]]),
    }


def _evaluate_boundary_config(
    cfg: BoundaryConfig,
    played_base: pd.DataFrame,
    matches_df: pd.DataFrame,
    legs_df: pd.DataFrame,
    pdc_mi_set: set[str],
) -> dict[str, Any]:
    """Evaluate one boundary configuration across correlation, CV outcomes, and lag-1 stability."""
    played = played_base.copy()
    played["phase"] = classify_turn_phase_custom(
        played["prev_score"],
        tomegeles_min=cfg.tomegeles_min,
        setup_min=cfg.setup_min,
        kiszallo_min=cfg.kiszallo_min,
    )
    phase_counts = {ph: int((played["phase"] == ph).sum()) for ph in PHASE_ORDER}

    pm_df = build_player_match_indices(played, matches_df)
    pm_df, composite_weights = add_outcome_weighted_composite(pm_df, matches_df)
    pm_meta = attach_player_match_metadata(pm_df, matches_df)

    corr_all = compute_correlation_summary(pm_meta)
    corr_pdc = compute_correlation_summary(pm_meta[pm_meta["is_pdc"]])

    pl_df = build_player_leg_indices(played, legs_df)
    matches_wide = _pivot_match_sides(pm_df, matches_df)
    legs_wide = _pivot_leg_sides(pl_df, legs_df, composite_weights)

    phase_cols = [f"d_idx_{ph}" for ph in PHASE_ORDER]
    match_valid = matches_wide.dropna(subset=["home_win"] + phase_cols).copy()
    match_pdc = match_valid[match_valid["mi"].isin(pdc_mi_set)]

    leg_valid = legs_wide.dropna(subset=["leg_winner"] + phase_cols).copy()
    leg_pdc = leg_valid[leg_valid["mi"].isin(pdc_mi_set)]

    match_all_cv = _cv_logreg_metrics(match_valid, phase_cols, "home_win")
    match_pdc_cv = _cv_logreg_metrics(match_pdc, phase_cols, "home_win")
    leg_all_cv = _cv_logreg_metrics(leg_valid, phase_cols, "leg_winner")
    leg_pdc_cv = _cv_logreg_metrics(leg_pdc, phase_cols, "leg_winner")

    stability = compute_temporal_stability(pm_df, matches_df)

    return {
        "key": cfg.key,
        "label": cfg.label,
        "boundaries": {
            "tomegeles_min": cfg.tomegeles_min,
            "setup_min": cfg.setup_min,
            "kiszallo_min": cfg.kiszallo_min,
            "befejezes_max": cfg.kiszallo_min - 1,
        },
        "phase_turn_counts": phase_counts,
        "composite_weights": composite_weights,
        "mean_off_diag_r_all": corr_all["phase_4x4_mean_off_diag_r"],
        "mean_off_diag_r_pdc": corr_pdc["phase_4x4_mean_off_diag_r"],
        "match_cv_all": match_all_cv,
        "match_cv_pdc": match_pdc_cv,
        "leg_cv_all": leg_all_cv,
        "leg_cv_pdc": leg_pdc_cv,
        "lag1_stability": stability,
    }


def plot_correlation_matrices(
    corr_results: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot side-by-side 6x6 correlation heatmaps for PDC Profi vs WDF."""
    _setup_plot_style()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13.6, 5.9),
        dpi=180,
        constrained_layout=True,
    )

    panels = [
        ("pdc", "PDC Profi (Floor, TV, Challenge)"),
        ("wdf", "WDF / Amatőr (Lakeside, Egyéb)"),
    ]
    cols = list(CORR_COLS)
    labels = list(CORR_LABELS_HU)

    im = None
    for ax, (tier_key, title) in zip(axes, panels):
        res = corr_results[tier_key]
        mat = np.array(
            [[res["matrix"][r][c] for c in cols] for r in cols],
            dtype=np.float64,
        )
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.25, vmax=1.0, aspect="equal")
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontweight="bold")
        ax.set_yticks(np.arange(len(labels)))
        ax.set_yticklabels(labels, fontweight="bold")
        ax.grid(False)

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_color = "white" if val >= 0.58 else "#0F172A"
                weight = "bold" if i == j or (i < 4 and j < 4) else "normal"
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=8.5,
                    fontweight=weight,
                )

        n_pm = f"{res['n_player_matches']:,}".replace(",", " ")
        ax.set_title(
            f"{title}\n(n={n_pm} játékos-meccs | 4×4 átlag off-diag r = {res['phase_4x4_mean_off_diag_r']:.3f})",
            pad=10,
            fontsize=10.5,
        )

    if im is not None:
        cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, shrink=0.88)
        cbar.set_label("Pearson-korreláció (r)")

    all_mean_r = corr_results["all"]["phase_4x4_mean_off_diag_r"]
    fig.suptitle(
        f"Fázisindexek és a PPR korrelációs mátrixa (Baseline határok, Összes 4×4 átlag off-diag r = {all_mean_r:.3f})",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_boundary_comparison(
    grid_results: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot 6 boundary configurations on ROC-AUC vs independence & lag-1 stability."""
    _setup_plot_style()
    short_labels = [
        r["label"].split(" (")[0] + "\n(" + r["label"].split(" (")[1]
        for r in grid_results
    ]
    match_pdc_auc = [r["match_cv_pdc"]["roc_auc"] for r in grid_results]
    leg_all_auc = [r["leg_cv_all"]["roc_auc"] for r in grid_results]
    mean_corr = [r["mean_off_diag_r_all"] for r in grid_results]
    lag1_comp = [r["lag1_stability"]["idx_osszesitett"]["lag1_r"] for r in grid_results]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.8), dpi=180, constrained_layout=True)

    # Panel 1: Match ROC-AUC (PDC) & Leg ROC-AUC (Overall)
    ax1 = axes[0]
    y = np.arange(len(grid_results))
    h = 0.36
    b1 = ax1.barh(
        y - h / 2,
        match_pdc_auc,
        height=h,
        label="Meccs ROC-AUC (PDC Profi)",
        color=_PALETTE["navy"],
        edgecolor="white",
    )
    b2 = ax1.barh(
        y + h / 2,
        leg_all_auc,
        height=h,
        label="Leg ROC-AUC (Összes)",
        color=_PALETTE["teal"],
        edgecolor="white",
    )
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_width()
            ax1.annotate(
                f"{val:.4f}",
                xy=(val, bar.get_y() + bar.get_height() / 2),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=8,
                fontweight="bold",
            )

    min_auc = min(min(match_pdc_auc), min(leg_all_auc))
    max_auc = max(max(match_pdc_auc), max(leg_all_auc))
    ax1.set_xlim(max(0.5, min_auc - 0.02), min(1.0, max_auc + 0.025))
    ax1.set_yticks(y)
    ax1.set_yticklabels(short_labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("5-szörös CV ROC-AUC (4 Fázis együtt)")
    ax1.set_title("Előrejelző erő határkonfigurációnként", pad=26)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=8.2,
        frameon=True,
    )

    # Panel 2: Mean off-diagonal correlation vs Lag-1 stability
    ax2 = axes[1]
    label_offsets: dict[str, tuple[int, int, str]] = {
        "baseline": (-8, 8, "right"),
        "170_hatar": (6, 6, "left"),
        "250_setup": (0, 8, "center"),
        "2_nyilas_kiszallo": (-8, -11, "right"),
        "60_befejezo": (0, -13, "center"),
        "szeles_kiszallo": (6, 7, "left"),
    }
    for idx, r in enumerate(grid_results):
        is_base = r["key"] == "baseline"
        color = _PALETTE["coral"] if is_base else _PALETTE["indigo"]
        marker = "D" if is_base else "o"
        size = 110 if is_base else 85
        ax2.scatter(
            mean_corr[idx],
            lag1_comp[idx],
            s=size,
            c=color,
            marker=marker,
            edgecolors="white",
            linewidth=1.2,
            zorder=4,
        )
        short_name = r["label"].split(" (")[0]
        ox, oy, ha_align = label_offsets.get(r["key"], (0, 8, "center"))
        ax2.annotate(
            short_name,
            xy=(mean_corr[idx], lag1_comp[idx]),
            xytext=(ox, oy),
            textcoords="offset points",
            ha=ha_align,
            fontsize=8.5,
            fontweight="bold" if is_base else "normal",
            color=color,
        )

    ax2.set_xlabel("Átlagos fázisközi korreláció (4×4 off-diag r, kisebb = függetlenebb)")
    ax2.set_ylabel("Időbeli stabilitás (Összesített index Lag-1 r)")
    ax2.set_title("Fázis-függetlenség vs. Időbeli stabilitás", pad=12)
    x_pad = max(0.01, (max(mean_corr) - min(mean_corr)) * 0.30)
    y_pad = max(0.005, (max(lag1_comp) - min(lag1_comp)) * 0.28)
    ax2.set_xlim(min(mean_corr) - x_pad, max(mean_corr) + x_pad)
    ax2.set_ylim(min(lag1_comp) - y_pad, max(lag1_comp) + y_pad)

    fig.suptitle(
        "Fázishatár érzékenység-vizsgálat (6 konfiguráció összehasonlítása)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_boundary_analysis(
    processed_dir: Path = FULL_PROCESSED_DIR,
    output_dir: Path = PROCESSED_DATA_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Execute correlation analysis and 6-configuration boundary grid search."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    matches_df = pd.read_parquet(processed_dir / "matches.parquet")
    legs_df = pd.read_parquet(processed_dir / "legs.parquet")
    turns_df = pd.read_parquet(processed_dir / "turns.parquet")

    played_base = prepare_played_turns(turns_df)
    pdc_mi_set = set(
        matches_df.loc[
            matches_df["tournament_id"].map(classify_tournament_stage).isin(PDC_STAGES),
            "mi",
        ]
    )

    # 1. Baseline Correlation Matrix Analysis (Overall, PDC, WDF)
    pm_base = build_player_match_indices(played_base, matches_df)
    pm_base, _ = add_outcome_weighted_composite(pm_base, matches_df)
    pm_base_meta = attach_player_match_metadata(pm_base, matches_df)
    baseline_correlations = analyze_correlations_by_tier(pm_base_meta)

    # 2. Boundary Grid Search (6 configurations)
    grid_results = [
        _evaluate_boundary_config(cfg, played_base, matches_df, legs_df, pdc_mi_set)
        for cfg in BOUNDARY_GRID
    ]

    # 3. Figures
    plot_correlation_matrices(
        baseline_correlations,
        figures_dir / "phase_correlation_matrix.png",
    )
    plot_boundary_comparison(
        grid_results,
        figures_dir / "phase_boundary_comparison.png",
    )

    elapsed = round(time.perf_counter() - t0, 2)
    payload: dict[str, Any] = {
        "baseline_correlations": baseline_correlations,
        "boundary_grid_search": grid_results,
        "runtime_seconds": elapsed,
    }

    out_json = output_dir / "phase_boundary_analysis.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return payload


if __name__ == "__main__":
    result = run_boundary_analysis()
    print(f"Boundary analysis complete in {result['runtime_seconds']}s")
    for tier in ("all", "pdc", "wdf"):
        c = result["baseline_correlations"][tier]
        print(
            f"[{tier.upper()}] n={c['n_player_matches']} | "
            f"mean_off_diag={c['phase_4x4_mean_off_diag_r']} | "
            f"low={c['phase_4x4_lowest_pair']} | high={c['phase_4x4_highest_pair']}"
        )
    print("\n--- Boundary Grid Search ---")
    for row in result["boundary_grid_search"]:
        print(
            f"{row['label']}: "
            f"mean_corr={row['mean_off_diag_r_all']:.4f} | "
            f"match_auc_all={row['match_cv_all']['roc_auc']:.4f} | "
            f"match_auc_pdc={row['match_cv_pdc']['roc_auc']:.4f} | "
            f"leg_auc_all={row['leg_cv_all']['roc_auc']:.4f} | "
            f"lag1_comp={row['lag1_stability']['idx_osszesitett']['lag1_r']:.4f}"
        )
