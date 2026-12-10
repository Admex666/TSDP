"""Unit tests for 4-phase turn classification, phase indices, K-Means clustering, and benchmarks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from features.phase_boundary_analysis import (
    CORR_COLS,
    classify_turn_phase_custom,
    compute_correlation_summary,
)
from features.phase_clustering import (
    PHASE_ORDER,
    add_outcome_weighted_composite,
    build_player_leg_indices,
    build_player_match_indices,
    classify_turn_phase,
    cluster_players,
    compute_temporal_stability,
    evaluate_outcome_benchmarks,
    prepare_played_turns,
    _pivot_leg_sides,
    _pivot_match_sides,
)


def test_classify_turn_phase_boundaries() -> None:
    scores = pd.Series([501.0, 201.0, 200.0, 150.0, 101.0, 100.0, 65.0, 41.0, 40.0, 32.0, 2.0])
    phases = classify_turn_phase(scores).tolist()
    assert phases == [
        "tomegeles",
        "tomegeles",
        "setup",
        "setup",
        "setup",
        "kiszallo",
        "kiszallo",
        "kiszallo",
        "befejezes",
        "befejezes",
        "befejezes",
    ]


def test_prepare_played_turns_handles_unplayed_bust_and_do() -> None:
    turns = pd.DataFrame(
        [
            # Leg 1 home: 501 -> 361 (140, tomegeles) -> 200 (161, setup) -> 100 (100, kiszallo) -> 0 (DO (1), kiszallo)
            {"leg_id": 1, "mi": "m1", "turn_number": 1, "side": "home", "turn_score": 140.0, "current_score": 361.0, "notable": "140"},
            {"leg_id": 1, "mi": "m1", "turn_number": 2, "side": "home", "turn_score": 161.0, "current_score": 200.0, "notable": None},
            {"leg_id": 1, "mi": "m1", "turn_number": 3, "side": "home", "turn_score": 100.0, "current_score": 100.0, "notable": None},
            {"leg_id": 1, "mi": "m1", "turn_number": 4, "side": "home", "turn_score": np.nan, "current_score": 0.0, "notable": "DO (1)"},
            # Leg 1 away: 501 -> 461 (40, tomegeles) -> 461 (bust, NaN turn_score) -> unplayed (NaN current_score)
            {"leg_id": 1, "mi": "m1", "turn_number": 1, "side": "away", "turn_score": 40.0, "current_score": 461.0, "notable": None},
            {"leg_id": 1, "mi": "m1", "turn_number": 2, "side": "away", "turn_score": np.nan, "current_score": 461.0, "notable": None},
            {"leg_id": 1, "mi": "m1", "turn_number": 3, "side": "away", "turn_score": np.nan, "current_score": np.nan, "notable": None},
        ]
    )
    played = prepare_played_turns(turns)
    # Unplayed row excluded -> 6 played turns
    assert len(played) == 6
    home_rows = played[played["side"] == "home"].sort_values("turn_number")
    # Turn 1: prev=501 -> tomegeles; Turn 2: prev=361 -> tomegeles; Turn 3: prev=200 -> setup; Turn 4: prev=100 -> kiszallo
    assert home_rows["phase"].tolist() == ["tomegeles", "tomegeles", "setup", "kiszallo"]
    assert home_rows["effective_score"].tolist() == [140.0, 161.0, 100.0, 100.0]
    assert home_rows.iloc[3]["is_checkout"] == 1.0
    assert pytest.approx(home_rows.iloc[3]["do_speed"]) == 1.0

    away_rows = played[played["side"] == "away"].sort_values("turn_number")
    assert away_rows["effective_score"].tolist() == [40.0, 0.0]
    assert away_rows["is_bust_low"].tolist() == [1.0, 1.0]


def test_phase_indices_bounds_and_missing_phase_shrinkage() -> None:
    # Two matches: in m2 away never leaves tomegeles, so setup/kiszallo/befejezes are missing -> shrink to 50.0
    turns = pd.DataFrame(
        [
            {"leg_id": 1, "mi": "m1", "turn_number": 1, "side": "home", "turn_score": 180.0, "current_score": 321.0, "notable": "180"},
            {"leg_id": 1, "mi": "m1", "turn_number": 2, "side": "home", "turn_score": 180.0, "current_score": 141.0, "notable": "180"},
            {"leg_id": 1, "mi": "m1", "turn_number": 3, "side": "home", "turn_score": 109.0, "current_score": 32.0, "notable": None},
            {"leg_id": 1, "mi": "m1", "turn_number": 4, "side": "home", "turn_score": 32.0, "current_score": 0.0, "notable": "DO (1)"},
            {"leg_id": 1, "mi": "m1", "turn_number": 1, "side": "away", "turn_score": 60.0, "current_score": 441.0, "notable": None},
            {"leg_id": 2, "mi": "m2", "turn_number": 1, "side": "home", "turn_score": 100.0, "current_score": 401.0, "notable": "100"},
            {"leg_id": 2, "mi": "m2", "turn_number": 2, "side": "home", "turn_score": 140.0, "current_score": 261.0, "notable": "140"},
            {"leg_id": 2, "mi": "m2", "turn_number": 3, "side": "home", "turn_score": 161.0, "current_score": 100.0, "notable": None},
            {"leg_id": 2, "mi": "m2", "turn_number": 4, "side": "home", "turn_score": 60.0, "current_score": 40.0, "notable": None},
            {"leg_id": 2, "mi": "m2", "turn_number": 5, "side": "home", "turn_score": 40.0, "current_score": 0.0, "notable": "DO (2)"},
            {"leg_id": 2, "mi": "m2", "turn_number": 1, "side": "away", "turn_score": 45.0, "current_score": 456.0, "notable": None},
        ]
    )
    matches = pd.DataFrame(
        [
            {"mi": "m1", "tournament_id": "pdcpc25e1", "home_id": "p1", "away_id": "p2", "home_name": "A", "away_name": "B", "home_ppr": 105.0, "away_ppr": 60.0, "match_winner": 0.0, "match_start_date": "2025-01-01", "fetched_at": "2025-01-01"},
            {"mi": "m2", "tournament_id": "wdflakeside25", "home_id": "p1", "away_id": "p2", "home_name": "A", "away_name": "B", "home_ppr": 95.0, "away_ppr": 45.0, "match_winner": 0.0, "match_start_date": "2025-01-02", "fetched_at": "2025-01-02"},
        ]
    )
    played = prepare_played_turns(turns)
    pm = build_player_match_indices(played, matches)

    for ph in PHASE_ORDER:
        assert (pm[f"idx_{ph}"] >= 0.0).all()
        assert (pm[f"idx_{ph}"] <= 100.0).all()

    away_m2 = pm[(pm["mi"] == "m2") & (pm["side"] == "away")].iloc[0]
    assert away_m2["n_setup"] == 0
    assert away_m2["z_setup"] == 0.0
    assert away_m2["idx_setup"] == 50.0
    assert away_m2["idx_kiszallo"] == 50.0
    assert away_m2["idx_befejezes"] == 50.0


def test_clustering_and_benchmarks_synthetic() -> None:
    rng = np.random.default_rng(42)
    n_players = 20
    n_matches = 60

    matches_rows = []
    pm_rows = []
    legs_rows = []
    pl_rows = []

    player_skills = np.linspace(-1.5, 1.5, n_players)
    for m_idx in range(n_matches):
        h_idx = m_idx % n_players
        a_idx = (m_idx + 3) % n_players
        mi = f"m_{m_idx}"
        tid = "pdcpc25e1" if m_idx % 2 == 0 else "wdflakeside25"

        h_skill = player_skills[h_idx]
        a_skill = player_skills[a_idx]
        h_win = 1 if (h_skill - a_skill + rng.normal(0, 0.3)) > 0 else 0

        matches_rows.append(
            {
                "mi": mi,
                "tournament_id": tid,
                "home_id": f"pid_{h_idx}",
                "away_id": f"pid_{a_idx}",
                "home_name": f"Player {h_idx}",
                "away_name": f"Player {a_idx}",
                "home_ppr": 85.0 + 10.0 * h_skill + rng.normal(0, 2),
                "away_ppr": 85.0 + 10.0 * a_skill + rng.normal(0, 2),
                "match_winner": 0.0 if h_win == 1 else 1.0,
                "match_start_date": f"2025-01-{(m_idx % 28) + 1:02d}",
                "fetched_at": "2025-01-01",
            }
        )

        for side, sk in [("home", h_skill), ("away", a_skill)]:
            vals = {f"idx_{ph}": float(np.clip(50.0 + 12.0 * sk + rng.normal(0, 3), 0, 100)) for ph in PHASE_ORDER}
            pm_rows.append(
                {
                    "mi": mi,
                    "side": side,
                    **vals,
                    "idx_osszesitett_equal": float(np.mean(list(vals.values()))),
                }
            )

        leg_id = m_idx + 1
        legs_rows.append(
            {
                "id": leg_id,
                "mi": mi,
                "winner_index": 0 if h_win == 1 else 1,
                "starting_opponent_index": m_idx % 2,
                "home_ppr": matches_rows[-1]["home_ppr"],
                "away_ppr": matches_rows[-1]["away_ppr"],
            }
        )
        for side, sk in [("home", h_skill), ("away", a_skill)]:
            vals = {f"idx_{ph}": float(np.clip(50.0 + 12.0 * sk + rng.normal(0, 3), 0, 100)) for ph in PHASE_ORDER}
            pl_rows.append(
                {
                    "leg_id": leg_id,
                    "side": side,
                    **vals,
                    "idx_osszesitett_equal": float(np.mean(list(vals.values()))),
                }
            )

    matches_df = pd.DataFrame(matches_rows)
    pm_df = pd.DataFrame(pm_rows)
    legs_df = pd.DataFrame(legs_rows)
    pl_df = pd.DataFrame(pl_rows)

    pm_df, weights = add_outcome_weighted_composite(pm_df, matches_df)
    assert pytest.approx(sum(weights.values()), abs=1e-3) == 1.0

    clusters_df, cluster_info = cluster_players(pm_df, matches_df, min_matches=5, k_candidates=(4,))
    assert len(clusters_df) == n_players
    assert cluster_info["selected_k"] == 4
    assert cluster_info["selected_silhouette"] > 0.0
    assert "All-rounder elit" in set(clusters_df["cluster_label"])

    matches_wide = _pivot_match_sides(pm_df, matches_df)
    legs_wide = _pivot_leg_sides(pl_df, legs_df, weights)
    bench = evaluate_outcome_benchmarks(legs_wide, matches_wide)
    assert bench["match_level"]["4 Fázis együtt"]["roc_auc"] > 0.70
    assert bench["leg_level"]["4 Fázis együtt"]["roc_auc"] > 0.70

    stab = compute_temporal_stability(pm_df, matches_df)
    assert stab["ppr"]["n_pairs"] > 0
    assert -1.0 <= stab["idx_osszesitett"]["lag1_r"] <= 1.0


def test_custom_boundary_classification_and_correlation_matrix() -> None:
    scores = pd.Series([501.0, 171.0, 170.0, 99.0, 98.0, 41.0, 40.0, 16.0])
    phases_2dart = classify_turn_phase_custom(
        scores, tomegeles_min=171, setup_min=99, kiszallo_min=41
    ).tolist()
    assert phases_2dart == [
        "tomegeles",
        "tomegeles",
        "setup",
        "setup",
        "kiszallo",
        "kiszallo",
        "befejezes",
        "befejezes",
    ]

    with pytest.raises(ValueError):
        classify_turn_phase_custom(scores, tomegeles_min=100, setup_min=120, kiszallo_min=41)

    rng = np.random.default_rng(7)
    n = 40
    df = pd.DataFrame(
        {
            "idx_tomegeles": rng.normal(50, 10, n),
            "idx_setup": rng.normal(50, 10, n),
            "idx_kiszallo": rng.normal(50, 10, n),
            "idx_befejezes": rng.normal(50, 10, n),
            "idx_osszesitett": rng.normal(50, 10, n),
            "ppr": rng.normal(80, 12, n),
        }
    )
    summary = compute_correlation_summary(df)
    mat = summary["matrix"]
    assert len(mat) == len(CORR_COLS) == 6
    assert len(summary["phase_4x4_off_diag_pairs"]) == 6
    for r_col in CORR_COLS:
        assert len(mat[r_col]) == 6
        assert mat[r_col][r_col] == pytest.approx(1.0)
        for c_col in CORR_COLS:
            assert mat[r_col][c_col] == pytest.approx(mat[c_col][r_col])
