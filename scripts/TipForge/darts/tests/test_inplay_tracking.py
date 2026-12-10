"""Unit tests for zero-leakage in-play leg & match tracking and comeback detector."""

from __future__ import annotations

import numpy as np
import pandas as pd

from models.inplay_tracking import (
    build_leg_turn_snapshots,
    build_match_leg_snapshots,
    run_comeback_detector,
    run_leg_tracking_eval,
    run_match_tracking_eval,
    score_turns_szeles,
)


def _make_synthetic_dataset(n_matches: int = 16) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create a deterministic synthetic matches/legs/turns/prematch dataset."""
    rng = np.random.default_rng(123)
    match_rows = []
    leg_rows = []
    turn_rows = []
    prematch_rows = []

    leg_id_counter = 1
    turn_id_counter = 1

    for m_idx in range(n_matches):
        mi = f"67c4d2{m_idx:02x}fc3a49b9dfdf9a17"
        n_legs = 6 if m_idx % 2 == 0 else 5
        home_skill = 95.0 if m_idx % 3 == 0 else 80.0
        away_skill = 82.0 if m_idx % 3 == 0 else 88.0

        home_wins = 0
        away_wins = 0
        for l_idx in range(n_legs):
            # Home wins more often when home_skill > away_skill
            p_home = 0.7 if home_skill > away_skill else 0.35
            winner = 0 if rng.random() < p_home else 1
            if winner == 0:
                home_wins += 1
            else:
                away_wins += 1

            leg_id = leg_id_counter
            leg_id_counter += 1
            leg_rows.append(
                {
                    "id": leg_id,
                    "mi": mi,
                    "leg_index": l_idx,
                    "winner_index": winner,
                    "starting_opponent_index": l_idx % 2,
                }
            )

            h_rem = 501.0
            a_rem = 501.0
            # Simulate 5-6 turns; checkout at turn 5 or 6 (or turn 2 for leg_id==2 to test active filter)
            co_turn = 2 if (m_idx == 0 and l_idx == 1) else (5 if l_idx % 2 == 0 else 6)
            for t in range(1, co_turn + 1):
                if t < co_turn:
                    h_sc = float(min(140, max(20, int(rng.normal(home_skill, 18)))))
                    a_sc = float(min(140, max(20, int(rng.normal(away_skill, 18)))))
                    if h_rem - h_sc <= 40:
                        h_sc = max(0.0, h_rem - 42.0)
                    if a_rem - a_sc <= 40:
                        a_sc = max(0.0, a_rem - 42.0)
                    h_rem -= h_sc
                    a_rem -= a_sc
                    turn_rows.append(
                        {
                            "id": turn_id_counter,
                            "leg_id": leg_id,
                            "mi": mi,
                            "turn_number": t,
                            "side": "home",
                            "turn_score": h_sc,
                            "current_score": h_rem,
                            "notable": "100" if h_sc >= 100 else None,
                        }
                    )
                    turn_id_counter += 1
                    turn_rows.append(
                        {
                            "id": turn_id_counter,
                            "leg_id": leg_id,
                            "mi": mi,
                            "turn_number": t,
                            "side": "away",
                            "turn_score": a_sc,
                            "current_score": a_rem,
                            "notable": "100" if a_sc >= 100 else None,
                        }
                    )
                    turn_id_counter += 1
                else:
                    if winner == 0:
                        turn_rows.append(
                            {
                                "id": turn_id_counter,
                                "leg_id": leg_id,
                                "mi": mi,
                                "turn_number": t,
                                "side": "home",
                                "turn_score": h_rem,
                                "current_score": 0.0,
                                "notable": "DO (1)",
                            }
                        )
                        turn_id_counter += 1
                        turn_rows.append(
                            {
                                "id": turn_id_counter,
                                "leg_id": leg_id,
                                "mi": mi,
                                "turn_number": t,
                                "side": "away",
                                "turn_score": np.nan,
                                "current_score": np.nan,
                                "notable": None,
                            }
                        )
                        turn_id_counter += 1
                    else:
                        h_sc = min(40.0, max(0.0, h_rem - 16.0))
                        h_rem -= h_sc
                        turn_rows.append(
                            {
                                "id": turn_id_counter,
                                "leg_id": leg_id,
                                "mi": mi,
                                "turn_number": t,
                                "side": "home",
                                "turn_score": h_sc,
                                "current_score": h_rem,
                                "notable": None,
                            }
                        )
                        turn_id_counter += 1
                        turn_rows.append(
                            {
                                "id": turn_id_counter,
                                "leg_id": leg_id,
                                "mi": mi,
                                "turn_number": t,
                                "side": "away",
                                "turn_score": a_rem,
                                "current_score": 0.0,
                                "notable": "DO (2)",
                            }
                        )
                        turn_id_counter += 1

        match_winner = 0.0 if home_wins >= away_wins else 1.0
        match_rows.append(
            {
                "mi": mi,
                "tournament_id": "28001" if m_idx % 2 == 0 else "99001",
                "home_name": f"Home_{m_idx}",
                "away_name": f"Away_{m_idx}",
                "match_winner": match_winner,
            }
        )
        prematch_rows.append(
            {
                "mi": mi,
                "is_pdc": m_idx % 2 == 0,
                "home_ema_ppr": home_skill,
                "away_ema_ppr": away_skill,
                "home_ema_tomegeles": 52.0 if home_skill > away_skill else 48.0,
                "away_ema_tomegeles": 49.0,
                "home_ema_setup": 51.0,
                "away_ema_setup": 50.0,
                "home_ema_kiszallo": 50.5,
                "away_ema_kiszallo": 49.5,
                "home_ema_befejezes": 50.0,
                "away_ema_befejezes": 50.0,
            }
        )

    return (
        pd.DataFrame(match_rows),
        pd.DataFrame(leg_rows),
        pd.DataFrame(turn_rows),
        pd.DataFrame(prematch_rows),
    )


def test_zero_leakage_turn_truncation() -> None:
    """Mutating turns after t=2 or legs after leg_index=0 must not alter t=2 leg_index=0 features."""
    matches_df, legs_df, turns_df, prematch_df = _make_synthetic_dataset(n_matches=4)
    played_orig, ref_stats = score_turns_szeles(turns_df)
    snaps_orig = build_leg_turn_snapshots(
        played_orig, legs_df, prematch_df, turns_range=(1, 2, 3)
    )

    # Corrupt all turns with turn_number >= 3 and all turns in leg_index >= 1
    leg_idx_map = legs_df.set_index("id")["leg_index"].to_dict()
    turns_corrupt = turns_df.copy()
    is_future = (turns_corrupt["turn_number"] >= 3) | (
        turns_corrupt["leg_id"].map(leg_idx_map) >= 1
    )
    valid_future = is_future & turns_corrupt["current_score"].notna()
    turns_corrupt.loc[valid_future & (turns_corrupt["side"] == "home"), "turn_score"] = 180.0
    turns_corrupt.loc[valid_future & (turns_corrupt["side"] == "home"), "current_score"] = 10.0
    turns_corrupt.loc[valid_future & (turns_corrupt["side"] == "away"), "turn_score"] = 0.0
    turns_corrupt.loc[valid_future & (turns_corrupt["side"] == "away"), "current_score"] = 499.0

    played_corrupt, _ = score_turns_szeles(turns_corrupt, ref_stats=ref_stats)
    snaps_corrupt = build_leg_turn_snapshots(
        played_corrupt, legs_df, prematch_df, turns_range=(1, 2, 3)
    )

    leg0_ids = set(legs_df[legs_df["leg_index"] == 0]["id"])
    a = snaps_orig[2][snaps_orig[2]["leg_id"].isin(leg0_ids)].sort_values("leg_id").reset_index(drop=True)
    b = snaps_corrupt[2][snaps_corrupt[2]["leg_id"].isin(leg0_ids)].sort_values("leg_id").reset_index(drop=True)

    assert len(a) == len(b) == 4
    check_cols = [
        "rem_home",
        "rem_away",
        "rem_diff",
        "live_leg_ppr_diff",
        "live_match_ppr_diff",
        "live_tomegeles_diff",
        "live_setup_diff",
        "live_kiszallo_diff",
        "live_befejezes_diff",
    ]
    for col in check_cols:
        assert np.allclose(a[col].to_numpy(), b[col].to_numpy(), atol=1e-12), f"Leakage in {col}"


def test_zero_leakage_leg_truncation() -> None:
    """Mutating legs after k=2 (leg_index >= 2) must not alter match_snapshots[2]."""
    matches_df, legs_df, turns_df, prematch_df = _make_synthetic_dataset(n_matches=4)
    played_orig, ref_stats = score_turns_szeles(turns_df)
    snaps_orig = build_match_leg_snapshots(
        played_orig, legs_df, matches_df, prematch_df, legs_range=(1, 2, 3)
    )

    leg_idx_map = legs_df.set_index("id")["leg_index"].to_dict()
    turns_corrupt = turns_df.copy()
    future_leg = turns_corrupt["leg_id"].map(leg_idx_map) >= 2
    valid_future = future_leg & turns_corrupt["current_score"].notna()
    turns_corrupt.loc[valid_future, "turn_score"] = 180.0
    turns_corrupt.loc[valid_future, "current_score"] = 0.0

    played_corrupt, _ = score_turns_szeles(turns_corrupt, ref_stats=ref_stats)
    snaps_corrupt = build_match_leg_snapshots(
        played_corrupt, legs_df, matches_df, prematch_df, legs_range=(1, 2, 3)
    )

    a = snaps_orig[2].sort_values("mi").reset_index(drop=True)
    b = snaps_corrupt[2].sort_values("mi").reset_index(drop=True)
    assert len(a) == len(b) == 4
    for col in [
        "leg_diff",
        "abs_leg_diff",
        "live_match_ppr_diff",
        "live_tomegeles_diff",
        "live_setup_diff",
        "live_kiszallo_diff",
        "live_befejezes_diff",
    ]:
        assert np.allclose(a[col].to_numpy(), b[col].to_numpy(), atol=1e-12), f"Leakage in {col}"


def test_active_leg_and_undecided_match_filtering() -> None:
    """Checked-out legs and decided matches are excluded from subsequent snapshots."""
    matches_df, legs_df, turns_df, prematch_df = _make_synthetic_dataset(n_matches=4)
    played, _ = score_turns_szeles(turns_df)

    # Leg id=2 checks out at turn 2 (m_idx==0, l_idx==1)
    leg_snaps = build_leg_turn_snapshots(played, legs_df, prematch_df, turns_range=(1, 2, 3))
    assert 2 in set(leg_snaps[1]["leg_id"])
    assert 2 not in set(leg_snaps[2]["leg_id"])
    assert 2 not in set(leg_snaps[3]["leg_id"])

    # Odd matches have n_legs=5, so they appear at k=4 but NOT at k=5
    match_snaps = build_match_leg_snapshots(
        played, legs_df, matches_df, prematch_df, legs_range=(4, 5)
    )
    assert len(match_snaps[4]) == 4
    assert len(match_snaps[5]) == 2  # only even matches with n_legs=6


def test_synthetic_inplay_eval_and_comeback_detector() -> None:
    """End-to-end synthetic evaluation of leg tracking, match tracking, and comeback detector."""
    matches_df, legs_df, turns_df, prematch_df = _make_synthetic_dataset(n_matches=30)
    played, _ = score_turns_szeles(turns_df)
    leg_snaps = build_leg_turn_snapshots(played, legs_df, prematch_df, turns_range=(1, 2, 3))
    match_snaps = build_match_leg_snapshots(
        played, legs_df, matches_df, prematch_df, legs_range=(1, 2, 3, 4)
    )

    leg_eval = run_leg_tracking_eval(leg_snaps)
    assert "overall" in leg_eval and "pdc" in leg_eval
    for t in ("1", "2", "3"):
        auc = leg_eval["overall"][t]["state_phase_ppr"]["roc_auc"]
        ll = leg_eval["overall"][t]["state_phase_ppr"]["log_loss"]
        assert 0.0 <= auc <= 1.0
        assert ll > 0.0

    match_eval = run_match_tracking_eval(match_snaps)
    for k in ("1", "2", "3", "4"):
        auc = match_eval["overall"][k]["state_phase_ppr"]["roc_auc"]
        assert 0.0 <= auc <= 1.0

    cb = run_comeback_detector(match_snaps, legs_range=(3, 4))
    assert cb["rates_overall"]["n_total"] > 0
    assert "deficit_only" in cb["cv_models_overall"]
    assert "deficit_phase" in cb["cv_models_overall"]
