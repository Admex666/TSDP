"""Unit tests for the approximate in-play betting backtest."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.inplay_backtest import (
    BOOKIE_MARGIN,
    compute_overround_odds,
    deduplicate_match_bets,
    evaluate_segment_strategy,
    generate_oof_inplay_predictions,
    plot_edge_buckets,
    plot_roi_curves,
)
from models.inplay_tracking import build_match_leg_snapshots, score_turns_szeles


def _make_synthetic_dataset(
    n_matches: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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
            co_turn = 5 if l_idx % 2 == 0 else 6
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
                    win_side = "home" if winner == 0 else "away"
                    win_rem = h_rem if winner == 0 else a_rem
                    turn_rows.append(
                        {
                            "id": turn_id_counter,
                            "leg_id": leg_id,
                            "mi": mi,
                            "turn_number": t,
                            "side": win_side,
                            "turn_score": min(win_rem, 40.0),
                            "current_score": 0.0,
                            "notable": None,
                        }
                    )
                    turn_id_counter += 1

        match_rows.append(
            {
                "mi": mi,
                "tournament_id": "pdcuko25" if m_idx % 2 == 0 else "wdf_open",
                "home_name": f"Home_{m_idx}",
                "away_name": f"Away_{m_idx}",
                "match_winner": 0.0 if home_wins >= away_wins else 1.0,
                "match_start_date": "8:00 PM",
            }
        )
        prematch_rows.append(
            {
                "mi": mi,
                "is_pdc": m_idx % 2 == 0,
                "home_ema_ppr": home_skill,
                "away_ema_ppr": away_skill,
                "home_ema_tomegeles": 0.2 if home_skill > away_skill else -0.2,
                "away_ema_tomegeles": -0.1 if home_skill > away_skill else 0.1,
                "home_ema_setup": 0.15 if home_skill > away_skill else -0.15,
                "away_ema_setup": -0.1 if home_skill > away_skill else 0.1,
                "home_ema_kiszallo": 0.1,
                "away_ema_kiszallo": 0.0,
                "home_ema_befejezes": 0.05,
                "away_ema_befejezes": -0.05,
            }
        )

    return (
        pd.DataFrame(match_rows),
        pd.DataFrame(leg_rows),
        pd.DataFrame(turn_rows),
        pd.DataFrame(prematch_rows),
    )


def test_compute_overround_odds_scalar_and_array() -> None:
    """Verify 6% overround odds calculation and 1.01 minimum odds floor."""
    h_odds, a_odds = compute_overround_odds(0.5, margin=BOOKIE_MARGIN)
    assert isinstance(h_odds, float)
    assert isinstance(a_odds, float)
    implied_sum = (1.0 / h_odds) + (1.0 / a_odds)
    assert pytest.approx(implied_sum, rel=1e-6) == 1.06
    assert pytest.approx(h_odds, rel=1e-6) == 1.0 / (0.5 * 1.06)

    # Extreme probability hits min_odds = 1.01 floor
    h_ext, a_ext = compute_overround_odds(np.array([0.999, 0.001]), margin=1.06)
    assert h_ext[0] == pytest.approx(1.01)
    assert a_ext[1] == pytest.approx(1.01)


def test_deduplicate_match_bets_takes_earliest_leg() -> None:
    """Verify at most 1 bet per match mi, selecting the earliest qualifying leg k."""
    df = pd.DataFrame(
        {
            "mi": ["m1", "m1", "m1", "m2", "m2", "m3"],
            "match_timestamp": [100.0, 100.0, 100.0, 200.0, 200.0, 300.0],
            "legs_played": [2.0, 3.0, 5.0, 1.0, 4.0, 3.0],
            "is_pdc": [True, True, True, False, False, True],
            "is_comeback_candidate": [False, True, True, False, False, True],
            "best_edge": [0.01, 0.035, 0.06, 0.04, 0.05, 0.025],
        }
    )

    # At threshold 0.03: m1 qualifies at k=3 (0.035) and k=5 (0.06) -> picks k=3; m2 picks k=1; m3 excluded
    dedup_overall = deduplicate_match_bets(df, edge_threshold=0.03)
    assert dedup_overall["mi"].tolist() == ["m1", "m2"]
    assert dedup_overall["legs_played"].tolist() == [3.0, 1.0]

    # PDC only at threshold 0.02: m1 picks k=3 (0.035), m3 picks k=3 (0.025)
    dedup_pdc = deduplicate_match_bets(df, edge_threshold=0.02, pdc_only=True)
    assert dedup_pdc["mi"].tolist() == ["m1", "m3"]

    # Comeback only at threshold 0.03: only m1 at k=3
    dedup_comeback = deduplicate_match_bets(df, edge_threshold=0.03, comeback_only=True)
    assert dedup_comeback["mi"].tolist() == ["m1"]
    assert dedup_comeback["legs_played"].tolist() == [3.0]


def test_synthetic_inplay_backtest_execution(tmp_path: Path) -> None:
    """Run end-to-end OOF prediction, deduplicated betting, and plotting on synthetic data."""
    matches_df, legs_df, turns_df, prematch_df = _make_synthetic_dataset(n_matches=24)
    played_turns, _ = score_turns_szeles(turns_df)
    snapshots = build_match_leg_snapshots(
        played_turns,
        legs_df,
        matches_df,
        prematch_df,
        legs_range=(1, 2, 3, 4, 5),
    )

    oof_df = generate_oof_inplay_predictions(snapshots, n_splits=5, margin=1.06)
    assert not oof_df.empty
    assert {"p_bookie_fair", "p_phase_model", "home_odds", "away_odds", "best_edge"}.issubset(
        oof_df.columns
    )
    assert (oof_df["home_odds"] >= 1.01).all()
    assert (oof_df["away_odds"] >= 1.01).all()

    summary_overall, bets_overall = evaluate_segment_strategy(oof_df, edge_threshold=0.02)
    assert summary_overall["n_bets"] <= oof_df["mi"].nunique()
    if not bets_overall.empty:
        assert bets_overall["mi"].is_unique

    # Verify chart generation works cleanly
    strategies_summary = {
        seg: {f"{t:.2f}": evaluate_segment_strategy(oof_df, edge_threshold=t)[0] for t in (0.02, 0.03, 0.05)}
        for seg in ("overall", "pdc", "comeback")
    }
    roi_path = plot_roi_curves(
        [("Teljes mezőny (+2% előny)", "#1b365d", summary_overall, bets_overall)],
        tmp_path / "roi.png",
    )
    buckets_path = plot_edge_buckets(strategies_summary, tmp_path / "buckets.png")
    assert roi_path.exists()
    assert buckets_path.exists()
