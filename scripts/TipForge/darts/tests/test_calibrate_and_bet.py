"""Unit tests for Phase 4 & 5 calibration and walk-forward backtesting."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from models.calibrate_and_bet import (
    evaluate_betting_strategy,
    remove_overround,
    run_walk_forward_calibration,
    safe_logit,
)


def test_remove_overround_fair_and_asymmetric() -> None:
    p_h, p_a = remove_overround(1.90, 1.90)
    assert math.isclose(p_h, 0.5, rel_tol=1e-9)
    assert math.isclose(p_a, 0.5, rel_tol=1e-9)
    assert math.isclose(p_h + p_a, 1.0, rel_tol=1e-9)

    p_fav, p_dog = remove_overround(1.40, 3.00)
    assert math.isclose(p_fav + p_dog, 1.0, rel_tol=1e-9)
    assert p_fav > p_dog

    with pytest.raises(ValueError):
        remove_overround(1.0, 2.5)
    with pytest.raises(ValueError):
        remove_overround(2.0, 0.95)


def test_walk_forward_chronological_no_leakage() -> None:
    rng = np.random.default_rng(123)
    n = 140
    timestamps = pd.date_range("2025-01-01", periods=n, freq="h")
    logit_sim = rng.normal(0.0, 0.8, size=n)
    logit_mkt = logit_sim + rng.normal(0.0, 0.3, size=n)
    probs = 1.0 / (1.0 + np.exp(-logit_mkt))
    home_win = (rng.uniform(0.0, 1.0, size=n) < probs).astype(int)

    df = pd.DataFrame(
        {
            "mi": [f"m_{i:03d}" for i in range(n)],
            "match_timestamp": timestamps,
            "logit_sim_home": logit_sim,
            "logit_mkt_home": logit_mkt,
            "home_win": home_win,
        }
    )

    oos_df, folds = run_walk_forward_calibration(
        df,
        feature_cols=["logit_sim_home", "logit_mkt_home"],
        min_train_size=80,
        step_size=25,
        c_reg=1.0,
    )

    assert len(oos_df) == n - 80
    assert len(folds) == 3  # [80..104], [105..129], [130..139]

    for fold in folds:
        assert fold["train_end_idx"] < fold["test_start_idx"]
        train_max_ts = df.iloc[: fold["train_end_idx"] + 1]["match_timestamp"].max()
        test_min_ts = df.iloc[fold["test_start_idx"] : fold["test_end_idx"] + 1][
            "match_timestamp"
        ].min()
        assert train_max_ts <= test_min_ts

    # Verify zero future leakage: flipping labels in fold 2 must NOT change fold 0 predictions
    df_perturbed = df.copy()
    df_perturbed.loc[130:, "home_win"] = 1 - df_perturbed.loc[130:, "home_win"]
    oos_perturbed, _ = run_walk_forward_calibration(
        df_perturbed,
        feature_cols=["logit_sim_home", "logit_mkt_home"],
        min_train_size=80,
        step_size=25,
        c_reg=1.0,
    )
    fold0_orig = oos_df[oos_df["wf_fold"] == 0]["p_cal_home"].to_numpy()
    fold0_pert = oos_perturbed[oos_perturbed["wf_fold"] == 0]["p_cal_home"].to_numpy()
    assert np.allclose(fold0_orig, fold0_pert, atol=1e-12)

    # Verify out-of-order timestamps raise ValueError
    df_bad_order = df.copy()
    df_bad_order.loc[0, "match_timestamp"] = pd.Timestamp("2026-01-01")
    with pytest.raises(ValueError, match="Chronological violation"):
        run_walk_forward_calibration(df_bad_order, min_train_size=80, step_size=25)


def test_evaluate_betting_strategy_roi_and_zscore() -> None:
    # 3 matches:
    # 1) Home edge = 0.60 - 1/2.0 = +0.10 >= 0.05 -> Bet Home @ 2.0, home_win=1 -> profit +1.0
    # 2) Away edge = 0.60 - 1/2.5 = +0.20 >= 0.05 -> Bet Away @ 2.5, home_win=1 (lost) -> profit -1.0
    # 3) No edge: Home edge = 0.51 - 1/2.0 = +0.01 < 0.05, Away edge = 0.49 - 1/2.0 = -0.01 -> Skip
    oos_df = pd.DataFrame(
        {
            "mi": ["m1", "m2", "m3"],
            "match_date": ["2025-03-01", "2025-03-01", "2025-03-02"],
            "p_cal_home": [0.60, 0.40, 0.51],
            "home_odds": [2.00, 1.80, 2.00],
            "away_odds": [1.80, 2.50, 2.00],
            "home_win": [1, 1, 1],
        }
    )

    summary, bets_df = evaluate_betting_strategy(
        oos_df, edge_threshold=0.05, prob_col="p_cal_home", kelly_fraction=0.25
    )

    assert summary["n_bets"] == 2
    assert summary["wins"] == 1
    assert math.isclose(summary["total_staked"], 2.0, rel_tol=1e-9)
    assert math.isclose(summary["total_profit"], 0.0, abs_tol=1e-9)
    assert math.isclose(summary["roi_pct"], 0.0, abs_tol=1e-9)
    assert math.isclose(summary["z_score"], 0.0, abs_tol=1e-9)

    # Check Kelly math:
    # Bet 1: full_kelly = (0.6*2.0 - 1)/(2.0 - 1) = 0.20 -> 0.25x = 0.05, profit = +0.05
    # Bet 2: full_kelly = (0.6*2.5 - 1)/(2.5 - 1) = 0.50/1.5 = 1/3 -> 0.25x = 1/12, profit = -1/12
    expected_k_stake = 0.05 + (1.0 / 12.0)
    expected_k_profit = 0.05 - (1.0 / 12.0)
    assert math.isclose(summary["kelly_total_staked"], expected_k_stake, rel_tol=1e-9)
    assert math.isclose(summary["kelly_total_profit"], expected_k_profit, rel_tol=1e-9)
    assert len(bets_df) == 2

    # Check non-zero Z-score when both bets win
    oos_win = oos_df.copy()
    oos_win["home_win"] = [1, 0, 1]  # Bet 1 (Home) wins +1.0, Bet 2 (Away) wins +1.5
    win_summary, _ = evaluate_betting_strategy(oos_win, edge_threshold=0.05)
    expected_profit = 1.0 + 1.5
    expected_null_var = (2.0 - 1.0) + (2.5 - 1.0)  # 2.5
    expected_z = expected_profit / math.sqrt(expected_null_var)
    assert math.isclose(win_summary["total_profit"], expected_profit, rel_tol=1e-9)
    assert math.isclose(win_summary["roi_pct"], 125.0, rel_tol=1e-9)
    assert math.isclose(win_summary["z_score"], expected_z, rel_tol=1e-9)

    # Check empty bets case
    empty_summary, empty_df = evaluate_betting_strategy(oos_df, edge_threshold=0.50)
    assert empty_summary["n_bets"] == 0
    assert empty_summary["z_score"] == 0.0
    assert empty_df.empty


def test_safe_logit_bounds() -> None:
    assert math.isclose(safe_logit(0.5), 0.0, abs_tol=1e-12)
    assert safe_logit(0.0) < -10.0
    assert safe_logit(1.0) > 10.0
