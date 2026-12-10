"""Unit tests for Phase 3 Monte Carlo leg & match simulator."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

from models.leg_simulator import (
    PlayerProfile,
    profile_from_ppr,
    simulate_legs,
    simulate_match,
)


def test_accepts_dict_dataclass_and_attribute_object() -> None:
    prof_dict = profile_from_ppr(92.0)
    prof_dc = PlayerProfile(**prof_dict)
    prof_obj = SimpleNamespace(**prof_dict)

    res_dict = simulate_legs(prof_dict, prof_dict, n_legs=2_000, starter=0, rng=np.random.default_rng(123))
    res_dc = simulate_legs(prof_dc, prof_dc, n_legs=2_000, starter=0, rng=np.random.default_rng(123))
    res_obj = simulate_legs(prof_obj, prof_obj, n_legs=2_000, starter=0, rng=np.random.default_rng(123))

    assert res_dict["win_prob_a"] == pytest.approx(res_dc["win_prob_a"])
    assert res_dict["win_prob_a"] == pytest.approx(res_obj["win_prob_a"])
    assert 10.0 <= res_dict["mean_darts_per_leg"] <= 25.0
    assert res_dict["expected_180s_per_leg_a"] >= 0.0
    assert res_dict["expected_180s_per_leg_b"] >= 0.0


def test_symmetry_identical_profiles() -> None:
    prof = profile_from_ppr(90.0)
    res = simulate_match(
        prof,
        prof,
        format_type="first_to_legs",
        target=10,
        n_legs_sim=10_000,
        n_matches_mc=20_000,
        seed=42,
    )

    assert 0.47 <= res["p_home_win"] <= 0.53
    assert res["p_home_win"] + res["p_away_win"] == pytest.approx(1.0)
    assert abs(res["p_hold_a"] - res["p_hold_b"]) < 0.03
    # Throwing first should provide a clear advantage (> 50% hold).
    assert res["p_hold_a"] > 0.55
    assert res["p_hold_b"] > 0.55


def test_monotonicity_stronger_profile_wins_more() -> None:
    weak = profile_from_ppr(78.0)
    mid = profile_from_ppr(90.0)
    strong = profile_from_ppr(102.0)

    res_strong_vs_mid = simulate_match(strong, mid, format_type="first_to_legs", target=10, seed=7)
    res_weak_vs_mid = simulate_match(weak, mid, format_type="first_to_legs", target=10, seed=7)

    assert res_strong_vs_mid["p_hold_a"] > res_weak_vs_mid["p_hold_a"]
    assert res_strong_vs_mid["p_home_win"] > 0.65
    assert res_weak_vs_mid["p_home_win"] < 0.35
    assert res_strong_vs_mid["p_home_win"] > res_weak_vs_mid["p_home_win"]


def test_first_to_legs_and_best_of_sets_consistency() -> None:
    home = profile_from_ppr(95.0)
    away = profile_from_ppr(88.0)

    for fmt, target in [("first_to_legs", 10), ("best_of_sets", 7)]:
        res = simulate_match(
            home,
            away,
            format_type=fmt,
            target=target,
            legs_per_set=3,
            n_legs_sim=5_000,
            n_matches_mc=10_000,
            seed=99,
        )

        assert 0.0 <= res["p_hold_a"] <= 1.0
        assert 0.0 <= res["p_hold_b"] <= 1.0
        assert 0.0 <= res["p_home_win"] <= 1.0
        assert 0.0 <= res["p_away_win"] <= 1.0
        assert res["p_home_win"] + res["p_away_win"] == pytest.approx(1.0)

        h = res["handicap_probs"]
        assert 0.0 <= h["home_-2.5"] <= h["home_-1.5"] <= res["p_home_win"]
        assert 0.0 <= h["away_-2.5"] <= h["away_-1.5"] <= res["p_away_win"]

        ou = res["total_legs_ou"]
        assert "over_9.5" in ou and "over_15.5" in ou
        assert 0.0 <= ou["over_15.5"] <= ou["over_9.5"] <= 1.0
        assert res["expected_total_legs"] > 0.0
        assert res["expected_180s"] >= 0.0


def test_simulate_match_performance_under_half_second() -> None:
    home = profile_from_ppr(94.0)
    away = profile_from_ppr(91.0)

    start = time.perf_counter()
    simulate_match(
        home,
        away,
        format_type="first_to_legs",
        target=10,
        n_legs_sim=10_000,
        n_matches_mc=20_000,
        seed=42,
    )
    elapsed = time.perf_counter() - start

    assert elapsed < 0.5, f"simulate_match took {elapsed:.3f}s (expected < 0.5s)"
