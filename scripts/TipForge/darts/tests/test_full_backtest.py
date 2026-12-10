"""Unit tests for models/full_backtest.py (chronological lookup & name matching)."""

from __future__ import annotations

import pandas as pd

from features.player_profiles import PlayerProfile
from models.full_backtest import (
    ProfileTimeline,
    classify_tournament_group,
    infer_match_format,
)


def _make_profile(player_key: str, matches_played: int, ema_ppr: float = 95.0) -> PlayerProfile:
    return PlayerProfile(
        player_key=player_key,
        matches_played=matches_played,
        legs_played=matches_played * 10,
        ema_ppr=ema_ppr,
        scoring_bins={
            "0": 0.01,
            "1_59": 0.20,
            "60_99": 0.34,
            "100_139": 0.28,
            "140_179": 0.13,
            "180": 0.04,
        },
        scoring_mean=ema_ppr,
        scoring_std=34.0,
        checkout_rate_le40=0.42,
        checkout_rate_41_100=0.22,
        checkout_rate_101_170=0.06,
        do_probs={"DO (1)": 0.25, "DO (2)": 0.35, "DO (3)": 0.40},
        p_hold_est=0.62,
        stage_factor=1.0,
        same_day_matches=0,
        pressure_ppr_delta=0.0,
    )


def test_profile_timeline_strictly_before_match_date() -> None:
    """Lookup must only include DartConnect matches strictly before OddsPortal match_date."""
    p_a_m1 = _make_profile("luke littler", matches_played=0, ema_ppr=90.0)
    p_a_m2 = _make_profile("luke littler", matches_played=1, ema_ppr=96.0)
    p_a_m3 = _make_profile("luke littler", matches_played=2, ema_ppr=101.0)
    p_a_latest = _make_profile("luke littler", matches_played=3, ema_ppr=103.0)

    p_b_m1 = _make_profile("michael van gerwen", matches_played=0, ema_ppr=90.0)
    p_b_m2 = _make_profile("michael van gerwen", matches_played=1, ema_ppr=98.0)
    p_b_m3 = _make_profile("michael van gerwen", matches_played=2, ema_ppr=99.0)
    p_b_latest = _make_profile("michael van gerwen", matches_played=3, ema_ppr=100.0)

    prematch_df = pd.DataFrame(
        [
            {
                "mi": "m1",
                "match_date": "2024-02-01",
                "home_key": "luke littler",
                "away_key": "michael van gerwen",
                "home_profile": p_a_m1,
                "away_profile": p_b_m1,
            },
            {
                "mi": "m2",
                "match_date": "2024-02-15",
                "home_key": "luke littler",
                "away_key": "michael van gerwen",
                "home_profile": p_a_m2,
                "away_profile": p_b_m2,
            },
            {
                "mi": "m3",
                "match_date": "2024-03-01",
                "home_key": "luke littler",
                "away_key": "michael van gerwen",
                "home_profile": p_a_m3,
                "away_profile": p_b_m3,
            },
        ]
    )
    latest_profiles = {
        "luke littler": p_a_latest,
        "michael van gerwen": p_b_latest,
    }

    timeline = ProfileTimeline(prematch_df=prematch_df, latest_profiles=latest_profiles)

    # Before first match -> 0 prior matches
    prof_early = timeline.get_profile_before("luke littler", "2024-02-01")
    assert prof_early is not None
    assert prof_early.matches_played == 0

    # Strictly before 2024-02-15 -> includes only 2024-02-01 match (1 prior match)
    prof_mid = timeline.get_profile_before("luke littler", "2024-02-15")
    assert prof_mid is not None
    assert prof_mid.matches_played == 1
    assert prof_mid.ema_ppr == 96.0

    # On 2024-03-01 -> must NOT leak m3 (2024-03-01); includes m1 & m2 (2 prior matches)
    prof_same_day = timeline.get_profile_before("luke littler", "2024-03-01")
    assert prof_same_day is not None
    assert prof_same_day.matches_played == 2
    assert prof_same_day.ema_ppr == 101.0

    # After all DC matches (2024-03-10) -> returns latest_profiles (3 prior matches)
    prof_after = timeline.get_profile_before("luke littler", "2024-03-10")
    assert prof_after is not None
    assert prof_after.matches_played == 3
    assert prof_after.ema_ppr == 103.0

    # Unknown player -> None
    assert timeline.get_profile_before("unknown player", "2024-03-10") is None


def test_oddsportal_to_profile_name_matching() -> None:
    """OddsPortal 'Surname I.' names must resolve cleanly to DartConnect keys."""
    keys = [
        "luke littler",
        "michael van gerwen",
        "luke humphries",
        "william o'connor",
        "dimitri van den bergh",
        "john smith",
        "jane smith",
    ]
    latest = {k: _make_profile(k, matches_played=5) for k in keys}
    prematch_df = pd.DataFrame(
        [
            {
                "mi": f"m{i}",
                "match_date": "2024-01-01",
                "home_key": k,
                "away_key": k,
                "home_profile": latest[k],
                "away_profile": latest[k],
            }
            for i, k in enumerate(keys)
        ]
    )
    timeline = ProfileTimeline(prematch_df=prematch_df, latest_profiles=latest)

    assert timeline.resolve_oddsportal_player("Littler L.") == "luke littler"
    assert timeline.resolve_oddsportal_player("van Gerwen M.") == "michael van gerwen"
    assert timeline.resolve_oddsportal_player("Humphries L.") == "luke humphries"
    assert timeline.resolve_oddsportal_player("O'Connor W.") == "william o'connor"
    assert timeline.resolve_oddsportal_player("Van den Bergh D.") == "dimitri van den bergh"
    # Ambiguous J. Smith (John Smith vs Jane Smith) -> None
    assert timeline.resolve_oddsportal_player("Smith J.") is None
    # Unknown player -> None
    assert timeline.resolve_oddsportal_player("Nonexistent Z.") is None


def test_infer_match_format_and_group() -> None:
    assert infer_match_format("pdc-world-championship-2024-2025", 7, 3) == ("best_of_sets", 7)
    assert infer_match_format("wdf-world-championship-2024", 6, 4) == ("best_of_sets", 6)
    assert infer_match_format("world-grand-prix-2024", 5, 2) == ("best_of_sets", 5)
    assert infer_match_format("uk-open-2025", 11, 2) == ("first_to_legs", 11)
    assert infer_match_format("premier-league-2025", 6, 4) == ("first_to_legs", 6)

    assert classify_tournament_group("uk-open-2025") == "UK Open"
    assert classify_tournament_group("wdf-world-championship-2025") == "WDF"
    assert classify_tournament_group("pdc-world-championship-2024-2025") == "PDC TV Majors"
    assert classify_tournament_group("world-matchplay-2024") == "PDC TV Majors"
