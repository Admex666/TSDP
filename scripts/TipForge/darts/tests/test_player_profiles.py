"""Unit tests for strictly leakage-free pre-match player profiles."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import pytest

import config
from features.player_profiles import (
    DO_KEYS,
    SCORING_BIN_KEYS,
    PlayerProfile,
    build_prematch_dataset,
    canonical_player_key,
)


def _create_synthetic_db(db_path: Path, m3_turn_score: int = 180, m3_ppr: float = 115.0) -> None:
    """Create a minimal DartConnect-compatible SQLite DB with 3 chronological matches."""
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE matches (
                mi TEXT PRIMARY KEY,
                tournament_id TEXT,
                competition_title TEXT,
                home_name TEXT,
                away_name TEXT,
                home_score INTEGER,
                away_score INTEGER,
                home_ppr REAL,
                away_ppr REAL,
                match_winner INTEGER,
                match_start_date TEXT,
                raw_match_info_json TEXT
            );
            CREATE TABLE legs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mi TEXT NOT NULL,
                winner_index INTEGER,
                starting_opponent_index INTEGER,
                home_ppr REAL,
                away_ppr REAL
            );
            CREATE TABLE turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                leg_id INTEGER NOT NULL,
                mi TEXT NOT NULL,
                turn_number INTEGER NOT NULL,
                side TEXT NOT NULL,
                turn_score INTEGER,
                current_score INTEGER,
                notable TEXT
            );
            """
        )

        # Match 1: 2025-09-10 18:00 (Floor PC) - Alpha vs Beta
        conn.execute(
            "INSERT INTO matches VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "m1",
                "pdcpc25e27",
                "PDC Players Championship 27",
                "Alpha",
                "Beta",
                1,
                0,
                100.0,
                80.0,
                0,
                "6:00 PM",
                json.dumps({"server_match_start_date": "Wed, 10-Sep-2025"}),
            ),
        )
        cur = conn.execute(
            "INSERT INTO legs (mi, winner_index, starting_opponent_index, home_ppr, away_ppr) VALUES (?, ?, ?, ?, ?)",
            ("m1", 0, 0, 100.0, 80.0),
        )
        leg1_id = cur.lastrowid
        turns_m1 = [
            (leg1_id, "m1", 1, "home", 140, 361, "140"),
            (leg1_id, "m1", 1, "away", 60, 441, None),
            (leg1_id, "m1", 2, "home", 180, 181, "180"),
            (leg1_id, "m1", 2, "away", 100, 341, "100"),
            (leg1_id, "m1", 3, "home", 141, 40, "141"),
            (leg1_id, "m1", 3, "away", 81, 260, None),
            (leg1_id, "m1", 4, "home", 40, 0, "DO (1)"),
            (leg1_id, "m1", 4, "away", None, None, None),
        ]
        conn.executemany(
            "INSERT INTO turns (leg_id, mi, turn_number, side, turn_score, current_score, notable) VALUES (?, ?, ?, ?, ?, ?, ?)",
            turns_m1,
        )

        # Match 2: 2025-09-10 19:00 (Same day, Floor PC) - Alpha vs Gamma (new player)
        conn.execute(
            "INSERT INTO matches VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "m2",
                "pdcpc25e27",
                "PDC Players Championship 27",
                "Alpha (3)",
                "Gamma",
                1,
                0,
                95.0,
                85.0,
                0,
                "7:00 PM",
                json.dumps({"server_match_start_date": "Wed, 10-Sep-2025"}),
            ),
        )
        cur = conn.execute(
            "INSERT INTO legs (mi, winner_index, starting_opponent_index, home_ppr, away_ppr) VALUES (?, ?, ?, ?, ?)",
            ("m2", 0, 1, 95.0, 85.0),
        )
        leg2_id = cur.lastrowid
        turns_m2 = [
            (leg2_id, "m2", 1, "away", 100, 401, "100"),
            (leg2_id, "m2", 1, "home", 100, 401, "100"),
            (leg2_id, "m2", 2, "away", 100, 301, "100"),
            (leg2_id, "m2", 2, "home", 140, 261, "140"),
            (leg2_id, "m2", 3, "away", 100, 201, "100"),
            (leg2_id, "m2", 3, "home", 140, 121, "140"),
            (leg2_id, "m2", 4, "away", 60, 141, None),
            (leg2_id, "m2", 4, "home", 121, 0, "DO (3)"),
        ]
        conn.executemany(
            "INSERT INTO turns (leg_id, mi, turn_number, side, turn_score, current_score, notable) VALUES (?, ?, ?, ?, ?, ?, ?)",
            turns_m2,
        )

        # Match 3: 2025-09-11 20:00 (TV UK Open) - Beta vs Gamma
        conn.execute(
            "INSERT INTO matches VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "m3",
                "pdcuko25",
                "PDC UK Open 2025",
                "Beta",
                "Gamma",
                1,
                0,
                m3_ppr,
                70.0,
                0,
                "8:00 PM",
                json.dumps({"server_match_start_date": "Thu, 11-Sep-2025"}),
            ),
        )
        cur = conn.execute(
            "INSERT INTO legs (mi, winner_index, starting_opponent_index, home_ppr, away_ppr) VALUES (?, ?, ?, ?, ?)",
            ("m3", 0, 0, m3_ppr, 70.0),
        )
        leg3_id = cur.lastrowid
        turns_m3 = [
            (leg3_id, "m3", 1, "home", m3_turn_score, 501 - m3_turn_score, None),
            (leg3_id, "m3", 1, "away", 41, 460, None),
            (leg3_id, "m3", 2, "home", 100, 501 - m3_turn_score - 100, "100"),
            (leg3_id, "m3", 2, "away", 60, 400, None),
            (leg3_id, "m3", 3, "home", 501 - m3_turn_score - 100, 0, "DO (2)"),
            (leg3_id, "m3", 3, "away", None, None, None),
        ]
        conn.executemany(
            "INSERT INTO turns (leg_id, mi, turn_number, side, turn_score, current_score, notable) VALUES (?, ?, ?, ?, ?, ?, ?)",
            turns_m3,
        )
        conn.commit()
    finally:
        conn.close()


def test_zero_future_leakage(tmp_path: Path) -> None:
    """Modifying a future match must not alter any earlier match's pre-match features."""
    db_a = tmp_path / "a.db"
    db_b = tmp_path / "b.db"
    _create_synthetic_db(db_a, m3_turn_score=180, m3_ppr=115.0)
    _create_synthetic_db(db_b, m3_turn_score=26, m3_ppr=62.0)

    df_a, latest_a = build_prematch_dataset(db_a, ema_alpha=0.2, shrinkage_legs=10)
    df_b, latest_b = build_prematch_dataset(db_b, ema_alpha=0.2, shrinkage_legs=10)

    assert list(df_a["mi"]) == ["m1", "m2", "m3"]
    assert list(df_b["mi"]) == ["m1", "m2", "m3"]

    # m1 and m2 rows (including all pre-match features) must be identical
    numeric_cols = [
        c for c in df_a.columns if c not in ("home_profile", "away_profile")
    ]
    assert df_a.loc[:1, numeric_cols].equals(df_b.loc[:1, numeric_cols])
    assert df_a.loc[0, "home_profile"] == df_b.loc[0, "home_profile"]
    assert df_a.loc[1, "home_profile"] == df_b.loc[1, "home_profile"]
    assert df_a.loc[1, "away_profile"] == df_b.loc[1, "away_profile"]

    # m3 post-match updates SHOULD change latest_profiles for Beta
    assert latest_a["beta"].ema_ppr != latest_b["beta"].ema_ppr


def test_shrinkage_and_same_day_tracking(tmp_path: Path) -> None:
    """0-match players receive the running field prior; same_day_matches increments."""
    db_path = tmp_path / "shrink.db"
    _create_synthetic_db(db_path)

    df, latest = build_prematch_dataset(db_path, ema_alpha=0.15, shrinkage_legs=100)

    # Match 1: both Alpha and Beta have 0 prior matches -> identical prior profiles
    p_home_m1: PlayerProfile = df.loc[0, "home_profile"]
    p_away_m1: PlayerProfile = df.loc[0, "away_profile"]
    assert p_home_m1.matches_played == 0
    assert p_away_m1.matches_played == 0
    assert p_home_m1.ema_ppr == pytest.approx(p_away_m1.ema_ppr)
    assert sum(p_home_m1.scoring_bins.values()) == pytest.approx(1.0)
    assert sum(p_home_m1.do_probs.values()) == pytest.approx(1.0)

    # Match 2: Alpha played m1 on the same day -> same_day_matches == 1, key normalized
    p_alpha_m2: PlayerProfile = df.loc[1, "home_profile"]
    p_gamma_m2: PlayerProfile = df.loc[1, "away_profile"]
    assert p_alpha_m2.player_key == "alpha"
    assert p_alpha_m2.matches_played == 1
    assert p_alpha_m2.same_day_matches == 1

    # Gamma has 0 prior matches, so gets exact empirical field prior from m1
    assert p_gamma_m2.matches_played == 0
    assert p_gamma_m2.legs_played == 0
    # After m1 (100.0 and 80.0), field ema_ppr = 0.15*80 + 0.85*100 = 97.0
    assert p_gamma_m2.ema_ppr == pytest.approx(97.0)
    assert p_gamma_m2.p_hold_est == pytest.approx(1.0)

    # Latest profiles contain all 3 players
    assert set(latest.keys()) == {"alpha", "beta", "gamma"}


def test_canonical_player_key() -> None:
    assert canonical_player_key("Beeton (5)") == "beeton"
    assert canonical_player_key("Van den Bergh") == "van den bergh"
    assert canonical_player_key("Lauby Jr.") == "lauby"


@pytest.mark.skipif(
    not config.DEFAULT_DB_PATH.exists(),
    reason="Real dartconnect_test.db not present",
)
def test_real_dartconnect_db_pipeline() -> None:
    """Run build_prematch_dataset on data/raw/dartconnect_test.db and validate invariants."""
    df, latest = build_prematch_dataset(config.DEFAULT_DB_PATH)

    assert len(df) == 1416
    required_cols = {
        "mi",
        "tournament_id",
        "is_tv",
        "home_name",
        "away_name",
        "home_score",
        "away_score",
        "home_win",
        "home_profile",
        "away_profile",
    }
    assert required_cols.issubset(df.columns)
    assert df["match_timestamp"].is_monotonic_increasing

    # Every profile has valid probability distributions summing to 1.0
    for prof in latest.values():
        assert set(prof.scoring_bins.keys()) == set(SCORING_BIN_KEYS)
        assert sum(prof.scoring_bins.values()) == pytest.approx(1.0, abs=1e-9)
        assert set(prof.do_probs.keys()) == set(DO_KEYS)
        assert sum(prof.do_probs.values()) == pytest.approx(1.0, abs=1e-9)
        assert 0.0 <= prof.checkout_rate_le40 <= 1.0
        assert 0.0 <= prof.checkout_rate_41_100 <= 1.0
        assert 0.0 <= prof.checkout_rate_101_170 <= 1.0
        assert 0.0 <= prof.p_hold_est <= 1.0

    # Same-day fatigue should be > 0 for later rounds of Players Championship events
    pc_df = df[~df["is_tv"]]
    assert not pc_df.empty
    assert pc_df["home_same_day_matches"].max() >= 1
