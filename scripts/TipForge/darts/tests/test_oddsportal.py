"""Unit tests for OddsPortal darts scraper, name normalization, storage, and matching."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from scrapers.oddsportal_darts import (
    extract_tournament_slug,
    get_scraped_slugs,
    match_odds_to_dartconnect,
    names_match,
    normalize_dartconnect_name,
    normalize_oddsportal_name,
    parse_date_stage_header,
    parse_row_lines,
    save_odds_to_csv,
    save_odds_to_db,
)


def test_extract_tournament_slug() -> None:
    assert (
        extract_tournament_slug(
            "https://www.oddsportal.com/darts/united-kingdom/uk-open-2025/results/"
        )
        == "uk-open-2025"
    )
    assert (
        extract_tournament_slug(
            "https://www.oddsportal.com/darts/world/pdc-world-championship-2025/"
        )
        == "pdc-world-championship-2025"
    )


def test_parse_date_stage_header() -> None:
    assert parse_date_stage_header("02 Mar 2025  - Second stage") == (
        "2025-03-02",
        "Second stage",
    )
    assert parse_date_stage_header("28 Feb 2025") == ("2025-02-28", None)
    assert parse_date_stage_header(None) == (None, None)


def test_parse_row_lines() -> None:
    parsed = parse_row_lines(
        ["Finished", "11", "Littler L.", "-", "Wade J.", "2", "1.18", "5.00"]
    )
    assert parsed == {
        "home_player": "Littler L.",
        "away_player": "Wade J.",
        "home_score": 11,
        "away_score": 2,
        "home_odds": 1.18,
        "away_odds": 5.0,
    }

    parsed_missing_odds = parse_row_lines(
        ["FIN", "6", "Lauby D. Jr.", "-", "O'Connor W.", "10", "-", "-"]
    )
    assert parsed_missing_odds == {
        "home_player": "Lauby D. Jr.",
        "away_player": "O'Connor W.",
        "home_score": 6,
        "away_score": 10,
        "home_odds": None,
        "away_odds": None,
    }


def test_normalize_oddsportal_name() -> None:
    assert normalize_oddsportal_name("Littler L.") == ("littler", "l")
    assert normalize_oddsportal_name("van Veen G.") == ("van veen", "g")
    assert normalize_oddsportal_name("Van den Bergh D.") == ("van den bergh", "d")
    assert normalize_oddsportal_name("O'Connor W.") == ("o'connor", "w")
    assert normalize_oddsportal_name("Lauby D. Jr.") == ("lauby", "d")
    assert normalize_oddsportal_name("de Sousa J.") == ("de sousa", "j")


def test_normalize_dartconnect_name_and_matching() -> None:
    assert normalize_dartconnect_name("Beeton (5)") == "beeton"
    assert normalize_dartconnect_name("Van den Bergh") == "van den bergh"
    assert normalize_dartconnect_name("Lauby Jr.") == "lauby"

    assert names_match("Littler", "Littler L.")
    assert names_match("Luke Littler", "Littler L.")
    assert names_match("van Veen", "van Veen G.")
    assert names_match("Van den Bergh", "Van den Bergh D.")
    assert names_match("Dimitri Van den Bergh", "Van den Bergh D.")
    assert names_match("O'Connor", "O'Connor W.")
    assert names_match("Lauby", "Lauby D. Jr.")

    assert not names_match("Luke Littler", "Littler A.")
    assert not names_match("Smith", "Wade J.")


def test_save_and_match_odds_to_dartconnect(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE matches (
                mi TEXT PRIMARY KEY,
                tournament_id TEXT,
                round_label TEXT,
                home_name TEXT,
                away_name TEXT,
                home_score INTEGER,
                away_score INTEGER,
                match_start_date TEXT
            )
            """
        )
        conn.executemany(
            """
            INSERT INTO matches (
                mi, tournament_id, round_label, home_name, away_name,
                home_score, away_score, match_start_date
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("m1", "pdcuko25", "T2", "Littler", "Wade", 11, 2, "9:47 PM"),
                ("m2", "pdcuko25", "T8", "Wade", "Humphries", 10, 9, "4:21 PM"),
                ("m3", "pdcuko25", "T16", "Aspinall", "O'Connor", 10, 8, "10:22 PM"),
            ],
        )
        conn.commit()

    odds_rows = [
        {
            "tournament_slug": "uk-open-2025",
            "match_date": "2025-03-02",
            "stage": "Second stage",
            "home_player": "Littler L.",
            "away_player": "Wade J.",
            "home_score": 11,
            "away_score": 2,
            "home_odds": 1.18,
            "away_odds": 5.00,
            "match_url": "https://www.oddsportal.com/darts/h2h/1",
            "scraped_at": "2026-12-06T00:00:00+00:00",
        },
        # Swapped order compared to DartConnect
        {
            "tournament_slug": "uk-open-2025",
            "match_date": "2025-03-02",
            "stage": "Second stage",
            "home_player": "Humphries L.",
            "away_player": "Wade J.",
            "home_score": 9,
            "away_score": 10,
            "home_odds": 1.19,
            "away_odds": 5.00,
            "match_url": "https://www.oddsportal.com/darts/h2h/2",
            "scraped_at": "2026-12-06T00:00:00+00:00",
        },
    ]

    save_odds_to_db(db_path, odds_rows)
    # Idempotent upsert
    save_odds_to_db(db_path, odds_rows)

    csv_path = save_odds_to_csv(tmp_path / "odds.csv", odds_rows)
    assert csv_path.exists()

    summary = match_odds_to_dartconnect(
        db_path, tournament_id="pdcuko25", tournament_slug="uk-open-2025"
    )
    assert summary["total_dc_matches"] == 3
    assert summary["total_odds_rows"] == 2
    assert summary["matched_count"] == 2
    assert summary["unmatched_count"] == 1

    m1 = next(m for m in summary["matched"] if m["mi"] == "m1")
    assert m1["swapped"] is False
    assert m1["home_odds"] == 1.18
    assert m1["away_odds"] == 5.00

    m2 = next(m for m in summary["matched"] if m["mi"] == "m2")
    assert m2["swapped"] is True
    assert m2["home_odds"] == 5.00
    assert m2["away_odds"] == 1.19


def test_oddsportal_logical_dedup_and_get_scraped_slugs(tmp_path: Path) -> None:
    db_path = tmp_path / "dedup.db"
    assert get_scraped_slugs(db_path) == set()

    batch1 = [
        {
            "tournament_slug": "uk-open-2025",
            "match_date": "2025-03-02",
            "stage": "Final",
            "home_player": "Littler L.",
            "away_player": "Wade J.",
            "home_score": 11,
            "away_score": 2,
            "home_odds": None,
            "away_odds": None,
            "match_url": "https://www.oddsportal.com/darts/h2h/100",
            "scraped_at": "2026-12-06T00:00:00+00:00",
        },
        # Logical duplicate in same batch with different URL & valid odds
        {
            "tournament_slug": "uk-open-2025",
            "match_date": "2025-03-02",
            "stage": "Final",
            "home_player": "Littler L.",
            "away_player": "Wade J.",
            "home_score": 11,
            "away_score": 2,
            "home_odds": 1.18,
            "away_odds": 5.00,
            "match_url": "https://www.oddsportal.com/darts/h2h/100-alt",
            "scraped_at": "2026-12-06T00:01:00+00:00",
        },
    ]
    saved1 = save_odds_to_db(db_path, batch1)
    assert saved1 == 1
    assert get_scraped_slugs(db_path) == {"uk-open-2025"}

    # Second save with yet another URL for the same logical match replaces cleanly
    batch2 = [
        {
            "tournament_slug": "uk-open-2025",
            "match_date": "2025-03-02",
            "stage": "Final",
            "home_player": "Littler L.",
            "away_player": "Wade J.",
            "home_score": 11,
            "away_score": 2,
            "home_odds": 1.20,
            "away_odds": 4.80,
            "match_url": "https://www.oddsportal.com/darts/h2h/100-v3",
            "scraped_at": "2026-12-06T00:02:00+00:00",
        },
    ]
    save_odds_to_db(db_path, batch2)

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT match_url, home_odds, away_odds FROM odds WHERE tournament_slug = 'uk-open-2025'"
        ).fetchall()
    assert len(rows) == 1
    assert rows[0] == ("https://www.oddsportal.com/darts/h2h/100-v3", 1.20, 4.80)
