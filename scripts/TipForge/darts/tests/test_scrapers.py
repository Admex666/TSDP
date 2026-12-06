"""Unit tests for DartConnect config, discovery, recap parsing, and SQLite storage."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import config
from scrapers.dartconnect_discovery import DartConnectDiscoveryClient
from scrapers.dartconnect_recap import (
    RecapStorage,
    extract_inertia_page_json,
    parse_recap_payload,
)


def test_config_constants() -> None:
    assert config.DARTCONNECT_CATEGORIES == ("pdc", "wdf", "wsdt", "dartconnect")
    assert config.TV_BASE_URL == "https://tv.dartconnect.com"
    assert config.RECAP_BASE_URL == "https://recap.dartconnect.com"
    assert 5 <= config.MAX_CONCURRENCY <= 8
    assert config.JITTER_MIN_SECONDS < config.JITTER_MAX_SECONDS


def test_category_validation() -> None:
    assert DartConnectDiscoveryClient._validate_category("PDC") == "pdc"
    with pytest.raises(ValueError):
        DartConnectDiscoveryClient._validate_category("unknown_org")


def test_extract_inertia_page_json_success() -> None:
    payload = {"component": "Games/Show", "props": {"matchInfo": {"ppr_01": 99.5}}}
    html = (
        "<html><head></head><body>"
        f'<div id="app"></div><script data-page="app" type="application/json">{json.dumps(payload)}</script>'
        "</body></html>"
    )
    parsed = extract_inertia_page_json(html)
    assert parsed["component"] == "Games/Show"
    assert parsed["props"]["matchInfo"]["ppr_01"] == 99.5


def test_extract_inertia_page_json_missing_raises() -> None:
    with pytest.raises(ValueError):
        extract_inertia_page_json("<html><body>No inertia script</body></html>")


def test_parse_recap_payload_and_sqlite_checkpoint(tmp_path: Path) -> None:
    page_json = {
        "component": "Games/Show",
        "props": {
            "matchInfo": {
                "tournament_id": "pdcuko25",
                "competition_title": "UK Open",
                "event_title": "UK Open 2025",
                "match_winner": 0,
                "ppr_01": 100.2,
                "total_01_darts_thrown": 45,
                "tournament_match": {
                    "round": "T2",
                    "competitor_home_id": "h1",
                    "competitor_away_id": "a1",
                },
                "opponents": [
                    {"name": "Player A", "ppr": 102.5, "score": 1},
                    {"name": "Player B", "ppr": 97.8, "score": 0},
                ],
            },
            "segments": {
                "": [
                    [
                        {
                            "set_index": 1,
                            "set_game_number": 1,
                            "winner_index": 0,
                            "starting_opponent_index": 0,
                            "cork_winner": 0,
                            "duration": "01:12",
                            "out_format": "DO",
                            "is_nine_darter": False,
                            "home": {
                                "ppr": 105.0,
                                "darts_thrown": 14,
                                "ending_points": 40,
                            },
                            "away": {
                                "ppr": 95.0,
                                "darts_thrown": None,
                                "ending_points": None,
                            },
                            "turns": [
                                {
                                    "home": {
                                        "opponent_index": 0,
                                        "is_starting_opponent": True,
                                        "won_cork": True,
                                        "turn_score": 180,
                                        "current_score": 321,
                                        "notable": "180",
                                        "color": "180",
                                    },
                                    "away": {
                                        "opponent_index": 1,
                                        "is_starting_opponent": False,
                                        "won_cork": False,
                                        "turn_score": 100,
                                        "current_score": 401,
                                        "notable": "100",
                                        "color": "TON",
                                    },
                                }
                            ],
                        }
                    ]
                ]
            },
        },
    }

    parsed = parse_recap_payload(mi="test_mi_001", page_json=page_json)
    assert parsed.mi == "test_mi_001"
    assert parsed.tournament_id == "pdcuko25"
    assert len(parsed.legs) == 1
    assert parsed.total_turns == 2

    db_path = tmp_path / "test.db"
    with RecapStorage(db_path) as storage:
        assert storage.get_fetched_mis() == set()
        storage.save_recap(parsed)
        assert storage.get_fetched_mis() == {"test_mi_001"}
        stats = storage.get_stats()
        assert stats == {"tournaments": 0, "matches": 1, "legs": 1, "turns": 2}

        # Idempotent re-save should not duplicate legs or turns
        storage.save_recap(parsed)
        assert storage.get_stats() == {"tournaments": 0, "matches": 1, "legs": 1, "turns": 2}
