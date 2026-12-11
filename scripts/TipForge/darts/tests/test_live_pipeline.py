"""Unit and integration tests for the live SofaScore + TippmixPro + Evaluator + Notifier pipeline."""

from __future__ import annotations

from pathlib import Path
import tempfile

from live.evaluator import LiveEvaluator, append_live_log, normalize_player_name
from live.notifier import AlertTracker, dispatch_alerts
from live.sofascore_live import classify_turn_phase, parse_event_state, parse_point_by_point
from live.tippmix_live import TippmixMatchOdds


def test_classify_turn_phase_szeles_boundaries() -> None:
    assert classify_turn_phase(501) == "tomegeles"
    assert classify_turn_phase(241) == "tomegeles"
    assert classify_turn_phase(240) == "setup"
    assert classify_turn_phase(131) == "setup"
    assert classify_turn_phase(130) == "kiszallo"
    assert classify_turn_phase(41) == "kiszallo"
    assert classify_turn_phase(40) == "befejezes"
    assert classify_turn_phase(2) == "befejezes"


def test_parse_point_by_point_and_reverse_order() -> None:
    pbp = {
        "pointByPoint": [
            {
                "set": 1,
                "legs": [
                    {
                        "leg": 1,
                        "points": [
                            {"homePoint": 501, "awayPoint": 361, "isHome": False},
                            {"homePoint": 401, "awayPoint": 361, "isHome": True},
                            {"homePoint": 401, "awayPoint": 221, "isHome": False},
                            {"homePoint": 261, "awayPoint": 221, "isHome": True},
                            {"homePoint": 261, "awayPoint": 121, "isHome": False},
                            {"homePoint": 161, "awayPoint": 121, "isHome": True},
                            {"homePoint": 161, "awayPoint": 0, "isHome": False},
                        ],
                        "score": {"homeScore": 0, "awayScore": 1},
                    }
                ],
            }
        ]
    }
    turns, h_stats, a_stats, completed_legs, h_legs, a_legs = parse_point_by_point(pbp)
    assert completed_legs == 1
    assert h_legs == 0 and a_legs == 1
    assert h_stats.visits == 3
    assert a_stats.visits == 4
    assert a_stats.total_points == 501
    assert round(a_stats.live_ppr, 2) == round(501 / 4, 2)
    assert len(turns) == 7

    # Reversed order should produce the exact same result
    pbp_rev = {
        "pointByPoint": [
            {
                "set": 1,
                "legs": [
                    {
                        "leg": 1,
                        "points": list(reversed(pbp["pointByPoint"][0]["legs"][0]["points"])),
                        "score": {"homeScore": 0, "awayScore": 1},
                    }
                ],
            }
        ]
    }
    turns_r, h_r, a_r, comp_r, _, _ = parse_point_by_point(pbp_rev)
    assert comp_r == 1
    assert len(turns_r) == 7
    assert h_r.total_points == h_stats.total_points
    assert a_r.total_points == a_stats.total_points


def test_evaluator_name_matching_edges_and_comeback() -> None:
    assert normalize_player_name("Littler, Luke") == "luke littler"
    assert normalize_player_name("Van Gerwen, Michael") == "michael van gerwen"

    ev_json = {
        "id": 999001,
        "homeTeam": {"name": "Luke Littler"},
        "awayTeam": {"name": "Michael van Gerwen"},
        "tournament": {"name": "PDC World Championship"},
        "status": {"type": "inprogress", "description": "In progress"},
        "homeScore": {"current": 0, "period1": 1},
        "awayScore": {"current": 0, "period1": 2},
    }
    # Home scores heavily in tomegeles/setup but trails 1-2 in legs -> Balszerencsés tömegelő
    pbp_json = {
        "pointByPoint": [
            {
                "set": 1,
                "legs": [
                    {
                        "leg": 1,
                        "points": [
                            {"homePoint": 321, "awayPoint": 501, "isHome": True},  # 180!
                            {"homePoint": 321, "awayPoint": 441, "isHome": False},  # 60
                            {"homePoint": 181, "awayPoint": 441, "isHome": True},  # 140!
                            {"homePoint": 181, "awayPoint": 381, "isHome": False},  # 60
                        ],
                        "score": {"homeScore": 1, "awayScore": 2},
                    }
                ],
            }
        ]
    }
    state = parse_event_state(ev_json, pbp_json)
    evaluator = LiveEvaluator(priors_path=Path("nonexistent_priors.json"), models_path=Path("nonexistent_models.json"))

    # Reversed order on TippmixPro should still match and align odds
    tm_odds = [
        TippmixMatchOdds(
            home_player="van Gerwen, Michael",
            away_player="Littler, Luke",
            home_odds=1.55,
            away_odds=2.45,
            is_live=True,
        )
    ]
    res = evaluator.evaluate_event(state, tippmix_matches=tm_odds)
    assert res.home_odds == 2.45
    assert res.away_odds == 1.55
    assert res.comeback_flag == "HOME: Balszerencsés tömegelő"
    assert res.edge_home is not None and res.edge_home > 0.05

    with tempfile.TemporaryDirectory() as tmp:
        log_file = Path(tmp) / "live_odds_log.csv"
        written = append_live_log([res], log_path=log_file)
        assert written == 1
        assert log_file.exists()
        content = log_file.read_text(encoding="utf-8")
        assert "Luke Littler" in content


def test_alert_tracker_deduplication() -> None:
    tracker = AlertTracker(cooldown_seconds=300.0)
    ev_json = {
        "id": 777,
        "homeTeam": {"name": "Player A"},
        "awayTeam": {"name": "Player B"},
        "tournament": {"name": "Test"},
        "status": {"type": "inprogress"},
        "homeScore": {"current": 0, "period1": 1},
        "awayScore": {"current": 0, "period1": 0},
    }
    state = parse_event_state(ev_json, {})
    evaluator = LiveEvaluator(priors_path=Path("nonexistent.json"), models_path=Path("nonexistent.json"))
    res = evaluator.evaluate_event(
        state,
        tippmix_matches=[TippmixMatchOdds("Player A", "Player B", home_odds=2.50, away_odds=1.50)],
    )

    sent1 = dispatch_alerts([res], tracker=tracker, min_edge=0.05, dry_run=True)
    sent2 = dispatch_alerts([res], tracker=tracker, min_edge=0.05, dry_run=True)
    assert len(sent1) == 1
    assert len(sent2) == 0  # Deduplicated for same (event_id, side, leg_count)
