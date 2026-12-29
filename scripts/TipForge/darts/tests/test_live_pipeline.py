"""Unit and integration tests for the live SofaScore + TippmixPro + Evaluator + Notifier pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile

from live.evaluator import LiveEvaluator, append_live_log, append_set_odds_log, normalize_player_name
from live.notifier import AlertTracker, dispatch_alerts
from live.paper_trader import record_paper_bets
from live.sofascore_live import classify_turn_phase, parse_event_state, parse_point_by_point
from live.tippmix_live import TippmixMatchOdds, TippmixScrapeResult, TippmixSetOdds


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

    sent1 = dispatch_alerts([res], tracker=tracker, min_edge=0.05, dry_run=True, skip_flagged=False)
    sent2 = dispatch_alerts([res], tracker=tracker, min_edge=0.05, dry_run=True, skip_flagged=False)
    assert len(sent1) == 1
    assert len(sent2) == 0  # Deduplicated for same (event_id, side, leg_count)


def test_snapshot_cullen_morris_cumulative_legs_d3() -> None:
    snap_dir = Path("data/live/snapshots/2026-12-11_cullen-morris")
    ev_json = json.loads((snap_dir / "sofascore_event_17642407.json").read_text(encoding="utf-8"))
    pbp_json = json.loads((snap_dir / "sofascore_point_by_point_17642407.json").read_text(encoding="utf-8"))

    state = parse_event_state(ev_json, pbp_json)
    assert state.home_sets == 2
    assert state.away_sets == 0
    assert state.home_legs == 6
    assert state.away_legs == 3
    assert state.total_legs_completed == 9

    # Without point-by-point, period1 + period2 should still accumulate across sets
    state_no_pbp = parse_event_state(ev_json, None)
    assert state_no_pbp.home_legs == 6
    assert state_no_pbp.away_legs == 2


def test_player_prior_lookup_d2() -> None:
    evaluator = LiveEvaluator()
    cullen_prior, cullen_ok = evaluator.get_player_prior_with_status("Joe Cullen")
    morris_prior, morris_ok = evaluator.get_player_prior_with_status("Tommy Morris")
    mvg_prior, mvg_ok = evaluator.get_player_prior_with_status("Michael van Gerwen")
    littler_prior, littler_ok = evaluator.get_player_prior_with_status("Littler, Luke")
    unk_prior, unk_ok = evaluator.get_player_prior_with_status("Unknown Qualifier XYZ")

    assert cullen_ok and 88.0 < cullen_prior["ema_ppr"] < 89.0
    assert morris_ok and 73.0 < morris_prior["ema_ppr"] < 74.0
    assert mvg_ok and mvg_prior["ema_ppr"] > 95.0
    assert littler_ok and littler_prior["ema_ppr"] > 100.0
    assert not unk_ok and unk_prior["ema_ppr"] == 82.0

    # Synthetic surname collision check: bare "Smith" must not silently merge two Smiths
    with tempfile.TemporaryDirectory() as tmp:
        priors_file = Path(tmp) / "priors.json"
        priors_file.write_text(
            json.dumps(
                {
                    "players": {
                        "john smith": {"ema_ppr": 70.0, "tier": "wdf", "matches_played": 5},
                        "michael smith": {"ema_ppr": 95.0, "tier": "pdc", "matches_played": 40},
                    }
                }
            ),
            encoding="utf-8",
        )
        ev = LiveEvaluator(priors_path=priors_file, models_path=Path("nonexistent_models.json"))
        _, bare_ok = ev.get_player_prior_with_status("Smith")
        m_prior, m_ok = ev.get_player_prior_with_status("M. Smith")
        assert not bare_ok
        assert m_ok and m_prior["ema_ppr"] == 95.0


def test_cached_by_leg_model_scoring_and_fallback_clamp_d1_d5() -> None:
    # 1. Verify synthetic by_leg + unified scoring uses abs_leg_diff and legs_played
    with tempfile.TemporaryDirectory() as tmp:
        models_file = Path(tmp) / "models.json"
        models_file.write_text(
            json.dumps(
                {
                    "by_leg": {
                        "4": {
                            "state_phase_ppr": {
                                "features": ["leg_diff", "abs_leg_diff", "legs_played", "live_match_ppr_diff"],
                                "intercept": 0.1,
                                "coef": [0.5, 0.2, -0.05, 0.0],
                                "scaler_mean": [0.0, 0.0, 0.0, 0.0],
                                "scaler_scale": [1.0, 1.0, 1.0, 1.0],
                            },
                            "state_ppr": {
                                "features": ["leg_diff"],
                                "intercept": 0.0,
                                "coef": [0.4],
                                "scaler_mean": [0.0],
                                "scaler_scale": [1.0],
                            },
                        }
                    },
                    "unified": {
                        "state_phase_ppr": {
                            "features": ["leg_diff"],
                            "intercept": 0.0,
                            "coef": [0.3],
                            "scaler_mean": [0.0],
                            "scaler_scale": [1.0],
                        },
                        "state_ppr": {
                            "features": ["leg_diff"],
                            "intercept": 0.0,
                            "coef": [0.3],
                            "scaler_mean": [0.0],
                            "scaler_scale": [1.0],
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        ev = LiveEvaluator(priors_path=Path("nonexistent_priors.json"), models_path=models_file)
        phase_diffs = {"tomegeles": 0.0, "setup": 0.0, "kiszallo": 0.0, "befejezes": 0.0}
        p_phase, p_ppr = ev._predict_probs(leg_diff=2, set_diff=1, total_legs=4, ppr_diff=0.0, phase_diffs=phase_diffs)
        expected_logit = 0.1 + 0.5 * 2 + 0.2 * 2 - 0.05 * 4  # 1.3
        expected_p = 1.0 / (1.0 + math.exp(-expected_logit))
        assert abs(p_phase - expected_p) < 1e-9
        assert abs(p_ppr - (1.0 / (1.0 + math.exp(-0.8)))) < 1e-9

        # Unified fallback when bucket "7" is absent
        p_uni_phase, _ = ev._predict_probs(leg_diff=1, set_diff=0, total_legs=7, ppr_diff=0.0, phase_diffs=phase_diffs)
        assert abs(p_uni_phase - (1.0 / (1.0 + math.exp(-0.3)))) < 1e-9

    # 2. Verify fallback logit clamping at [-3.5, 3.5]
    ev_fallback = LiveEvaluator(priors_path=Path("nonexistent_priors.json"), models_path=Path("nonexistent_models.json"))
    p_hi, _ = ev_fallback._predict_probs(
        leg_diff=10, set_diff=4, total_legs=14, ppr_diff=30.0,
        phase_diffs={"tomegeles": 20.0, "setup": 20.0, "kiszallo": 20.0, "befejezes": 20.0},
    )
    assert abs(p_hi - (1.0 / (1.0 + math.exp(-3.5)))) < 1e-9

    # 3. Verify real Cullen-Morris snapshot uses cached models + real priors
    snap_dir = Path("data/live/snapshots/2026-12-11_cullen-morris")
    ev_json = json.loads((snap_dir / "sofascore_event_17642407.json").read_text(encoding="utf-8"))
    pbp_json = json.loads((snap_dir / "sofascore_point_by_point_17642407.json").read_text(encoding="utf-8"))
    state = parse_event_state(ev_json, pbp_json)
    res = LiveEvaluator().evaluate_event(
        state,
        tippmix_matches=[TippmixMatchOdds("Joe Cullen", "Tommy Morris", home_odds=1.20, away_odds=4.30, is_live=True)],
    )
    assert res.home_prior_known and res.away_prior_known
    assert res.home_legs == 6 and res.away_legs == 3
    assert 0.80 < res.p_phase_home < 0.99


def test_record_paper_bets_cold_start_guard() -> None:
    ev_json_pre = {
        "id": 555001,
        "homeTeam": {"name": "Luke Littler"},
        "awayTeam": {"name": "Unknown Qualifier"},
        "tournament": {"name": "PDC World Championship"},
        "status": {"type": "notstarted"},
        "homeScore": {"current": 0},
        "awayScore": {"current": 0},
    }
    state_pre = parse_event_state(ev_json_pre, {})
    evaluator = LiveEvaluator()
    m_unknown_pre = evaluator.evaluate_event(
        state_pre,
        tippmix_matches=[TippmixMatchOdds("Luke Littler", "Unknown Qualifier", home_odds=1.05, away_odds=14.50)],
    )
    assert m_unknown_pre.home_prior_known and not m_unknown_pre.away_prior_known

    # Even if forced with a big edge, pre-match with unknown prior must be skipped
    m_unknown_pre.best_side = "AWAY"
    m_unknown_pre.best_edge = 0.25

    with tempfile.TemporaryDirectory() as tmp:
        bets_csv = Path(tmp) / "paper_bets.csv"
        assert record_paper_bets([m_unknown_pre], min_edge=0.05, path=bets_csv) == 0

        # Live match with unknown prior is still allowed
        m_unknown_pre.is_live = True
        assert record_paper_bets([m_unknown_pre], min_edge=0.05, path=bets_csv) == 1


def test_dispatch_alerts_skip_flagged_guard() -> None:
    evaluator = LiveEvaluator()
    ev_json = {
        "id": 888001,
        "homeTeam": {"name": "Luke Littler"},
        "awayTeam": {"name": "Michael van Gerwen"},
        "tournament": {"name": "PDC World Championship"},
        "status": {"type": "inprogress"},
        "homeScore": {"current": 0, "period1": 1},
        "awayScore": {"current": 0, "period1": 1},
    }
    state = parse_event_state(ev_json, {})
    clean_match = evaluator.evaluate_event(
        state,
        tippmix_matches=[TippmixMatchOdds("Luke Littler", "Michael van Gerwen", home_odds=2.20, away_odds=1.70, is_live=True)],
    )
    clean_match.best_side = "HOME"
    clean_match.best_edge = 0.12

    suspect_match = evaluator.evaluate_event(
        state,
        tippmix_matches=[TippmixMatchOdds("Luke Littler", "Michael van Gerwen", home_odds=10.0, away_odds=1.05, is_live=True)],
    )
    suspect_match.event_id = 888002
    suspect_match.best_side = "HOME"
    suspect_match.best_edge = 0.55

    missing_prior_match = evaluator.evaluate_event(
        state,
        tippmix_matches=[TippmixMatchOdds("Luke Littler", "Michael van Gerwen", home_odds=2.20, away_odds=1.70, is_live=True)],
    )
    missing_prior_match.event_id = 888003
    missing_prior_match.away_prior_known = False
    missing_prior_match.total_legs_completed = 0
    missing_prior_match.best_side = "HOME"
    missing_prior_match.best_edge = 0.12

    tracker = AlertTracker(cooldown_seconds=300.0)
    sent = dispatch_alerts([clean_match, suspect_match, missing_prior_match], tracker=tracker, min_edge=0.05, dry_run=True)
    assert len(sent) == 1
    assert "Luke Littler" in sent[0]


def test_set_odds_dataclass_and_append_log() -> None:
    res = TippmixScrapeResult(matches=[], ok=True, status="ok")
    assert res.set_odds == []

    sample = TippmixSetOdds(
        timestamp_utc="2026-12-29T20:25:00+00:00",
        home_player="Michael van Gerwen",
        away_player="Ryan Joyce",
        market_name="Ki nyeri? - 6. játszma",
        home_odds=2.75,
        away_odds=1.43,
        is_live=True,
        source_url="https://www.tippmixpro.hu/hu/fogadas/i/elo-esemenyek/45/darts/vilag/pdc-vb/michael-van-gerwen-ryan-joyce/323513334077923328",
    )
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "set_odds_log.csv"
        written = append_set_odds_log([sample], log_path=log_path)
        assert written == 1
        assert log_path.exists()
        text = log_path.read_text(encoding="utf-8")
        assert "Ki nyeri? - 6. játszma" in text
        assert "2.75" in text
