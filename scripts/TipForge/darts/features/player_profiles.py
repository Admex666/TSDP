"""Strictly leakage-free pre-match player profile builder.

Processes DartConnect matches in strict chronological order, extracting
empirical-Bayes shrunk pre-match profiles for both players *before* updating
player and field-prior state with that match's legs and turns.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
from typing import Any

import pandas as pd

import config
from scrapers.oddsportal_darts import normalize_dartconnect_name

SCORING_BIN_KEYS: tuple[str, ...] = (
    "0",
    "1_59",
    "60_99",
    "100_139",
    "140_179",
    "180",
)
DO_KEYS: tuple[str, ...] = ("DO (1)", "DO (2)", "DO (3)")

# Domain defaults used only when the running field prior has 0 observations
# (i.e. before the very first match in the database).
_DEFAULT_PPR: float = 90.0
_DEFAULT_SCORING_BINS: dict[str, float] = {
    "0": 0.01,
    "1_59": 0.24,
    "60_99": 0.35,
    "100_139": 0.26,
    "140_179": 0.11,
    "180": 0.03,
}
_DEFAULT_SCORING_MEAN: float = 90.0
_DEFAULT_SCORING_STD: float = 35.0
_DEFAULT_CO_LE40: float = 0.40
_DEFAULT_CO_41_100: float = 0.20
_DEFAULT_CO_101_170: float = 0.05
_DEFAULT_DO_PROBS: dict[str, float] = {
    "DO (1)": 0.25,
    "DO (2)": 0.35,
    "DO (3)": 0.40,
}
_DEFAULT_P_HOLD: float = 0.60


@dataclass(slots=True)
class PlayerProfile:
    """Pre-match player skill and contextual profile (contract for leg_simulator)."""

    player_key: str
    matches_played: int
    legs_played: int
    ema_ppr: float
    scoring_bins: dict[str, float]
    scoring_mean: float
    scoring_std: float
    checkout_rate_le40: float
    checkout_rate_41_100: float
    checkout_rate_101_170: float
    do_probs: dict[str, float]
    p_hold_est: float
    stage_factor: float
    same_day_matches: int
    pressure_ppr_delta: float


@dataclass(slots=True)
class _RunningStats:
    """Mutable accumulator shared by both per-player state and global field prior."""

    matches_played: int = 0
    legs_played: int = 0
    ema_ppr: float | None = None

    # Scoring visits (score_before > 170)
    scoring_visits: int = 0
    scoring_sum: float = 0.0
    scoring_sum_sq: float = 0.0
    scoring_bin_counts: dict[str, int] = field(
        default_factory=lambda: {k: 0 for k in SCORING_BIN_KEYS}
    )

    # Checkout zones (score_before <= 170)
    co_le40_att: int = 0
    co_le40_hit: int = 0
    co_41_100_att: int = 0
    co_41_100_hit: int = 0
    co_101_170_att: int = 0
    co_101_170_hit: int = 0

    # Winning double-out dart distribution
    do_counts: dict[str, int] = field(
        default_factory=lambda: {k: 0 for k in DO_KEYS}
    )

    # Hold rate (starting_opponent_index == winner_index)
    legs_started: int = 0
    legs_held: int = 0

    # Stage (TV vs Floor) PPR tracking
    tv_legs: int = 0
    tv_ppr_sum: float = 0.0
    floor_legs: int = 0
    floor_ppr_sum: float = 0.0

    # Pressure tracking (opponent entering score <= 170 vs > 170)
    pressure_turns: int = 0
    pressure_score_sum: float = 0.0
    non_pressure_turns: int = 0
    non_pressure_score_sum: float = 0.0

    # Same-day match counter: date_str -> count
    daily_match_counts: dict[str, int] = field(default_factory=dict)


def canonical_player_key(name: str) -> str:
    """Canonicalize a DartConnect player name for profile lookup."""
    return normalize_dartconnect_name(name)


def _is_tv_tournament(tournament_id: str | None, competition_title: str | None) -> bool:
    """Classify a tournament as TV stage (True) or Floor (False)."""
    tid = (tournament_id or "").lower()
    comp = (competition_title or "").lower()
    if "pdcpc" in tid or "players championship" in comp:
        return False
    return True


def _parse_match_datetime(
    mi: str,
    match_start_date: str | None,
    raw_match_info_json: str | None,
) -> tuple[datetime, str]:
    """Extract a deterministic UTC-naive datetime and YYYY-MM-DD date string."""
    # 1. Direct ISO datetime in match_start_date (common in synthetic test DBs)
    if match_start_date:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(match_start_date.strip(), fmt)
                return dt, dt.strftime("%Y-%m-%d")
            except ValueError:
                pass

    # 2. DartConnect server_match_start_date + match_start_date time
    if raw_match_info_json:
        try:
            info = json.loads(raw_match_info_json)
            server_date = info.get("server_match_start_date")
            if server_date:
                # Format: "Wed, 10-Sep-2025"
                date_part = server_date.split(",", 1)[-1].strip()
                time_part = (match_start_date or "12:00 AM").strip()
                try:
                    dt = datetime.strptime(f"{date_part} {time_part}", "%d-%b-%Y %I:%M %p")
                    return dt, dt.strftime("%Y-%m-%d")
                except ValueError:
                    try:
                        dt = datetime.strptime(date_part, "%d-%b-%Y")
                        return dt, dt.strftime("%Y-%m-%d")
                    except ValueError:
                        pass
        except (json.JSONDecodeError, TypeError):
            pass

    # 3. MongoDB ObjectId timestamp (first 8 hex chars of `mi`)
    if len(mi) >= 8:
        try:
            epoch = int(mi[:8], 16)
            dt = datetime.fromtimestamp(epoch, tz=timezone.utc).replace(tzinfo=None)
            return dt, dt.strftime("%Y-%m-%d")
        except ValueError:
            pass

    return datetime.min, "1970-01-01"


def _scoring_bin(turn_score: int) -> str:
    if turn_score <= 0:
        return "0"
    if turn_score < 60:
        return "1_59"
    if turn_score < 100:
        return "60_99"
    if turn_score < 140:
        return "100_139"
    if turn_score < 180:
        return "140_179"
    return "180"


def _normalize_probs(probs: dict[str, float]) -> dict[str, float]:
    total = sum(probs.values())
    if total <= 0.0:
        n = len(probs)
        return {k: 1.0 / n for k in probs}
    return {k: v / total for k, v in probs.items()}


def _shrink(raw: float, count: int, prior: float, k: int) -> float:
    if count <= 0:
        return prior
    if k <= 0:
        return raw
    w = count / (count + k)
    return w * raw + (1.0 - w) * prior


def _compute_field_prior(field_stats: _RunningStats) -> dict[str, Any]:
    """Compute current global field prior from strictly pre-match observations."""
    ppr = field_stats.ema_ppr if field_stats.ema_ppr is not None else _DEFAULT_PPR

    if field_stats.scoring_visits > 0:
        n = field_stats.scoring_visits
        mean = field_stats.scoring_sum / n
        var = max(0.0, (field_stats.scoring_sum_sq / n) - (mean * mean))
        std = math.sqrt(var) if var > 0.0 else _DEFAULT_SCORING_STD
        bins = _normalize_probs(
            {k: field_stats.scoring_bin_counts[k] / n for k in SCORING_BIN_KEYS}
        )
    else:
        mean = _DEFAULT_SCORING_MEAN
        std = _DEFAULT_SCORING_STD
        bins = dict(_DEFAULT_SCORING_BINS)

    co_le40 = (
        field_stats.co_le40_hit / field_stats.co_le40_att
        if field_stats.co_le40_att > 0
        else _DEFAULT_CO_LE40
    )
    co_41_100 = (
        field_stats.co_41_100_hit / field_stats.co_41_100_att
        if field_stats.co_41_100_att > 0
        else _DEFAULT_CO_41_100
    )
    co_101_170 = (
        field_stats.co_101_170_hit / field_stats.co_101_170_att
        if field_stats.co_101_170_att > 0
        else _DEFAULT_CO_101_170
    )

    do_total = sum(field_stats.do_counts.values())
    if do_total > 0:
        do_probs = _normalize_probs(
            {k: field_stats.do_counts[k] / do_total for k in DO_KEYS}
        )
    else:
        do_probs = dict(_DEFAULT_DO_PROBS)

    p_hold = (
        field_stats.legs_held / field_stats.legs_started
        if field_stats.legs_started > 0
        else _DEFAULT_P_HOLD
    )

    if field_stats.pressure_turns > 0 and field_stats.non_pressure_turns > 0:
        pressure_delta = (
            field_stats.pressure_score_sum / field_stats.pressure_turns
            - field_stats.non_pressure_score_sum / field_stats.non_pressure_turns
        )
    else:
        pressure_delta = 0.0

    return {
        "ppr": ppr,
        "scoring_bins": bins,
        "scoring_mean": mean,
        "scoring_std": std,
        "co_le40": co_le40,
        "co_41_100": co_41_100,
        "co_101_170": co_101_170,
        "do_probs": do_probs,
        "p_hold": p_hold,
        "pressure_delta": pressure_delta,
    }


def _extract_profile(
    player_key: str,
    stats: _RunningStats,
    prior: dict[str, Any],
    shrinkage_legs: int,
    match_date_str: str | None,
    is_tv: bool,
) -> PlayerProfile:
    """Build a shrunk PlayerProfile from current pre-match player state."""
    legs_n = stats.legs_played

    raw_ppr = stats.ema_ppr if stats.ema_ppr is not None else prior["ppr"]
    ema_ppr = _shrink(raw_ppr, legs_n, prior["ppr"], shrinkage_legs)

    if stats.scoring_visits > 0:
        sv_n = stats.scoring_visits
        raw_mean = stats.scoring_sum / sv_n
        raw_var = max(0.0, (stats.scoring_sum_sq / sv_n) - (raw_mean * raw_mean))
        raw_std = math.sqrt(raw_var)
        raw_bins = {k: stats.scoring_bin_counts[k] / sv_n for k in SCORING_BIN_KEYS}
    else:
        raw_mean = prior["scoring_mean"]
        raw_std = prior["scoring_std"]
        raw_bins = prior["scoring_bins"]

    scoring_mean = _shrink(raw_mean, legs_n, prior["scoring_mean"], shrinkage_legs)
    scoring_std = _shrink(raw_std, legs_n, prior["scoring_std"], shrinkage_legs)
    scoring_bins = _normalize_probs(
        {
            k: _shrink(raw_bins[k], legs_n, prior["scoring_bins"][k], shrinkage_legs)
            for k in SCORING_BIN_KEYS
        }
    )

    co_le40 = _shrink(
        stats.co_le40_hit / stats.co_le40_att if stats.co_le40_att > 0 else prior["co_le40"],
        stats.co_le40_att,
        prior["co_le40"],
        shrinkage_legs,
    )
    co_41_100 = _shrink(
        stats.co_41_100_hit / stats.co_41_100_att
        if stats.co_41_100_att > 0
        else prior["co_41_100"],
        stats.co_41_100_att,
        prior["co_41_100"],
        shrinkage_legs,
    )
    co_101_170 = _shrink(
        stats.co_101_170_hit / stats.co_101_170_att
        if stats.co_101_170_att > 0
        else prior["co_101_170"],
        stats.co_101_170_att,
        prior["co_101_170"],
        shrinkage_legs,
    )

    do_total = sum(stats.do_counts.values())
    raw_do = (
        {k: stats.do_counts[k] / do_total for k in DO_KEYS}
        if do_total > 0
        else prior["do_probs"]
    )
    do_probs = _normalize_probs(
        {
            k: _shrink(raw_do[k], do_total, prior["do_probs"][k], shrinkage_legs)
            for k in DO_KEYS
        }
    )

    raw_hold = (
        stats.legs_held / stats.legs_started
        if stats.legs_started > 0
        else prior["p_hold"]
    )
    p_hold_est = _shrink(raw_hold, stats.legs_started, prior["p_hold"], shrinkage_legs)

    stage_factor = 1.0
    if is_tv and stats.tv_legs > 0 and stats.floor_legs > 0:
        tv_avg = stats.tv_ppr_sum / stats.tv_legs
        floor_avg = stats.floor_ppr_sum / stats.floor_legs
        if floor_avg > 0.0:
            raw_ratio = max(0.85, min(1.15, tv_avg / floor_avg))
            stage_factor = _shrink(
                raw_ratio, min(stats.tv_legs, stats.floor_legs), 1.0, shrinkage_legs
            )

    if stats.pressure_turns > 0 and stats.non_pressure_turns > 0:
        raw_delta = (
            stats.pressure_score_sum / stats.pressure_turns
            - stats.non_pressure_score_sum / stats.non_pressure_turns
        )
        pressure_n = min(stats.pressure_turns, stats.non_pressure_turns)
    else:
        raw_delta = prior["pressure_delta"]
        pressure_n = 0
    pressure_ppr_delta = _shrink(
        raw_delta, pressure_n, prior["pressure_delta"], shrinkage_legs
    )

    same_day = (
        stats.daily_match_counts.get(match_date_str, 0)
        if match_date_str is not None
        else 0
    )

    return PlayerProfile(
        player_key=player_key,
        matches_played=stats.matches_played,
        legs_played=legs_n,
        ema_ppr=ema_ppr,
        scoring_bins=scoring_bins,
        scoring_mean=scoring_mean,
        scoring_std=scoring_std,
        checkout_rate_le40=co_le40,
        checkout_rate_41_100=co_41_100,
        checkout_rate_101_170=co_101_170,
        do_probs=do_probs,
        p_hold_est=p_hold_est,
        stage_factor=stage_factor,
        same_day_matches=same_day,
        pressure_ppr_delta=pressure_ppr_delta,
    )


def _update_stats_from_leg(
    home_stats: _RunningStats,
    away_stats: _RunningStats,
    field_stats: _RunningStats,
    leg: tuple[int, int | None, int | None, float | None, float | None],
    leg_turns: list[tuple[int, str, int | None, int | None, str | None]],
    is_tv: bool,
) -> None:
    """Update player and field accumulators for a single completed leg."""
    _, winner_idx, starter_idx, home_leg_ppr, away_leg_ppr = leg

    for p_stats, leg_ppr, p_idx in (
        (home_stats, home_leg_ppr, 0),
        (away_stats, away_leg_ppr, 1),
    ):
        p_stats.legs_played += 1
        field_stats.legs_played += 1
        if leg_ppr is not None:
            if is_tv:
                p_stats.tv_legs += 1
                p_stats.tv_ppr_sum += leg_ppr
            else:
                p_stats.floor_legs += 1
                p_stats.floor_ppr_sum += leg_ppr
        if starter_idx is not None and starter_idx == p_idx:
            p_stats.legs_started += 1
            field_stats.legs_started += 1
            if winner_idx == starter_idx:
                p_stats.legs_held += 1
                field_stats.legs_held += 1

    # Track opponent's latest remaining score for pressure detection.
    opp_score: dict[str, int] = {"home": 501, "away": 501}
    ordered_turns = sorted(
        leg_turns,
        key=lambda t: (
            t[0],
            0 if ((starter_idx == 0 and t[1] == "home") or (starter_idx == 1 and t[1] == "away")) else 1,
        ),
    )

    for _, side, turn_score, current_score, notable in ordered_turns:
        if turn_score is None or current_score is None:
            continue

        target = home_stats if side == "home" else away_stats
        other_side = "away" if side == "home" else "home"
        opp_rem = opp_score[other_side]

        if opp_rem <= 170:
            target.pressure_turns += 1
            target.pressure_score_sum += turn_score
            field_stats.pressure_turns += 1
            field_stats.pressure_score_sum += turn_score
        else:
            target.non_pressure_turns += 1
            target.non_pressure_score_sum += turn_score
            field_stats.non_pressure_turns += 1
            field_stats.non_pressure_score_sum += turn_score

        score_before = current_score + turn_score
        if score_before > 170:
            b = _scoring_bin(turn_score)
            for s in (target, field_stats):
                s.scoring_visits += 1
                s.scoring_sum += turn_score
                s.scoring_sum_sq += turn_score * turn_score
                s.scoring_bin_counts[b] += 1
        else:
            hit = 1 if current_score == 0 else 0
            if score_before <= 40:
                for s in (target, field_stats):
                    s.co_le40_att += 1
                    s.co_le40_hit += hit
            elif score_before <= 100:
                for s in (target, field_stats):
                    s.co_41_100_att += 1
                    s.co_41_100_hit += hit
            else:
                for s in (target, field_stats):
                    s.co_101_170_att += 1
                    s.co_101_170_hit += hit

        if notable in DO_KEYS:
            target.do_counts[notable] += 1
            field_stats.do_counts[notable] += 1

        opp_score[side] = current_score


def _update_match_ppr_and_counts(
    stats: _RunningStats,
    match_ppr: float | None,
    match_date_str: str,
    ema_alpha: float,
) -> None:
    if match_ppr is not None:
        if stats.ema_ppr is None:
            stats.ema_ppr = match_ppr
        else:
            stats.ema_ppr = ema_alpha * match_ppr + (1.0 - ema_alpha) * stats.ema_ppr
    stats.matches_played += 1
    stats.daily_match_counts[match_date_str] = (
        stats.daily_match_counts.get(match_date_str, 0) + 1
    )


def _flatten_profile(prefix: str, p: PlayerProfile) -> dict[str, Any]:
    return {
        f"{prefix}_matches_played": p.matches_played,
        f"{prefix}_legs_played": p.legs_played,
        f"{prefix}_ema_ppr": p.ema_ppr,
        f"{prefix}_scoring_mean": p.scoring_mean,
        f"{prefix}_scoring_std": p.scoring_std,
        f"{prefix}_bin_0": p.scoring_bins["0"],
        f"{prefix}_bin_1_59": p.scoring_bins["1_59"],
        f"{prefix}_bin_60_99": p.scoring_bins["60_99"],
        f"{prefix}_bin_100_139": p.scoring_bins["100_139"],
        f"{prefix}_bin_140_179": p.scoring_bins["140_179"],
        f"{prefix}_bin_180": p.scoring_bins["180"],
        f"{prefix}_checkout_rate_le40": p.checkout_rate_le40,
        f"{prefix}_checkout_rate_41_100": p.checkout_rate_41_100,
        f"{prefix}_checkout_rate_101_170": p.checkout_rate_101_170,
        f"{prefix}_do_1": p.do_probs["DO (1)"],
        f"{prefix}_do_2": p.do_probs["DO (2)"],
        f"{prefix}_do_3": p.do_probs["DO (3)"],
        f"{prefix}_p_hold_est": p.p_hold_est,
        f"{prefix}_stage_factor": p.stage_factor,
        f"{prefix}_same_day_matches": p.same_day_matches,
        f"{prefix}_pressure_ppr_delta": p.pressure_ppr_delta,
    }


def build_prematch_dataset(
    db_path: Path | str = config.DEFAULT_DB_PATH,
    ema_alpha: float = 0.15,
    shrinkage_legs: int = 100,
) -> tuple[pd.DataFrame, dict[str, PlayerProfile]]:
    """Build strictly chronological pre-match features and latest player profiles."""
    conn = sqlite3.connect(Path(db_path))
    try:
        matches_rows = conn.execute(
            """
            SELECT mi, tournament_id, competition_title, home_name, away_name,
                   home_score, away_score, home_ppr, away_ppr, match_winner,
                   match_start_date, raw_match_info_json
            FROM matches
            """
        ).fetchall()

        legs_by_mi: dict[str, list[tuple[int, int | None, int | None, float | None, float | None]]] = defaultdict(list)
        for row in conn.execute(
            """
            SELECT id, mi, winner_index, starting_opponent_index, home_ppr, away_ppr
            FROM legs
            ORDER BY id
            """
        ):
            legs_by_mi[row[1]].append((row[0], row[2], row[3], row[4], row[5]))

        turns_by_leg: dict[int, list[tuple[int, str, int | None, int | None, str | None]]] = defaultdict(list)
        for row in conn.execute(
            """
            SELECT leg_id, turn_number, side, turn_score, current_score, notable
            FROM turns
            ORDER BY id
            """
        ):
            turns_by_leg[row[0]].append((row[1], row[2], row[3], row[4], row[5]))
    finally:
        conn.close()

    enriched_matches = []
    for row in matches_rows:
        dt, date_str = _parse_match_datetime(row[0], row[10], row[11])
        enriched_matches.append((dt, row[0], date_str, row))
    enriched_matches.sort(key=lambda item: (item[0], item[1]))

    player_states: dict[str, _RunningStats] = {}
    field_stats = _RunningStats()
    records: list[dict[str, Any]] = []

    for dt, mi, date_str, row in enriched_matches:
        (
            _,
            tournament_id,
            competition_title,
            home_name,
            away_name,
            home_score,
            away_score,
            home_ppr,
            away_ppr,
            match_winner,
            _,
            _,
        ) = row

        home_key = canonical_player_key(home_name or "")
        away_key = canonical_player_key(away_name or "")
        home_state = player_states.setdefault(home_key, _RunningStats())
        away_state = player_states.setdefault(away_key, _RunningStats())

        is_tv = _is_tv_tournament(tournament_id, competition_title)
        prior = _compute_field_prior(field_stats)

        # Extract strictly pre-match profiles BEFORE updating with this match.
        home_profile = _extract_profile(
            home_key, home_state, prior, shrinkage_legs, date_str, is_tv
        )
        away_profile = _extract_profile(
            away_key, away_state, prior, shrinkage_legs, date_str, is_tv
        )

        if match_winner is not None:
            home_win = int(match_winner == 0)
        elif home_score is not None and away_score is not None:
            home_win = int(home_score > away_score)
        else:
            home_win = 0

        rec: dict[str, Any] = {
            "mi": mi,
            "tournament_id": tournament_id,
            "match_date": date_str,
            "match_timestamp": dt,
            "is_tv": is_tv,
            "home_name": home_name,
            "away_name": away_name,
            "home_key": home_key,
            "away_key": away_key,
            "home_score": home_score,
            "away_score": away_score,
            "home_win": home_win,
            "home_profile": home_profile,
            "away_profile": away_profile,
        }
        rec.update(_flatten_profile("home", home_profile))
        rec.update(_flatten_profile("away", away_profile))
        records.append(rec)

        # Post-match state updates
        for leg in legs_by_mi.get(mi, ()):
            _update_stats_from_leg(
                home_state, away_state, field_stats, leg, turns_by_leg.get(leg[0], []), is_tv
            )

        _update_match_ppr_and_counts(home_state, home_ppr, date_str, ema_alpha)
        _update_match_ppr_and_counts(away_state, away_ppr, date_str, ema_alpha)
        for ppr_val in (home_ppr, away_ppr):
            if ppr_val is not None:
                if field_stats.ema_ppr is None:
                    field_stats.ema_ppr = ppr_val
                else:
                    field_stats.ema_ppr = (
                        ema_alpha * ppr_val + (1.0 - ema_alpha) * field_stats.ema_ppr
                    )
        field_stats.matches_played += 1

    latest_prior = _compute_field_prior(field_stats)
    latest_profiles: dict[str, PlayerProfile] = {
        key: _extract_profile(
            key, state, latest_prior, shrinkage_legs, match_date_str=None, is_tv=True
        )
        for key, state in player_states.items()
    }

    return pd.DataFrame(records), latest_profiles
