"""Self-contained live SofaScore darts client & point-by-point phase parser.

Uses ``tls_client`` with the verified Safari iOS 16.0 TLS fingerprint and headers
to avoid Cloudflare 403 blocks, with optional fallback to
``E:\\Data\\TSDP\\modules\\SofaScore_module.py`` when running locally.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime as dt
import math
from pathlib import Path
import sys
from typing import Any

SOFASCORE_BASE_URL = "https://www.sofascore.com/api/v1"
LIVE_EVENTS_URL = f"{SOFASCORE_BASE_URL}/sport/darts/events/live"
SCHEDULED_EVENTS_URL_FMT = f"{SOFASCORE_BASE_URL}/sport/darts/scheduled-events/{{date_str}}"
POINT_BY_POINT_URL_FMT = f"{SOFASCORE_BASE_URL}/event/{{event_id}}/point-by-point"

SAFARI_IOS_PROFILE = {
    "client_identifier": "safari_ios_16_0",
    "user_agent": (
        "Mozilla/5.0 (iPhone; CPU iPhone OS 16_5 like Mac OS X) "
        "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.5 Mobile/15E148 Safari/604.1"
    ),
}

# Széles kiszálló phase boundaries (ADR-003)
SZELES_TOMEGELES_MIN = 241
SZELES_SETUP_MIN = 131
SZELES_KISZALLO_MIN = 41
PHASE_ORDER: tuple[str, ...] = ("tomegeles", "setup", "kiszallo", "befejezes")
BOGEY_NUMBERS: frozenset[int] = frozenset({169, 168, 166, 165, 163, 162, 159})

# Fallback population reference stats (mean, std) aligned with Széles kiszálló PDC/WDF turns
DEFAULT_TURN_REF_STATS: dict[str, tuple[float, float]] = {
    "tom_eff": (79.5, 32.0),
    "tom_100": (0.31, 0.46),
    "tom_140": (0.11, 0.31),
    "tom_180": (0.02, 0.14),
    "tom_low": (0.04, 0.20),
    "tom_raw": (0.0, 0.85),
    "set_eff": (72.0, 30.0),
    "set_reach": (0.44, 0.50),
    "set_bogey": (0.94, 0.24),
    "set_raw": (0.0, 0.78),
    "kis_co": (0.18, 0.38),
    "kis_leave": (0.42, 0.49),
    "kis_raw": (0.0, 0.72),
    "bef_co": (0.36, 0.48),
    "bef_speed": (0.50, 0.35),
    "bef_raw": (0.0, 0.80),
}


def classify_turn_phase(prev_score: int) -> str:
    """Classify a turn into one of the 4 ``Széles kiszálló`` phases."""
    if prev_score >= SZELES_TOMEGELES_MIN:
        return "tomegeles"
    if prev_score >= SZELES_SETUP_MIN:
        return "setup"
    if prev_score >= SZELES_KISZALLO_MIN:
        return "kiszallo"
    return "befejezes"


def _clip(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _zscore(val: float, mean_std: tuple[float, float]) -> float:
    mean, std = mean_std
    if std <= 1e-9:
        return 0.0
    return (val - mean) / std


def score_single_turn(
    prev_score: int,
    turn_score: int,
    current_score: int,
    ref_stats: dict[str, tuple[float, float]] | None = None,
) -> tuple[str, float]:
    """Return ``(phase, turn_phase_score_0_100)`` for a single 3-dart visit."""
    stats = ref_stats or DEFAULT_TURN_REF_STATS
    phase = classify_turn_phase(prev_score)
    eff = float(max(0, turn_score))
    is_checkout = 1.0 if current_score == 0 else 0.0

    if phase == "tomegeles":
        is_100 = 1.0 if eff >= 100 else 0.0
        is_140 = 1.0 if eff >= 140 else 0.0
        is_180 = 1.0 if eff == 180 else 0.0
        is_low = 1.0 if eff <= 20 else 0.0
        raw = (
            0.50 * _zscore(eff, stats["tom_eff"])
            + 0.25 * _zscore(is_100, stats["tom_100"])
            + 0.15 * _zscore(is_140, stats["tom_140"])
            + 0.10 * _zscore(is_180, stats["tom_180"])
            - 0.15 * _zscore(is_low, stats["tom_low"])
        )
        z = _zscore(raw, stats["tom_raw"])
        return phase, _clip(50.0 + 15.0 * z, 0.0, 100.0)

    if phase == "setup":
        is_reach = 1.0 if current_score <= 100 else 0.0
        is_avoid_bogey = 0.0 if current_score in BOGEY_NUMBERS else 1.0
        raw = (
            0.40 * _zscore(eff, stats["set_eff"])
            + 0.40 * _zscore(is_reach, stats["set_reach"])
            + 0.20 * _zscore(is_avoid_bogey, stats["set_bogey"])
        )
        z = _zscore(raw, stats["set_raw"])
        return phase, _clip(50.0 + 15.0 * z, 0.0, 100.0)

    if phase == "kiszallo":
        is_leave_le40 = 1.0 if (0 < current_score <= 40) else 0.0
        raw = (
            0.65 * _zscore(is_checkout, stats["kis_co"])
            + 0.35 * _zscore(is_leave_le40, stats["kis_leave"])
        )
        z = _zscore(raw, stats["kis_raw"])
        return phase, _clip(50.0 + 15.0 * z, 0.0, 100.0)

    # befejezes (<= 40)
    do_speed = 0.67 if is_checkout > 0 else 0.0
    raw = (
        0.75 * _zscore(is_checkout, stats["bef_co"])
        + 0.25 * _zscore(do_speed, stats["bef_speed"])
    )
    z = _zscore(raw, stats["bef_raw"])
    return phase, _clip(50.0 + 15.0 * z, 0.0, 100.0)


@dataclass
class ParsedTurn:
    """Single 3-dart visit parsed from SofaScore point-by-point."""

    set_num: int
    leg_num: int
    side: str  # "home" | "away"
    prev_score: int
    turn_score: int
    current_score: int
    phase: str
    phase_score: float


@dataclass
class SideLiveStats:
    """Aggregated live statistics for one player in a match."""

    visits: int = 0
    total_points: int = 0
    total_darts: int = 0
    live_ppr: float = 0.0
    phase_counts: dict[str, int] = field(default_factory=lambda: {ph: 0 for ph in PHASE_ORDER})
    phase_sums: dict[str, float] = field(default_factory=lambda: {ph: 0.0 for ph in PHASE_ORDER})
    phase_means: dict[str, float] = field(default_factory=lambda: {ph: 50.0 for ph in PHASE_ORDER})


@dataclass
class SofaScoreEventState:
    """Normalized live or scheduled SofaScore darts match state."""

    event_id: int
    home_player: str
    away_player: str
    tournament: str
    status_type: str  # "inprogress" | "notstarted" | "finished"
    status_description: str
    is_live: bool
    start_timestamp: int
    home_sets: int
    away_sets: int
    home_legs: int
    away_legs: int
    total_legs_completed: int
    turns: list[ParsedTurn] = field(default_factory=list)
    home_stats: SideLiveStats = field(default_factory=SideLiveStats)
    away_stats: SideLiveStats = field(default_factory=SideLiveStats)


class SofaScoreLiveClient:
    """Self-contained SofaScore API client with Safari iOS TLS profile."""

    def __init__(self, timeout_seconds: float = 15.0) -> None:
        self.timeout_seconds = timeout_seconds
        self._session: Any = None
        self._backend: str = ""
        self._headers = {
            "User-Agent": SAFARI_IOS_PROFILE["user_agent"],
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": "https://www.sofascore.com/",
            "Origin": "https://www.sofascore.com",
        }

    def _ensure_session(self) -> Any:
        if self._session is None:
            try:
                from curl_cffi import requests as c_req

                self._session = c_req.Session(impersonate="safari15_5")
                self._backend = "curl_cffi"
            except Exception:
                import tls_client

                self._session = tls_client.Session(client_identifier=SAFARI_IOS_PROFILE["client_identifier"])
                self._backend = "tls_client"
        return self._session

    def _get_json(self, url: str, allow_404: bool = False) -> dict[str, Any]:
        """Fetch JSON from SofaScore, falling back to local SofaScore_module if needed."""
        try:
            sess = self._ensure_session()
            if self._backend == "curl_cffi":
                resp = sess.get(url, headers=self._headers, timeout=self.timeout_seconds)
            else:
                resp = sess.get(url, headers=self._headers, timeout_seconds=int(self.timeout_seconds))
            if resp.status_code == 200:
                return resp.json()
            if allow_404 and resp.status_code == 404:
                return {}
        except Exception:
            pass

        # Fallback to E:\Data\TSDP\modules\SofaScore_module.py if available locally
        modules_dir = Path(r"E:\Data\TSDP\modules")
        if modules_dir.exists():
            if str(modules_dir) not in sys.path:
                sys.path.insert(0, str(modules_dir))
            try:
                import SofaScore_module as ssm  # type: ignore

                if hasattr(ssm, "fetch_json"):
                    data = ssm.fetch_json(url)
                    if isinstance(data, dict):
                        return data
            except Exception:
                pass
        return {}

    def fetch_live_events(self) -> list[dict[str, Any]]:
        """Return raw SofaScore live darts event dicts."""
        data = self._get_json(LIVE_EVENTS_URL)
        events = data.get("events", [])
        return events if isinstance(events, list) else []

    def fetch_scheduled_events(self, date_str: str | None = None) -> list[dict[str, Any]]:
        """Return raw SofaScore scheduled darts event dicts for ``YYYY-MM-DD``."""
        target_date = date_str or dt.date.today().isoformat()
        url = SCHEDULED_EVENTS_URL_FMT.format(date_str=target_date)
        data = self._get_json(url, allow_404=True)
        events = data.get("events", [])
        return events if isinstance(events, list) else []

    def fetch_point_by_point(self, event_id: int) -> dict[str, Any]:
        """Return raw point-by-point JSON for a SofaScore darts event."""
        url = POINT_BY_POINT_URL_FMT.format(event_id=event_id)
        return self._get_json(url, allow_404=True)

    def get_live_and_scheduled_states(
        self,
        include_scheduled: bool = True,
        fetch_pbp_for_live: bool = True,
    ) -> list[SofaScoreEventState]:
        """Fetch and parse live (and optionally scheduled) darts matches."""
        seen_ids: set[int] = set()
        raw_events: list[dict[str, Any]] = []

        for ev in self.fetch_live_events():
            eid = ev.get("id")
            if isinstance(eid, int) and eid not in seen_ids:
                seen_ids.add(eid)
                raw_events.append(ev)

        if include_scheduled:
            for ev in self.fetch_scheduled_events():
                eid = ev.get("id")
                if isinstance(eid, int) and eid not in seen_ids:
                    seen_ids.add(eid)
                    raw_events.append(ev)

        states: list[SofaScoreEventState] = []
        for ev in raw_events:
            pbp = None
            status_type = str((ev.get("status") or {}).get("type", "")).lower()
            if fetch_pbp_for_live and status_type == "inprogress":
                pbp = self.fetch_point_by_point(int(ev["id"]))
            states.append(parse_event_state(ev, pbp))
        return states


def _normalize_points_order(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure leg points are ordered chronologically (501 down toward 0)."""
    if len(points) < 2:
        return points
    first_sum = int(points[0].get("homePoint", 501)) + int(points[0].get("awayPoint", 501))
    last_sum = int(points[-1].get("homePoint", 501)) + int(points[-1].get("awayPoint", 501))
    if first_sum < last_sum:
        return list(reversed(points))
    return points


def parse_point_by_point(
    pbp_json: dict[str, Any],
    ref_stats: dict[str, tuple[float, float]] | None = None,
) -> tuple[list[ParsedTurn], SideLiveStats, SideLiveStats, int, int, int]:
    """Parse SofaScore ``pointByPoint`` JSON into turns, side stats, and leg counts.

    Returns ``(turns, home_stats, away_stats, completed_legs, curr_home_legs, curr_away_legs)``.
    """
    turns: list[ParsedTurn] = []
    home_stats = SideLiveStats()
    away_stats = SideLiveStats()
    completed_legs = 0
    curr_home_legs = 0
    curr_away_legs = 0

    sets_list = pbp_json.get("pointByPoint") or []
    if not isinstance(sets_list, list):
        return turns, home_stats, away_stats, 0, 0, 0

    for set_obj in sets_list:
        set_num = int(set_obj.get("set", 1))
        legs_list = set_obj.get("legs") or []
        set_home_from_pts = 0
        set_away_from_pts = 0
        set_home_from_score = 0
        set_away_from_score = 0

        for leg_obj in legs_list:
            leg_num = int(leg_obj.get("leg", 1))
            leg_score = leg_obj.get("score") or {}
            if leg_score:
                h_sc = int(leg_score.get("homeScore", 0) or 0)
                a_sc = int(leg_score.get("awayScore", 0) or 0)
                set_home_from_score = max(set_home_from_score, h_sc)
                set_away_from_score = max(set_away_from_score, a_sc)

            points = _normalize_points_order(leg_obj.get("points") or [])
            prev_home = 501
            prev_away = 501
            leg_finished = False
            leg_winner = ""

            for pt in points:
                is_home = bool(pt.get("isHome", False))
                if is_home:
                    new_pt = int(pt.get("homePoint", prev_home))
                    prev_score = prev_home
                    turn_score = max(0, prev_score - new_pt)
                    prev_home = new_pt
                    side = "home"
                    stats = home_stats
                else:
                    new_pt = int(pt.get("awayPoint", prev_away))
                    prev_score = prev_away
                    turn_score = max(0, prev_score - new_pt)
                    prev_away = new_pt
                    side = "away"
                    stats = away_stats

                if new_pt == 0:
                    leg_finished = True
                    leg_winner = side

                phase, phase_score = score_single_turn(prev_score, turn_score, new_pt, ref_stats=ref_stats)
                turns.append(
                    ParsedTurn(
                        set_num=set_num,
                        leg_num=leg_num,
                        side=side,
                        prev_score=prev_score,
                        turn_score=turn_score,
                        current_score=new_pt,
                        phase=phase,
                        phase_score=phase_score,
                    )
                )

                stats.visits += 1
                stats.total_points += turn_score
                stats.total_darts += 3
                stats.phase_counts[phase] += 1
                stats.phase_sums[phase] += phase_score

            if leg_finished:
                completed_legs += 1
                if leg_winner == "home":
                    set_home_from_pts += 1
                elif leg_winner == "away":
                    set_away_from_pts += 1

        curr_home_legs += max(set_home_from_pts, set_home_from_score)
        curr_away_legs += max(set_away_from_pts, set_away_from_score)

    for stats in (home_stats, away_stats):
        if stats.total_darts > 0:
            stats.live_ppr = 3.0 * stats.total_points / stats.total_darts
        for ph in PHASE_ORDER:
            cnt = stats.phase_counts[ph]
            stats.phase_means[ph] = (stats.phase_sums[ph] / cnt) if cnt > 0 else 50.0

    return turns, home_stats, away_stats, completed_legs, curr_home_legs, curr_away_legs


def _sum_period_scores(score_dict: dict[str, Any]) -> int:
    """Sum ``period1``, ``period2``, ... leg counts from a SofaScore score dict."""
    total = 0
    for key, val in score_dict.items():
        if key.startswith("period") and key[6:].isdigit():
            total += int(val or 0)
    return total


def parse_event_state(
    event_json: dict[str, Any],
    pbp_json: dict[str, Any] | None = None,
    ref_stats: dict[str, tuple[float, float]] | None = None,
) -> SofaScoreEventState:
    """Build a normalized ``SofaScoreEventState`` from SofaScore event + point-by-point JSON."""
    status = event_json.get("status") or {}
    status_type = str(status.get("type", "")).lower()
    status_desc = str(status.get("description", ""))
    home_team = event_json.get("homeTeam") or {}
    away_team = event_json.get("awayTeam") or {}
    tournament = ((event_json.get("tournament") or {}).get("name")) or ""

    home_sc = event_json.get("homeScore") or {}
    away_sc = event_json.get("awayScore") or {}

    turns, home_stats, away_stats, completed_legs, pbp_h_legs, pbp_a_legs = parse_point_by_point(
        pbp_json or {}, ref_stats=ref_stats
    )

    home_sets = int(home_sc.get("current", 0) or 0)
    away_sets = int(away_sc.get("current", 0) or 0)
    # SofaScore puts per-set legs in period1/period2... or pointByPoint leg scores; sum across all sets
    home_legs = pbp_h_legs if (pbp_h_legs or pbp_a_legs) else _sum_period_scores(home_sc)
    away_legs = pbp_a_legs if (pbp_h_legs or pbp_a_legs) else _sum_period_scores(away_sc)
    total_legs = max(completed_legs, home_legs + away_legs)

    return SofaScoreEventState(
        event_id=int(event_json.get("id", 0)),
        home_player=str(home_team.get("name", "")),
        away_player=str(away_team.get("name", "")),
        tournament=str(tournament),
        status_type=status_type,
        status_description=status_desc,
        is_live=(status_type == "inprogress"),
        start_timestamp=int(event_json.get("startTimestamp", 0) or 0),
        home_sets=home_sets,
        away_sets=away_sets,
        home_legs=home_legs,
        away_legs=away_legs,
        total_legs_completed=total_legs,
        turns=turns,
        home_stats=home_stats,
        away_stats=away_stats,
    )
