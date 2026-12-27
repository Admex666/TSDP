"""Automatic paper-bet logging and settlement for TipForge Darts value signals."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pandas as pd

from live.evaluator import LIVE_DATA_DIR, LIVE_ODDS_LOG_PATH, EvaluatedMatch, _names_match
from live.sofascore_live import SofaScoreLiveClient

PAPER_BETS_PATH: Path = LIVE_DATA_DIR / "paper_bets.csv"

PAPER_BET_COLUMNS: list[str] = [
    "created_at",
    "event_id",
    "home_player",
    "away_player",
    "tournament",
    "pick_side",
    "pick_player",
    "entry_odds",
    "model_prob",
    "edge",
    "is_live_at_entry",
    "status",
    "winner_side",
    "pnl",
    "settled_at",
    "quality_flag",
]

_SOFASCORE_API_BASE = "https://www.sofascore.com/api/v1"


def _norm_name(name: Any) -> str:
    return str(name or "").strip().lower()


def _norm_side(side: Any) -> str:
    return str(side or "").strip().lower()


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float | None = None) -> float | None:
    try:
        out = float(val)
        return out if pd.notna(out) else default
    except (TypeError, ValueError):
        return default


def _is_explicit_false(val: Any) -> bool:
    if isinstance(val, bool):
        return val is False
    return str(val).strip().lower() == "false"


def _is_true_flag(val: Any) -> bool:
    if isinstance(val, bool):
        return val is True
    return str(val).strip().lower() in ("true", "1", "yes")


def _ensure_paper_bet_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all PAPER_BET_COLUMNS exist and quality_flag has no NaNs."""
    df = df.copy()
    for col in PAPER_BET_COLUMNS:
        if col not in df.columns:
            df[col] = "" if col in ("winner_side", "settled_at", "quality_flag") else pd.NA
    df = df.assign(
        quality_flag=df["quality_flag"].where(df["quality_flag"].notna(), "").astype(str)
    )
    return df


def compute_quality_flag(
    *,
    edge: float | None,
    is_live: bool,
    total_legs_completed: int = 0,
    home_prior_known: bool = True,
    away_prior_known: bool = True,
) -> str:
    """Compute pipe-delimited quality anomaly flags for a paper bet."""
    flags: list[str] = []
    if (not home_prior_known or not away_prior_known) and (
        not is_live or total_legs_completed < 2
    ):
        flags.append("MISSING_PRIOR")
    if edge is not None and edge > 0.50:
        flags.append("SUSPECT_ODDS")
    return "|".join(flags)


def record_paper_bets(
    evaluated: list[EvaluatedMatch],
    min_edge: float,
    path: Path = PAPER_BETS_PATH,
) -> int:
    """Record qualifying value signals as pending paper bets, deduplicated against open bets."""
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        try:
            existing_df = pd.read_csv(path)
            existing_df = _ensure_paper_bet_columns(existing_df)
        except Exception:
            existing_df = pd.DataFrame(columns=PAPER_BET_COLUMNS)
    else:
        existing_df = pd.DataFrame(columns=PAPER_BET_COLUMNS)

    pending_keys: set[tuple[str, str, str]] = set()
    if not existing_df.empty and "status" in existing_df.columns:
        pending_rows = existing_df[existing_df["status"].astype(str).str.lower() == "pending"]
        for _, row in pending_rows.iterrows():
            pending_keys.add(
                (
                    _norm_name(row.get("home_player")),
                    _norm_name(row.get("away_player")),
                    _norm_side(row.get("pick_side")),
                )
            )

    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    new_rows: list[dict[str, Any]] = []

    for m in evaluated:
        # Guard against artificial pre-match edges when either player falls back to neutral priors
        if not m.is_live and not (m.home_prior_known and m.away_prior_known):
            continue

        side = _norm_side(m.best_side)
        if m.best_edge is None or m.best_edge < min_edge or side not in ("home", "away"):
            continue

        odds = m.home_odds if side == "home" else m.away_odds
        if odds is None or odds <= 1.0:
            continue

        key = (_norm_name(m.home_player), _norm_name(m.away_player), side)
        if key in pending_keys:
            continue

        pick_player = m.home_player if side == "home" else m.away_player
        model_prob = float(m.p_phase_home) if side == "home" else float(1.0 - m.p_phase_home)
        quality_flag = compute_quality_flag(
            edge=float(m.best_edge),
            is_live=bool(m.is_live),
            total_legs_completed=int(m.total_legs_completed),
            home_prior_known=bool(m.home_prior_known),
            away_prior_known=bool(m.away_prior_known),
        )

        new_rows.append(
            {
                "created_at": now_iso,
                "event_id": int(m.event_id),
                "home_player": m.home_player,
                "away_player": m.away_player,
                "tournament": m.tournament,
                "pick_side": side,
                "pick_player": pick_player,
                "entry_odds": round(float(odds), 4),
                "model_prob": round(model_prob, 6),
                "edge": round(float(m.best_edge), 6),
                "is_live_at_entry": bool(m.is_live),
                "status": "pending",
                "winner_side": "",
                "pnl": 0.0,
                "settled_at": "",
                "quality_flag": quality_flag,
            }
        )
        pending_keys.add(key)

    if not new_rows:
        return 0

    new_df = pd.DataFrame(new_rows, columns=PAPER_BET_COLUMNS)
    if existing_df.empty:
        combined_df = new_df
    else:
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)

    combined_df.to_csv(path, index=False)
    return len(new_rows)


def _extract_finished_event(ev: dict[str, Any]) -> tuple[int, str, str, str] | None:
    """Return (event_id, norm_home, norm_away, winner_side) if event is finished with winner."""
    if not isinstance(ev, dict):
        return None
    status_type = str(ev.get("status", {}).get("type", "")).strip().lower()
    winner_code = ev.get("winnerCode")
    if status_type != "finished" or winner_code not in (1, 2):
        return None

    ev_id = _safe_int(ev.get("id"), 0)
    home_name = _norm_name(ev.get("homeTeam", {}).get("name"))
    away_name = _norm_name(ev.get("awayTeam", {}).get("name"))
    winner_side = "home" if winner_code == 1 else "away"
    return (ev_id, home_name, away_name, winner_side)


def settle_pending_bets(
    sofa_client: SofaScoreLiveClient | None = None,
    path: Path = PAPER_BETS_PATH,
) -> int:
    """Settle pending paper bets using finished SofaScore events."""
    if not path.exists():
        return 0

    try:
        df = pd.read_csv(path, dtype={"winner_side": object, "settled_at": object})
    except Exception:
        return 0

    if df.empty or "status" not in df.columns:
        return 0

    pending_mask = df["status"].astype(str).str.lower() == "pending"
    if not pending_mask.any():
        return 0

    client = sofa_client or SofaScoreLiveClient()
    finished_by_id: dict[int, str] = {}
    finished_by_players: dict[tuple[str, str], str] = {}
    finished_events: list[tuple[int, str, str, str]] = []

    def _register_event(ev: dict[str, Any]) -> None:
        parsed = _extract_finished_event(ev)
        if parsed is None:
            return
        ev_id, home_name, away_name, winner_side = parsed
        finished_events.append(parsed)
        if ev_id > 0:
            finished_by_id[ev_id] = winner_side
        if home_name and away_name:
            finished_by_players[(home_name, away_name)] = winner_side

    # 1. Query specific event IDs for pending bets with real SofaScore IDs (> 0)
    pending_ids = {
        _safe_int(val, 0)
        for val in df.loc[pending_mask, "event_id"].tolist()
        if _safe_int(val, 0) > 0
    }
    for ev_id in pending_ids:
        try:
            data = client._get_json(f"{_SOFASCORE_API_BASE}/event/{ev_id}", allow_404=True)
            if isinstance(data, dict) and isinstance(data.get("event"), dict):
                _register_event(data["event"])
        except Exception:
            continue

    # 2. Query live events, extract active (uniqueTournament.id, season.id) pairs,
    #    and query their recent finished events (events/last/0).
    tournament_seasons: set[tuple[int, int]] = {(616, 85122)}
    try:
        live_data = client._get_json(f"{_SOFASCORE_API_BASE}/sport/darts/events/live", allow_404=True)
        live_events = live_data.get("events", []) if isinstance(live_data, dict) else []
        for ev in live_events:
            _register_event(ev)
            if isinstance(ev, dict):
                ut_id = _safe_int(ev.get("uniqueTournament", {}).get("id"), 0)
                if ut_id == 0:
                    ut_id = _safe_int(ev.get("tournament", {}).get("uniqueTournament", {}).get("id"), 0)
                season_id = _safe_int(ev.get("season", {}).get("id"), 0)
                if ut_id > 0 and season_id > 0:
                    tournament_seasons.add((ut_id, season_id))
    except Exception:
        pass

    today_utc = dt.datetime.now(dt.timezone.utc).date()
    yesterday_utc = today_utc - dt.timedelta(days=1)
    urls = [
        f"{_SOFASCORE_API_BASE}/unique-tournament/{ut_id}/season/{season_id}/events/last/0"
        for ut_id, season_id in sorted(tournament_seasons)
    ] + [
        f"{_SOFASCORE_API_BASE}/sport/darts/scheduled-events/{today_utc.isoformat()}",
        f"{_SOFASCORE_API_BASE}/sport/darts/scheduled-events/{yesterday_utc.isoformat()}",
    ]
    for url in urls:
        try:
            data = client._get_json(url, allow_404=True)
            events = data.get("events", []) if isinstance(data, dict) else []
            for ev in events:
                _register_event(ev)
        except Exception:
            continue

    if not finished_by_id and not finished_by_players and not finished_events:
        return 0

    settled_count = 0
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()

    for idx in df.index[pending_mask]:
        ev_id = _safe_int(df.at[idx, "event_id"], 0)
        home_name = _norm_name(df.at[idx, "home_player"])
        away_name = _norm_name(df.at[idx, "away_player"])

        winner_side: str | None = None
        if ev_id > 0 and ev_id in finished_by_id:
            winner_side = finished_by_id[ev_id]
        elif (home_name, away_name) in finished_by_players:
            winner_side = finished_by_players[(home_name, away_name)]
        else:
            for _, f_home, f_away, f_winner in finished_events:
                if _names_match(home_name, f_home) and _names_match(away_name, f_away):
                    winner_side = f_winner
                    break

        if winner_side is None:
            continue

        pick_side = _norm_side(df.at[idx, "pick_side"])
        entry_odds = float(df.at[idx, "entry_odds"])

        if pick_side == winner_side:
            df.at[idx, "status"] = "won"
            df.at[idx, "pnl"] = round(entry_odds - 1.0, 4)
        else:
            df.at[idx, "status"] = "lost"
            df.at[idx, "pnl"] = -1.0

        df.at[idx, "winner_side"] = winner_side
        df.at[idx, "settled_at"] = now_iso
        settled_count += 1

    if settled_count > 0:
        df.to_csv(path, index=False)

    return settled_count


def backfill_quality_flags(
    paper_path: Path = PAPER_BETS_PATH,
    log_path: Path = LIVE_ODDS_LOG_PATH,
) -> int:
    """Backfill quality_flag on existing paper bets CSV using edge, model_prob, and live_odds_log."""
    if not paper_path.exists():
        return 0

    df = pd.read_csv(paper_path)
    if df.empty:
        df = _ensure_paper_bet_columns(df)
        df.to_csv(paper_path, index=False)
        return 0

    df = _ensure_paper_bet_columns(df)

    prematch_missing_ids: set[int] = set()
    prematch_missing_players: set[tuple[str, str]] = set()
    early_live_missing_ids: set[int] = set()
    early_live_missing_players: set[tuple[str, str]] = set()

    if log_path.exists():
        try:
            log_df = pd.read_csv(log_path)
            if not log_df.empty and (
                "home_prior_known" in log_df.columns or "away_prior_known" in log_df.columns
            ):
                for _, lrow in log_df.iterrows():
                    missing_prior = _is_explicit_false(lrow.get("home_prior_known")) or _is_explicit_false(
                        lrow.get("away_prior_known")
                    )
                    if not missing_prior:
                        continue
                    ev_id = _safe_int(lrow.get("event_id"), 0)
                    players_key = (_norm_name(lrow.get("home_player")), _norm_name(lrow.get("away_player")))
                    is_live = _is_true_flag(lrow.get("is_live"))
                    legs = _safe_int(lrow.get("total_legs_completed"), 0)
                    if not is_live:
                        if ev_id > 0:
                            prematch_missing_ids.add(ev_id)
                        if all(players_key):
                            prematch_missing_players.add(players_key)
                    elif legs < 2:
                        if ev_id > 0:
                            early_live_missing_ids.add(ev_id)
                        if all(players_key):
                            early_live_missing_players.add(players_key)
        except Exception:
            pass

    flagged_count = 0
    new_flags: list[str] = []
    for _, row in df.iterrows():
        flags: list[str] = []
        is_live_entry = _is_true_flag(row.get("is_live_at_entry"))
        ev_id = _safe_int(row.get("event_id"), 0)
        players_key = (_norm_name(row.get("home_player")), _norm_name(row.get("away_player")))
        model_prob = _safe_float(row.get("model_prob"), None)
        edge = _safe_float(row.get("edge"), None)

        has_missing_prior = False
        if not is_live_entry:
            if (
                (model_prob is not None and abs(model_prob - 0.50) < 1e-9)
                or (ev_id > 0 and ev_id in prematch_missing_ids)
                or (players_key in prematch_missing_players)
            ):
                has_missing_prior = True
        else:
            if (ev_id > 0 and ev_id in early_live_missing_ids) or (
                players_key in early_live_missing_players
            ):
                has_missing_prior = True

        if has_missing_prior:
            flags.append("MISSING_PRIOR")
        if edge is not None and edge > 0.50:
            flags.append("SUSPECT_ODDS")

        flag_str = "|".join(flags)
        if flag_str:
            flagged_count += 1
        new_flags.append(flag_str)

    df["quality_flag"] = new_flags
    df.to_csv(paper_path, index=False)
    return flagged_count


def load_paper_bets_summary(
    path: Path = PAPER_BETS_PATH,
    clean_only: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load paper bets CSV and compute summary statistics."""
    empty_summary: dict[str, Any] = {
        "total": 0,
        "pending": 0,
        "won": 0,
        "lost": 0,
        "win_rate": 0.0,
        "total_pnl": 0.0,
        "roi": 0.0,
    }
    if not path.exists():
        return pd.DataFrame(columns=PAPER_BET_COLUMNS), empty_summary

    try:
        df = pd.read_csv(path)
    except Exception:
        return pd.DataFrame(columns=PAPER_BET_COLUMNS), empty_summary

    df = _ensure_paper_bet_columns(df)

    if clean_only and not df.empty:
        df = df[df["quality_flag"].astype(str).str.strip() == ""].copy()

    if df.empty:
        return df, empty_summary

    statuses = df["status"].astype(str).str.lower()
    total = int(len(df))
    pending = int((statuses == "pending").sum())
    won = int((statuses == "won").sum())
    lost = int((statuses == "lost").sum())
    settled = won + lost

    win_rate = round((won / settled) * 100.0, 2) if settled > 0 else 0.0
    settled_pnl = pd.to_numeric(df.loc[statuses.isin(["won", "lost"]), "pnl"], errors="coerce").fillna(0.0)
    total_pnl = round(float(settled_pnl.sum()), 4) if settled > 0 else 0.0
    roi = round((total_pnl / settled) * 100.0, 2) if settled > 0 else 0.0

    summary = {
        "total": total,
        "pending": pending,
        "won": won,
        "lost": lost,
        "win_rate": win_rate,
        "total_pnl": total_pnl,
        "roi": roi,
    }
    return df, summary
