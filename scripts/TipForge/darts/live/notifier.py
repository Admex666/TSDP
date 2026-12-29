"""Telegram notifier with leg-level deduplication for live darts value alerts."""

from __future__ import annotations

import os
import time
from typing import Any

from dotenv import load_dotenv
import requests

from live.evaluator import EvaluatedMatch
from live.paper_trader import compute_quality_flag

load_dotenv()


def _get_secret(key: str) -> str | None:
    """Resolve secret from environment variables or Streamlit ``st.secrets`` fallback."""
    val = os.getenv(key)
    if val:
        return val
    try:
        import streamlit as st  # type: ignore

        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return None


def send_to_telegram(
    message: str,
    to: str = "owner",
    topic_id: int | None = None,
    timeout_seconds: float = 10.0,
) -> bool:
    """Send a Telegram message following ``TipForge/telegram.py`` conventions."""
    if to not in ("owner", "group", "channel"):
        return False

    bot_token = _get_secret("BOT_TOKEN")
    if not bot_token:
        return False

    if to == "group":
        chat_id = _get_secret("GROUP_CHAT_ID")
    elif to == "channel":
        chat_id = _get_secret("CHANNEL_CHAT_ID")
    else:
        chat_id = _get_secret("OWNER_CHAT_ID")

    if not chat_id:
        return False

    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload: dict[str, Any] = {
        "chat_id": chat_id,
        "text": message,
    }
    if topic_id is not None and to == "group":
        payload["message_thread_id"] = topic_id

    try:
        resp = requests.post(url, data=payload, timeout=timeout_seconds)
        return resp.status_code == 200
    except Exception:
        return False


class AlertTracker:
    """Deduplicate alerts by ``(event_id, side, leg_count)`` with cooldown."""

    def __init__(self, cooldown_seconds: float = 300.0) -> None:
        self.cooldown_seconds = cooldown_seconds
        self._sent: dict[tuple[int, str, int], float] = {}

    def should_send(self, event_id: int, side: str, leg_count: int, now: float | None = None) -> bool:
        """Return True if this alert key has not been sent within ``cooldown_seconds``."""
        ts = now if now is not None else time.monotonic()
        key = (event_id, side, leg_count)
        last = self._sent.get(key)
        if last is not None and (ts - last) < self.cooldown_seconds:
            return False
        return True

    def mark_sent(self, event_id: int, side: str, leg_count: int, now: float | None = None) -> None:
        """Record that an alert was dispatched."""
        ts = now if now is not None else time.monotonic()
        self._sent[(event_id, side, leg_count)] = ts


def format_alert_message(match: EvaluatedMatch) -> str:
    """Format a concise, high-signal Telegram alert for an evaluated match."""
    side_player = match.home_player if match.best_side == "HOME" else match.away_player
    odds = match.home_odds if match.best_side == "HOME" else match.away_odds
    model_p = match.p_phase_home if match.best_side == "HOME" else (1.0 - match.p_phase_home)
    edge_pct = (match.best_edge or 0.0) * 100.0

    lines = [
        f"🎯 LIVE DARTS VALUE ({match.best_side})",
        f"{match.home_player} vs {match.away_player}",
        f"Tournament: {match.tournament or 'N/A'}",
        f"Score: Sets {match.home_sets}-{match.away_sets} | Legs {match.home_legs}-{match.away_legs}",
        f"Pick: {side_player} @ {odds:.2f}" if odds else f"Pick: {side_player}",
        f"Model P(Phase): {model_p * 100:.1f}% | Edge: +{edge_pct:.1f}%",
        f"Live PPR: {match.home_live_ppr:.1f} vs {match.away_live_ppr:.1f}",
    ]
    if match.comeback_flag:
        lines.append(f"🔥 Flag: {match.comeback_flag}")
    return "\n".join(lines)


def dispatch_alerts(
    evaluated: list[EvaluatedMatch],
    tracker: AlertTracker,
    min_edge: float = 0.05,
    to: str = "owner",
    topic_id: int | None = None,
    dry_run: bool = False,
    skip_flagged: bool = True,
) -> list[str]:
    """Filter evaluated matches by ``min_edge`` (and optional quality flag) and send deduplicated alerts."""
    dispatched: list[str] = []
    for item in evaluated:
        has_edge = item.best_side != "NONE" and item.best_edge is not None and item.best_edge >= min_edge
        if not has_edge:
            continue

        if skip_flagged:
            flag = compute_quality_flag(
                edge=item.best_edge,
                is_live=item.is_live,
                total_legs_completed=item.total_legs_completed,
                home_prior_known=item.home_prior_known,
                away_prior_known=item.away_prior_known,
            )
            if flag != "":
                continue

        leg_count = item.total_legs_completed
        if not tracker.should_send(item.event_id, item.best_side, leg_count):
            continue

        msg = format_alert_message(item)
        if dry_run:
            tracker.mark_sent(item.event_id, item.best_side, leg_count)
            dispatched.append(msg)
        else:
            if send_to_telegram(msg, to=to, topic_id=topic_id):
                tracker.mark_sent(item.event_id, item.best_side, leg_count)
                dispatched.append(msg)
    return dispatched
