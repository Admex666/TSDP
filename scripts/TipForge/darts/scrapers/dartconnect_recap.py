"""Async recap scraper and SQLite checkpoint storage for recap.dartconnect.com."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import httpx
from bs4 import BeautifulSoup
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from scrapers.dartconnect_discovery import DartConnectDiscoveryClient

logger = logging.getLogger(__name__)

_SCRIPT_REGEX = re.compile(
    r'<script[^>]*data-page=["\']app["\'][^>]*>(.*?)</script>',
    re.IGNORECASE | re.DOTALL,
)


@dataclass(slots=True)
class ParsedLeg:
    """Normalized representation of a single DartConnect leg."""

    segment_key: str
    set_index: int | None
    set_game_number: int | None
    leg_index: int
    winner_index: int | None
    starting_opponent_index: int | None
    cork_winner: int | None
    duration: str | None
    out_format: str | None
    is_nine_darter: bool
    home_ppr: float | None
    away_ppr: float | None
    home_darts_thrown: int | None
    away_darts_thrown: int | None
    home_ending_points: int | None
    away_ending_points: int | None
    turns: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class ParsedRecap:
    """Parsed match recap including match metadata, legs, and turns."""

    mi: str
    tournament_id: str | None
    match_info: dict[str, Any]
    raw_page_json: dict[str, Any]
    legs: list[ParsedLeg]

    @property
    def total_turns(self) -> int:
        return sum(len(leg.turns) for leg in self.legs)


def extract_inertia_page_json(html: str) -> dict[str, Any]:
    """Extract and parse Inertia.js <script data-page="app" type="application/json"> JSON."""
    soup = BeautifulSoup(html, "html.parser")
    script_tag = soup.find("script", attrs={"data-page": "app"})
    raw_json_text: str | None = None

    if script_tag is not None:
        raw_json_text = script_tag.string or script_tag.get_text()

    if not raw_json_text:
        match = _SCRIPT_REGEX.search(html)
        if match:
            raw_json_text = match.group(1)

    if not raw_json_text or not raw_json_text.strip():
        raise ValueError("Could not locate <script data-page='app'> JSON in HTML.")

    return json.loads(raw_json_text)


def _safe_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _iter_leg_dicts(segment_value: Any) -> Iterable[dict[str, Any]]:
    """Yield leg dictionaries from a segment entry (handles list-of-sets or list-of-legs)."""
    if isinstance(segment_value, list):
        for item in segment_value:
            if isinstance(item, list):
                for sub_item in item:
                    if isinstance(sub_item, dict):
                        yield sub_item
            elif isinstance(item, dict):
                if isinstance(item.get("legs"), list):
                    for sub_item in item["legs"]:
                        if isinstance(sub_item, dict):
                            yield sub_item
                else:
                    yield item
    elif isinstance(segment_value, dict):
        if isinstance(segment_value.get("legs"), list):
            for sub_item in segment_value["legs"]:
                if isinstance(sub_item, dict):
                    yield sub_item


def _extract_turns_from_leg(leg_dict: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten turns[i].home and turns[i].away into normalized turn records."""
    raw_turns = leg_dict.get("turns") or []
    parsed_turns: list[dict[str, Any]] = []
    if not isinstance(raw_turns, list):
        return parsed_turns

    for turn_idx, turn_entry in enumerate(raw_turns, start=1):
        if not isinstance(turn_entry, dict):
            continue
        for side in ("home", "away"):
            side_data = turn_entry.get(side)
            if not isinstance(side_data, dict):
                continue
            parsed_turns.append(
                {
                    "turn_number": turn_idx,
                    "side": side,
                    "opponent_index": _safe_int(side_data.get("opponent_index")),
                    "is_starting_opponent": int(
                        bool(side_data.get("is_starting_opponent"))
                    ),
                    "won_cork": int(bool(side_data.get("won_cork"))),
                    "turn_score": _safe_int(side_data.get("turn_score")),
                    "current_score": _safe_int(side_data.get("current_score")),
                    "notable": (
                        str(side_data["notable"])
                        if side_data.get("notable") is not None
                        else None
                    ),
                    "color": (
                        str(side_data["color"])
                        if side_data.get("color") is not None
                        else None
                    ),
                }
            )
    return parsed_turns


def parse_recap_payload(
    mi: str,
    page_json: dict[str, Any],
    tournament_id: str | None = None,
) -> ParsedRecap:
    """Parse Inertia page JSON into a normalized ParsedRecap object."""
    props = page_json.get("props") or {}
    match_info = props.get("matchInfo") or {}
    segments = props.get("segments") or {}

    resolved_tid = tournament_id or match_info.get("tournament_id")
    legs: list[ParsedLeg] = []

    if isinstance(segments, dict):
        segment_items = list(segments.items())
    elif isinstance(segments, list):
        segment_items = [("", segments)]
    else:
        segment_items = []

    for seg_key, seg_val in segment_items:
        for leg_idx, leg_dict in enumerate(_iter_leg_dicts(seg_val)):
            home_summary = leg_dict.get("home") or {}
            away_summary = leg_dict.get("away") or {}
            legs.append(
                ParsedLeg(
                    segment_key=str(seg_key),
                    set_index=_safe_int(leg_dict.get("set_index")),
                    set_game_number=_safe_int(leg_dict.get("set_game_number")),
                    leg_index=leg_idx,
                    winner_index=_safe_int(leg_dict.get("winner_index")),
                    starting_opponent_index=_safe_int(
                        leg_dict.get("starting_opponent_index")
                    ),
                    cork_winner=_safe_int(leg_dict.get("cork_winner")),
                    duration=(
                        str(leg_dict["duration"])
                        if leg_dict.get("duration") is not None
                        else None
                    ),
                    out_format=(
                        str(leg_dict["out_format"])
                        if leg_dict.get("out_format") is not None
                        else None
                    ),
                    is_nine_darter=bool(leg_dict.get("is_nine_darter")),
                    home_ppr=_safe_float(home_summary.get("ppr")),
                    away_ppr=_safe_float(away_summary.get("ppr")),
                    home_darts_thrown=_safe_int(home_summary.get("darts_thrown")),
                    away_darts_thrown=_safe_int(away_summary.get("darts_thrown")),
                    home_ending_points=_safe_int(home_summary.get("ending_points")),
                    away_ending_points=_safe_int(away_summary.get("ending_points")),
                    turns=_extract_turns_from_leg(leg_dict),
                )
            )

    return ParsedRecap(
        mi=mi,
        tournament_id=resolved_tid,
        match_info=match_info,
        raw_page_json=page_json,
        legs=legs,
    )


class RecapStorage:
    """SQLite checkpoint storage for DartConnect tournaments, matches, legs, and turns."""

    def __init__(self, db_path: Path = config.DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> RecapStorage:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS tournaments (
                tournament_id TEXT PRIMARY KEY,
                category TEXT,
                title TEXT,
                start_date TEXT,
                matches_completed_count INTEGER,
                matches_live_count INTEGER,
                raw_json TEXT,
                fetched_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS matches (
                mi TEXT PRIMARY KEY,
                tournament_id TEXT,
                competition_title TEXT,
                event_title TEXT,
                round_label TEXT,
                home_name TEXT,
                away_name TEXT,
                home_id TEXT,
                away_id TEXT,
                home_score INTEGER,
                away_score INTEGER,
                home_ppr REAL,
                away_ppr REAL,
                match_winner INTEGER,
                ppr_01 REAL,
                total_01_darts_thrown INTEGER,
                match_start_date TEXT,
                match_end_date TEXT,
                raw_match_info_json TEXT,
                raw_page_json TEXT,
                fetched_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS legs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mi TEXT NOT NULL,
                segment_key TEXT NOT NULL,
                set_index INTEGER,
                set_game_number INTEGER,
                leg_index INTEGER NOT NULL,
                winner_index INTEGER,
                starting_opponent_index INTEGER,
                cork_winner INTEGER,
                duration TEXT,
                out_format TEXT,
                is_nine_darter INTEGER NOT NULL DEFAULT 0,
                home_ppr REAL,
                away_ppr REAL,
                home_darts_thrown INTEGER,
                away_darts_thrown INTEGER,
                home_ending_points INTEGER,
                away_ending_points INTEGER,
                UNIQUE(mi, segment_key, leg_index),
                FOREIGN KEY(mi) REFERENCES matches(mi) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                leg_id INTEGER NOT NULL,
                mi TEXT NOT NULL,
                turn_number INTEGER NOT NULL,
                side TEXT NOT NULL,
                opponent_index INTEGER,
                is_starting_opponent INTEGER NOT NULL DEFAULT 0,
                won_cork INTEGER NOT NULL DEFAULT 0,
                turn_score INTEGER,
                current_score INTEGER,
                notable TEXT,
                color TEXT,
                FOREIGN KEY(leg_id) REFERENCES legs(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_legs_mi ON legs(mi);
            CREATE INDEX IF NOT EXISTS idx_turns_mi ON turns(mi);
            CREATE INDEX IF NOT EXISTS idx_turns_leg_id ON turns(leg_id);
            """
        )
        self._conn.commit()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def get_fetched_mis(self) -> set[str]:
        """Return all match IDs (mi) already checkpointed in the database."""
        cursor = self._conn.execute(
            "SELECT mi FROM matches WHERE raw_page_json IS NOT NULL"
        )
        return {row[0] for row in cursor.fetchall()}

    def save_tournament(
        self,
        tournament_id: str,
        category: str | None = None,
        title: str | None = None,
        start_date: str | None = None,
        matches_completed_count: int | None = None,
        matches_live_count: int | None = None,
        raw_payload: Any = None,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO tournaments (
                tournament_id, category, title, start_date,
                matches_completed_count, matches_live_count, raw_json, fetched_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(tournament_id) DO UPDATE SET
                category = COALESCE(excluded.category, tournaments.category),
                title = COALESCE(excluded.title, tournaments.title),
                start_date = COALESCE(excluded.start_date, tournaments.start_date),
                matches_completed_count = COALESCE(
                    excluded.matches_completed_count, tournaments.matches_completed_count
                ),
                matches_live_count = COALESCE(
                    excluded.matches_live_count, tournaments.matches_live_count
                ),
                raw_json = COALESCE(excluded.raw_json, tournaments.raw_json),
                fetched_at = excluded.fetched_at
            """,
            (
                tournament_id,
                category,
                title,
                start_date,
                matches_completed_count,
                matches_live_count,
                json.dumps(raw_payload) if raw_payload is not None else None,
                self._now_iso(),
            ),
        )
        self._conn.commit()

    def save_recap(self, parsed: ParsedRecap) -> None:
        """Persist a ParsedRecap (match, legs, turns) atomically."""
        mi_info = parsed.match_info
        opponents = mi_info.get("opponents") or []
        home_opp = opponents[0] if len(opponents) > 0 else {}
        away_opp = opponents[1] if len(opponents) > 1 else {}
        tm = mi_info.get("tournament_match") or {}
        round_label = tm.get("round") or tm.get("round_name") or tm.get("r")

        with self._conn:
            self._conn.execute("DELETE FROM turns WHERE mi = ?", (parsed.mi,))
            self._conn.execute("DELETE FROM legs WHERE mi = ?", (parsed.mi,))
            self._conn.execute(
                """
                INSERT INTO matches (
                    mi, tournament_id, competition_title, event_title, round_label,
                    home_name, away_name, home_id, away_id,
                    home_score, away_score, home_ppr, away_ppr,
                    match_winner, ppr_01, total_01_darts_thrown,
                    match_start_date, match_end_date,
                    raw_match_info_json, raw_page_json, fetched_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(mi) DO UPDATE SET
                    tournament_id = excluded.tournament_id,
                    competition_title = excluded.competition_title,
                    event_title = excluded.event_title,
                    round_label = excluded.round_label,
                    home_name = excluded.home_name,
                    away_name = excluded.away_name,
                    home_id = excluded.home_id,
                    away_id = excluded.away_id,
                    home_score = excluded.home_score,
                    away_score = excluded.away_score,
                    home_ppr = excluded.home_ppr,
                    away_ppr = excluded.away_ppr,
                    match_winner = excluded.match_winner,
                    ppr_01 = excluded.ppr_01,
                    total_01_darts_thrown = excluded.total_01_darts_thrown,
                    match_start_date = excluded.match_start_date,
                    match_end_date = excluded.match_end_date,
                    raw_match_info_json = excluded.raw_match_info_json,
                    raw_page_json = excluded.raw_page_json,
                    fetched_at = excluded.fetched_at
                """,
                (
                    parsed.mi,
                    parsed.tournament_id,
                    mi_info.get("competition_title"),
                    mi_info.get("event_title"),
                    str(round_label) if round_label is not None else None,
                    home_opp.get("name"),
                    away_opp.get("name"),
                    (
                        str(tm["competitor_home_id"])
                        if tm.get("competitor_home_id") is not None
                        else None
                    ),
                    (
                        str(tm["competitor_away_id"])
                        if tm.get("competitor_away_id") is not None
                        else None
                    ),
                    _safe_int(home_opp.get("score")),
                    _safe_int(away_opp.get("score")),
                    _safe_float(home_opp.get("ppr")),
                    _safe_float(away_opp.get("ppr")),
                    _safe_int(mi_info.get("match_winner")),
                    _safe_float(mi_info.get("ppr_01")),
                    _safe_int(mi_info.get("total_01_darts_thrown")),
                    mi_info.get("match_start_date"),
                    mi_info.get("match_end_date"),
                    json.dumps(mi_info),
                    json.dumps(parsed.raw_page_json),
                    self._now_iso(),
                ),
            )

            for leg in parsed.legs:
                cur = self._conn.execute(
                    """
                    INSERT INTO legs (
                        mi, segment_key, set_index, set_game_number, leg_index,
                        winner_index, starting_opponent_index, cork_winner,
                        duration, out_format, is_nine_darter,
                        home_ppr, away_ppr, home_darts_thrown, away_darts_thrown,
                        home_ending_points, away_ending_points
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        parsed.mi,
                        leg.segment_key,
                        leg.set_index,
                        leg.set_game_number,
                        leg.leg_index,
                        leg.winner_index,
                        leg.starting_opponent_index,
                        leg.cork_winner,
                        leg.duration,
                        leg.out_format,
                        int(leg.is_nine_darter),
                        leg.home_ppr,
                        leg.away_ppr,
                        leg.home_darts_thrown,
                        leg.away_darts_thrown,
                        leg.home_ending_points,
                        leg.away_ending_points,
                    ),
                )
                leg_id = cur.lastrowid
                if leg.turns:
                    self._conn.executemany(
                        """
                        INSERT INTO turns (
                            leg_id, mi, turn_number, side, opponent_index,
                            is_starting_opponent, won_cork, turn_score,
                            current_score, notable, color
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                leg_id,
                                parsed.mi,
                                t["turn_number"],
                                t["side"],
                                t["opponent_index"],
                                t["is_starting_opponent"],
                                t["won_cork"],
                                t["turn_score"],
                                t["current_score"],
                                t["notable"],
                                t["color"],
                            )
                            for t in leg.turns
                        ],
                    )

    def get_stats(self) -> dict[str, int]:
        """Return row counts for tournaments, matches, legs, and turns."""
        counts: dict[str, int] = {}
        for table in ("tournaments", "matches", "legs", "turns"):
            row = self._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
            counts[table] = int(row[0]) if row else 0
        return counts


def seed_from_db(
    source_db_path: Path | str,
    target_db_path: Path | str,
) -> bool:
    """Copy an existing SQLite database to target_db_path if target does not exist yet.

    Uses SQLite's online backup API so WAL-mode databases are copied consistently,
    preserving all existing tables (tournaments, matches, legs, turns, odds).

    Returns:
        True if target_db_path was seeded from source_db_path, False otherwise.
    """
    source = Path(source_db_path)
    target = Path(target_db_path)

    if target.exists():
        logger.info("Target DB %s already exists; skipping seed.", target)
        return False
    if not source.exists():
        logger.warning("Source DB %s does not exist; skipping seed.", source)
        return False

    target.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(source)
    try:
        dst_conn = sqlite3.connect(target)
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
    finally:
        src_conn.close()

    logger.info("Seeded %s from %s.", target, source)
    return True


class DartConnectRecapScraper:
    """Async scraper for recap.dartconnect.com/games/{mi} with concurrency & checkpoints."""

    def __init__(
        self,
        base_url: str = config.RECAP_BASE_URL,
        concurrency: int = config.MAX_CONCURRENCY,
        jitter_range: tuple[float, float] = (
            config.JITTER_MIN_SECONDS,
            config.JITTER_MAX_SECONDS,
        ),
        timeout: float = config.REQUEST_TIMEOUT_SECONDS,
        max_retries: int = config.MAX_RETRIES,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.concurrency = max(1, concurrency)
        self.jitter_range = jitter_range
        self.timeout = timeout
        self.max_retries = max_retries

    async def fetch_single_recap(
        self,
        client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
        mi: str,
        tournament_id: str | None = None,
    ) -> ParsedRecap:
        """Fetch and parse a single match recap with semaphore, jitter, and retries."""
        url = f"{self.base_url}/games/{mi}"
        last_exc: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            async with semaphore:
                await asyncio.sleep(random.uniform(*self.jitter_range))
                try:
                    response = await client.get(url)
                    if response.status_code in (429, 500, 502, 503, 504):
                        raise httpx.HTTPStatusError(
                            f"Transient HTTP {response.status_code} for {url}",
                            request=response.request,
                            response=response,
                        )
                    response.raise_for_status()
                    page_json = extract_inertia_page_json(response.text)
                    return parse_recap_payload(
                        mi=mi,
                        page_json=page_json,
                        tournament_id=tournament_id,
                    )
                except (httpx.HTTPError, ValueError) as exc:
                    last_exc = exc
                    if attempt < self.max_retries:
                        backoff = config.RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1))
                        await asyncio.sleep(backoff + random.uniform(0.05, 0.25))

        assert last_exc is not None
        raise last_exc

    async def scrape_matches(
        self,
        match_items: Iterable[tuple[str, str | None]],
        storage: RecapStorage,
        skip_existing: bool = True,
        batch_size: int = 25,
        show_progress: bool = True,
    ) -> dict[str, Any]:
        """Scrape recaps for (mi, tournament_id) pairs in checkpointed batches."""
        already_fetched = storage.get_fetched_mis() if skip_existing else set()
        pending: list[tuple[str, str | None]] = []
        skipped = 0

        seen_in_batch: set[str] = set()
        for mi, tid in match_items:
            if not mi or mi in seen_in_batch:
                continue
            seen_in_batch.add(mi)
            if mi in already_fetched:
                skipped += 1
                continue
            pending.append((mi, tid))

        semaphore = asyncio.Semaphore(self.concurrency)
        fetched = 0
        legs_parsed = 0
        turns_parsed = 0
        errors: list[dict[str, str]] = []
        chunk_size = max(1, batch_size)
        total_pending = len(pending)

        pbar = tqdm(
            total=total_pending,
            desc="DartConnect Recaps",
            unit="match",
            dynamic_ncols=True,
            disable=not show_progress or total_pending == 0,
        )

        try:
            async with httpx.AsyncClient(
                headers=config.DEFAULT_HEADERS,
                timeout=self.timeout,
                follow_redirects=True,
            ) as client:
                for start_idx in range(0, total_pending, chunk_size):
                    chunk = pending[start_idx : start_idx + chunk_size]
                    tasks = [
                        self._fetch_and_store_one(
                            client=client,
                            semaphore=semaphore,
                            mi=mi,
                            tournament_id=tid,
                        )
                        for mi, tid in chunk
                    ]
                    results = await asyncio.gather(*tasks, return_exceptions=True)

                    for (mi, _), res in zip(chunk, results):
                        if isinstance(res, Exception):
                            errors.append({"mi": mi, "error": str(res)})
                            logger.warning("Failed recap %s: %s", mi, res)
                        else:
                            storage.save_recap(res)
                            fetched += 1
                            legs_parsed += len(res.legs)
                            turns_parsed += res.total_turns

                    pbar.update(len(chunk))
                    pbar.set_postfix(ok=fetched, err=len(errors))
                    logger.debug(
                        "Checkpoint batch %d-%d/%d saved (fetched=%d, errors=%d)",
                        start_idx + 1,
                        min(start_idx + len(chunk), total_pending),
                        total_pending,
                        fetched,
                        len(errors),
                    )
        finally:
            pbar.close()

        return {
            "requested": len(seen_in_batch),
            "skipped_existing": skipped,
            "fetched": fetched,
            "legs_parsed": legs_parsed,
            "turns_parsed": turns_parsed,
            "errors": errors,
        }

    async def _fetch_and_store_one(
        self,
        client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
        mi: str,
        tournament_id: str | None,
    ) -> ParsedRecap:
        return await self.fetch_single_recap(
            client=client,
            semaphore=semaphore,
            mi=mi,
            tournament_id=tournament_id,
        )


def _extract_tournament_meta(raw: Any) -> tuple[str | None, str | None]:
    """Extract (title, start_date) from a DartConnect tournament matches payload if present."""
    if not isinstance(raw, dict):
        return None, None
    payload = raw.get("payload") if isinstance(raw.get("payload"), dict) else raw
    event_obj = (
        payload.get("event")
        or payload.get("tournament")
        or raw.get("event")
        or raw.get("tournament")
        or {}
    )
    if not isinstance(event_obj, dict):
        event_obj = {}
    title = event_obj.get("dctv_title") or event_obj.get("title") or payload.get("title")
    start_date = event_obj.get("start_date") or payload.get("start_date")
    return (
        str(title) if title is not None else None,
        str(start_date) if start_date is not None else None,
    )


async def _run_cli(args: argparse.Namespace) -> None:
    config.ensure_directories()
    match_pairs: list[tuple[str, str | None]] = [(mi, None) for mi in args.mi]

    with RecapStorage(Path(args.db)) as storage:
        if args.tournament:
            async with DartConnectDiscoveryClient() as disc:
                for tid in args.tournament:
                    info = await disc.get_tournament_matches(tid)
                    completed = info["matches_completed"]
                    live = info["matches_live"]
                    raw_title, raw_start_date = _extract_tournament_meta(info["raw"])
                    storage.save_tournament(
                        tournament_id=tid,
                        category=args.category,
                        title=args.title or raw_title,
                        start_date=args.start_date or raw_start_date,
                        matches_completed_count=len(completed),
                        matches_live_count=len(live),
                        raw_payload=info["raw"],
                    )
                    subset = completed[: args.limit] if args.limit else completed
                    for m in subset:
                        mi = m.get("mi")
                        if mi:
                            match_pairs.append((str(mi), tid))

        scraper = DartConnectRecapScraper(concurrency=args.concurrency)
        summary = await scraper.scrape_matches(
            match_items=match_pairs,
            storage=storage,
            skip_existing=not args.no_skip,
            batch_size=args.batch_size,
        )
        db_stats = storage.get_stats()

    print("Scrape summary:", json.dumps(summary, indent=2))
    print("SQLite totals:", json.dumps(db_stats, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scrape DartConnect match recaps into SQLite."
    )
    parser.add_argument(
        "--tournament",
        nargs="*",
        default=[],
        help="Tournament IDs to discover and scrape (e.g. pdcuko25 wdflakeside26).",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Optional tournament category (e.g. pdc, wdf) to store with --tournament.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Optional tournament title to store with --tournament.",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Optional tournament start date to store with --tournament.",
    )
    parser.add_argument(
        "--mi",
        nargs="*",
        default=[],
        help="Specific match IDs (mi) to scrape.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max matches per tournament to scrape.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=config.MAX_CONCURRENCY,
        help="Concurrent HTTP requests (default: 6).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=25,
        help="Checkpoint batch size for saving recaps to SQLite (default: 25).",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=str(config.DEFAULT_DB_PATH),
        help="SQLite database path.",
    )
    parser.add_argument(
        "--no-skip",
        action="store_true",
        help="Re-fetch matches even if already in SQLite.",
    )
    args = parser.parse_args()
    asyncio.run(_run_cli(args))


if __name__ == "__main__":
    main()
