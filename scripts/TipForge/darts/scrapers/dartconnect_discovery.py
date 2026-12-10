"""Discovery client for tv.dartconnect.com tournaments and match lists."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import httpx

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config

logger = logging.getLogger(__name__)


class DartConnectDiscoveryClient:
    """Async HTTP client for discovering DartConnect tournaments and matches."""

    def __init__(
        self,
        base_url: str = config.TV_BASE_URL,
        timeout: float = config.REQUEST_TIMEOUT_SECONDS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None
        self._xsrf_token: str | None = None

    async def __aenter__(self) -> DartConnectDiscoveryClient:
        self._client = httpx.AsyncClient(
            headers=config.DEFAULT_HEADERS,
            timeout=self.timeout,
            follow_redirects=True,
        )
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError(
                "DartConnectDiscoveryClient must be used as an async context manager."
            )
        return self._client

    @staticmethod
    def _validate_category(category: str) -> str:
        normalized = category.strip().lower()
        if normalized not in config.DARTCONNECT_CATEGORIES:
            raise ValueError(
                f"Invalid category {category!r}. "
                f"Expected one of: {config.DARTCONNECT_CATEGORIES}"
            )
        return normalized

    async def fetch_xsrf_token(self, category: str = "pdc") -> str:
        """Fetch and decode the XSRF-TOKEN cookie from /events/{category}."""
        cat = self._validate_category(category)
        url = f"{self.base_url}/events/{cat}"
        response = await self.client.get(url)
        response.raise_for_status()

        raw_token = self.client.cookies.get("XSRF-TOKEN")
        if not raw_token:
            raw_token = response.cookies.get("XSRF-TOKEN")
        if not raw_token:
            raise RuntimeError(f"XSRF-TOKEN cookie not found in response from {url}")

        self._xsrf_token = unquote(raw_token)
        return self._xsrf_token

    async def _ensure_xsrf_token(self, category: str) -> str:
        if self._xsrf_token is None:
            return await self.fetch_xsrf_token(category)
        return self._xsrf_token

    def _xsrf_headers(self, category: str, token: str) -> dict[str, str]:
        return {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "X-XSRF-TOKEN": token,
            "X-Requested-With": "XMLHttpRequest",
            "Referer": f"{self.base_url}/events/{category}",
        }

    async def get_archive_count(self, category: str = "pdc") -> Any:
        """POST /api/events/{category}/archive/count to get yearly event counts."""
        cat = self._validate_category(category)
        token = await self._ensure_xsrf_token(cat)
        url = f"{self.base_url}/api/events/{cat}/archive/count"
        response = await self.client.post(
            url,
            headers=self._xsrf_headers(cat, token),
            json={},
        )
        if response.status_code == 419:
            token = await self.fetch_xsrf_token(cat)
            response = await self.client.post(
                url,
                headers=self._xsrf_headers(cat, token),
                json={},
            )
        response.raise_for_status()
        return response.json()

    async def get_archive_events(
        self,
        category: str,
        year: int,
        offset: int = 0,
        limit: int = 20,
    ) -> Any:
        """POST /api/events/{category}/archive to list events for a year."""
        cat = self._validate_category(category)
        token = await self._ensure_xsrf_token(cat)
        url = f"{self.base_url}/api/events/{cat}/archive"
        payload = {"year": year, "offset": offset, "limit": limit}
        response = await self.client.post(
            url,
            headers=self._xsrf_headers(cat, token),
            json=payload,
        )
        if response.status_code == 419:
            token = await self.fetch_xsrf_token(cat)
            response = await self.client.post(
                url,
                headers=self._xsrf_headers(cat, token),
                json=payload,
            )
        response.raise_for_status()
        return response.json()

    async def get_all_archive_events(
        self,
        category: str,
        year: int,
        page_size: int = 50,
    ) -> list[dict[str, Any]]:
        """Paginate through all archived events for a category and year."""
        events: list[dict[str, Any]] = []
        offset = 0
        while True:
            page = await self.get_archive_events(
                category=category,
                year=year,
                offset=offset,
                limit=page_size,
            )
            batch = self._extract_event_list(page)
            if not batch:
                break
            events.extend(batch)
            if len(batch) < page_size:
                break
            offset += len(batch)
        return events

    @staticmethod
    def _extract_event_list(payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict):
            for key in ("events", "data", "payload", "items"):
                val = payload.get(key)
                if isinstance(val, list):
                    return [item for item in val if isinstance(item, dict)]
        return []

    async def get_tournament_matches(self, tournament_id: str) -> dict[str, Any]:
        """Fetch completed & live matches for a tournament.

        Uses POST /api/event/{tid}/matches (with XSRF token) as the reliable
        primary endpoint, falling back to GET /event/{tid}/state/matches when
        needed.
        """
        tid = tournament_id.strip()
        if not tid:
            raise ValueError("tournament_id must not be empty")

        token = await self._ensure_xsrf_token("pdc")
        post_url = f"{self.base_url}/api/event/{tid}/matches"
        response = await self.client.post(
            post_url,
            headers=self._xsrf_headers("pdc", token),
            json={},
        )
        if response.status_code == 419:
            token = await self.fetch_xsrf_token("pdc")
            response = await self.client.post(
                post_url,
                headers=self._xsrf_headers("pdc", token),
                json={},
            )

        if response.status_code == 200:
            data = response.json()
            payload = data.get("payload") if isinstance(data, dict) else None
            if isinstance(payload, dict):
                completed = payload.get("completed") or []
                live = payload.get("live") or []
                if completed or live:
                    return {
                        "tournament_id": tid,
                        "matches_completed": completed,
                        "matches_live": live,
                        "raw": data,
                    }

        state_url = f"{self.base_url}/event/{tid}/state/matches"
        state_resp = await self.client.get(
            state_url,
            headers={"Accept": "application/json"},
        )
        state_resp.raise_for_status()
        data = state_resp.json()
        completed = data.get("matches_completed") or []
        live = data.get("matches_live") or []
        return {
            "tournament_id": tid,
            "matches_completed": completed,
            "matches_live": live,
            "raw": data,
        }


async def _run_cli(args: argparse.Namespace) -> None:
    async with DartConnectDiscoveryClient() as client:
        if args.counts:
            counts = await client.get_archive_count(args.category)
            print(f"Archive counts for {args.category!r}:")
            print(json.dumps(counts, indent=2))

        if args.year is not None:
            if args.all_pages:
                events = await client.get_all_archive_events(
                    category=args.category,
                    year=args.year,
                    page_size=args.limit,
                )
            else:
                raw_page = await client.get_archive_events(
                    category=args.category,
                    year=args.year,
                    offset=args.offset,
                    limit=args.limit,
                )
                events = client._extract_event_list(raw_page)
            print(
                f"\nArchive events ({args.category}, {args.year}): "
                f"{len(events)} returned"
            )
            for ev in events[:10]:
                print(
                    f"  - id={ev.get('id')} | title={ev.get('dctv_title') or ev.get('title')} "
                    f"| start={ev.get('start_date')}"
                )

        if args.tournament:
            result = await client.get_tournament_matches(args.tournament)
            completed = result["matches_completed"]
            live = result["matches_live"]
            print(
                f"\nTournament {args.tournament!r}: "
                f"completed={len(completed)}, live={len(live)}"
            )
            for m in completed[:5]:
                print(
                    f"  - mi={m.get('mi')} | {m.get('hc')} ({m.get('hs')}) vs "
                    f"{m.get('ac')} ({m.get('as')}) | round={m.get('r') or m.get('ro')}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Discover DartConnect tournaments and matches."
    )
    parser.add_argument(
        "--category",
        default="pdc",
        choices=config.DARTCONNECT_CATEGORIES,
        help="DartConnect event category.",
    )
    parser.add_argument("--counts", action="store_true", help="Fetch archive counts.")
    parser.add_argument("--year", type=int, default=None, help="Archive year to list.")
    parser.add_argument("--offset", type=int, default=0, help="Archive offset.")
    parser.add_argument("--limit", type=int, default=20, help="Archive page limit.")
    parser.add_argument(
        "--all-pages",
        action="store_true",
        help="Fetch all archive pages for the given year.",
    )
    parser.add_argument(
        "--tournament",
        type=str,
        default=None,
        help="Tournament ID (e.g. pdcuko25) to list matches.",
    )
    args = parser.parse_args()

    if not args.counts and args.year is None and args.tournament is None:
        args.counts = True

    asyncio.run(_run_cli(args))


if __name__ == "__main__":
    main()
