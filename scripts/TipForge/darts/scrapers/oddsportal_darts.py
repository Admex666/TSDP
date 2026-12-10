"""Playwright scraper and DartConnect matcher for OddsPortal darts results."""

from __future__ import annotations

import argparse
import csv
import logging
import random
import re
import sqlite3
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

from playwright.sync_api import Page, sync_playwright

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config

logger = logging.getLogger(__name__)

ODDSPORTAL_BASE_URL = config.ODDSPORTAL_BASE_URL

_DATE_HEADER_RE = re.compile(
    r"^(?P<date>\d{2}\s+[A-Za-z]{3}\s+\d{4})(?:\s*-\s*(?P<stage>.+))?$"
)
_SEEDING_SUFFIX_RE = re.compile(r"\s*\(\d+\)\s*$")
_GENERATIONAL_SUFFIX_RE = re.compile(r"\s+(?:Jr\.?|Sr\.?|II|III|IV)\s*$", re.IGNORECASE)
_INITIAL_TOKEN_RE = re.compile(r"^[A-Za-z]{1,2}\.$")
_DECIMAL_ODDS_RE = re.compile(r"^\d+(?:\.\d+)?$")
_SCORE_RE = re.compile(r"^\d+$")
_STATUS_TOKENS = {"Finished", "FIN", "Awrd", "WO", "Ret", "Canc", "Abn"}


@dataclass(slots=True)
class OddsPortalMatch:
    """Normalized representation of a scraped OddsPortal darts match."""

    tournament_slug: str
    match_date: str | None
    stage: str | None
    home_player: str
    away_player: str
    home_score: int | None
    away_score: int | None
    home_odds: float | None
    away_odds: float | None
    match_url: str
    scraped_at: str


def extract_tournament_slug(url: str) -> str:
    """Extract the tournament slug from an OddsPortal results URL."""
    parts = [p for p in urlparse(url).path.split("/") if p]
    if parts and parts[-1] in {"results", "standings", "next-matches"}:
        parts = parts[:-1]
    if not parts:
        raise ValueError(f"Cannot extract tournament slug from URL: {url!r}")
    return parts[-1]


def parse_date_stage_header(header: str | None) -> tuple[str | None, str | None]:
    """Parse an OddsPortal date header like '02 Mar 2025 - Second stage'."""
    if not header:
        return None, None
    cleaned = re.sub(r"\s+", " ", header.strip())
    match = _DATE_HEADER_RE.match(cleaned)
    if not match:
        return cleaned, None

    raw_date = match.group("date")
    stage = match.group("stage").strip() if match.group("stage") else None
    try:
        iso_date = datetime.strptime(raw_date, "%d %b %Y").strftime("%Y-%m-%d")
    except ValueError:
        iso_date = raw_date
    return iso_date, stage


def _parse_optional_float(token: str | None) -> float | None:
    if token is None:
        return None
    val = token.strip()
    if not val or val in {"-", "N/A"}:
        return None
    if _DECIMAL_ODDS_RE.match(val):
        return float(val)
    return None


def parse_row_lines(lines: list[str]) -> dict[str, Any] | None:
    """Parse non-empty text lines from a single OddsPortal match row."""
    tokens = [line.strip() for line in lines if line and line.strip()]
    if len(tokens) < 5:
        return None

    # Locate the '-' separator flanked by home_player and away_player,
    # with integer scores around them: [..., home_score, home_player, '-', away_player, away_score, ...]
    sep_idx: int | None = None
    for idx in range(2, len(tokens) - 2):
        if (
            tokens[idx] == "-"
            and _SCORE_RE.match(tokens[idx - 2])
            and _SCORE_RE.match(tokens[idx + 2])
        ):
            sep_idx = idx
            break

    if sep_idx is None:
        return None

    home_score = int(tokens[sep_idx - 2])
    home_player = tokens[sep_idx - 1]
    away_player = tokens[sep_idx + 1]
    away_score = int(tokens[sep_idx + 2])

    trailing = tokens[sep_idx + 3 :]
    home_odds = _parse_optional_float(trailing[0]) if len(trailing) >= 1 else None
    away_odds = _parse_optional_float(trailing[1]) if len(trailing) >= 2 else None

    return {
        "home_player": home_player,
        "away_player": away_player,
        "home_score": home_score,
        "away_score": away_score,
        "home_odds": home_odds,
        "away_odds": away_odds,
    }


def _extract_rows_from_page(page: Page) -> list[dict[str, Any]]:
    """Extract match rows and their nearest preceding date/stage headers from the current page."""
    return page.evaluate(
        """() => {
            const anchors = Array.from(document.querySelectorAll('a[href*="/darts/h2h/"]'));
            const out = [];
            for (const a of anchors) {
                const row = a.parentElement;
                if (!row) continue;
                const rowText = (row.innerText || '').trim();
                if (!rowText) continue;

                let header = null;
                let cur = row.parentElement;
                for (let i = 0; i < 4 && cur; i++) {
                    let sib = cur.previousElementSibling;
                    while (sib) {
                        const txt = (sib.innerText || '').trim();
                        if (/\\d{2}\\s+[A-Za-z]{3}\\s+\\d{4}/.test(txt)) {
                            const lines = txt.split('\\n').map(s => s.trim()).filter(Boolean);
                            header = lines.find(s => /\\d{2}\\s+[A-Za-z]{3}\\s+\\d{4}/.test(s)) || null;
                            break;
                        }
                        sib = sib.previousElementSibling;
                    }
                    if (header) break;
                    cur = cur.parentElement;
                }

                out.push({
                    href: a.getAttribute('href') || '',
                    header,
                    lines: rowText.split('\\n').map(s => s.trim()).filter(Boolean)
                });
            }
            return out;
        }"""
    )


def scrape_oddsportal_results(
    url: str,
    *,
    tournament_slug: str | None = None,
    headless: bool = True,
    max_pages: int | None = None,
    delay_range: tuple[float, float] = (1.5, 3.0),
    timeout_ms: int = 30000,
) -> tuple[list[dict[str, Any]], int]:
    """Scrape all result pages for an OddsPortal darts tournament URL.

    Returns:
        Tuple of (list of match dicts, pages_scraped).
    """
    slug = tournament_slug or extract_tournament_slug(url)
    scraped_at = datetime.now(timezone.utc).isoformat()
    results: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    pages_scraped = 0

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        context = browser.new_context(
            user_agent=config.DEFAULT_HEADERS["User-Agent"],
            viewport={"width": 1280, "height": 900},
            locale="en-US",
        )
        page = context.new_page()

        try:
            logger.info("Navigating to %s", url)
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            try:
                page.wait_for_selector('a[href*="/darts/h2h/"]', timeout=timeout_ms)
            except Exception:
                logger.warning("Timed out waiting for h2h rows on %s; attempting parse anyway", url)
            page.wait_for_timeout(1500)

            while True:
                pages_scraped += 1
                raw_rows = _extract_rows_from_page(page)
                page_added = 0

                for raw in raw_rows:
                    parsed = parse_row_lines(raw.get("lines", []))
                    if parsed is None:
                        continue
                    href = raw.get("href", "")
                    full_url = urljoin(config.ODDSPORTAL_BASE_URL, href)
                    if full_url in seen_urls:
                        continue
                    seen_urls.add(full_url)

                    match_date, stage = parse_date_stage_header(raw.get("header"))
                    item = OddsPortalMatch(
                        tournament_slug=slug,
                        match_date=match_date,
                        stage=stage,
                        home_player=parsed["home_player"],
                        away_player=parsed["away_player"],
                        home_score=parsed["home_score"],
                        away_score=parsed["away_score"],
                        home_odds=parsed["home_odds"],
                        away_odds=parsed["away_odds"],
                        match_url=full_url,
                        scraped_at=scraped_at,
                    )
                    results.append(asdict(item))
                    page_added += 1

                logger.info("Page %d scraped: %d new matches (total %d)", pages_scraped, page_added, len(results))

                if max_pages is not None and pages_scraped >= max_pages:
                    break

                next_page_num = pages_scraped + 1
                next_btn = page.get_by_role("button", name=str(next_page_num), exact=True).first
                if next_btn.count() == 0:
                    next_btn = page.get_by_role("button", name="Next", exact=True).first
                if next_btn.count() == 0 or not next_btn.is_visible() or not next_btn.is_enabled():
                    break

                delay = random.uniform(*delay_range)
                time.sleep(delay)

                next_btn.scroll_into_view_if_needed()
                next_btn.click(force=True)
                try:
                    page.wait_for_function(
                        "(n) => window.location.hash.includes(`page/${n}`)",
                        arg=next_page_num,
                        timeout=10000,
                    )
                except Exception:
                    logger.warning("Timed out waiting for #page/%d hash", next_page_num)
                page.wait_for_timeout(1500)
        finally:
            context.close()
            browser.close()

    return results, pages_scraped


def ensure_odds_table(conn: sqlite3.Connection) -> None:
    """Create the odds table and index if they do not exist."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS odds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tournament_slug TEXT NOT NULL,
            match_date TEXT,
            stage TEXT,
            home_player TEXT NOT NULL,
            away_player TEXT NOT NULL,
            home_score INTEGER,
            away_score INTEGER,
            home_odds REAL,
            away_odds REAL,
            match_url TEXT NOT NULL,
            scraped_at TEXT NOT NULL,
            UNIQUE(tournament_slug, match_url)
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_odds_tournament_slug ON odds (tournament_slug)"
    )


def _deduplicate_odds_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate odds rows on logical key (tournament_slug, match_date, home_player, away_player)."""
    deduped: dict[tuple[Any, Any, Any, Any], dict[str, Any]] = {}
    for row in rows:
        key = (
            row.get("tournament_slug"),
            row.get("match_date"),
            row.get("home_player"),
            row.get("away_player"),
        )
        existing = deduped.get(key)
        if existing is None:
            deduped[key] = row
        else:
            existing_has_odds = (
                existing.get("home_odds") is not None
                and existing.get("away_odds") is not None
            )
            new_has_odds = (
                row.get("home_odds") is not None and row.get("away_odds") is not None
            )
            if new_has_odds or not existing_has_odds:
                deduped[key] = row
    return list(deduped.values())


def get_scraped_slugs(db_path: Path | str) -> set[str]:
    """Return tournament_slug values already stored in the SQLite `odds` table."""
    path = Path(db_path)
    if not path.exists():
        return set()
    with sqlite3.connect(path) as conn:
        table_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='odds'"
        ).fetchone()
        if not table_exists:
            return set()
        rows = conn.execute(
            "SELECT DISTINCT tournament_slug FROM odds WHERE tournament_slug IS NOT NULL"
        ).fetchall()
    return {str(row[0]) for row in rows if row[0]}


def save_odds_to_db(db_path: Path | str, rows: list[dict[str, Any]]) -> int:
    """Deduplicate and upsert scraped OddsPortal rows into SQLite `odds` table."""
    deduped_rows = _deduplicate_odds_rows(rows)
    if not deduped_rows:
        return 0
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        ensure_odds_table(conn)
        conn.executemany(
            """
            DELETE FROM odds
            WHERE tournament_slug = :tournament_slug
              AND match_date IS :match_date
              AND home_player = :home_player
              AND away_player = :away_player
              AND match_url != :match_url
            """,
            deduped_rows,
        )
        conn.executemany(
            """
            INSERT INTO odds (
                tournament_slug, match_date, stage,
                home_player, away_player, home_score, away_score,
                home_odds, away_odds, match_url, scraped_at
            ) VALUES (
                :tournament_slug, :match_date, :stage,
                :home_player, :away_player, :home_score, :away_score,
                :home_odds, :away_odds, :match_url, :scraped_at
            )
            ON CONFLICT(tournament_slug, match_url) DO UPDATE SET
                match_date = excluded.match_date,
                stage = excluded.stage,
                home_player = excluded.home_player,
                away_player = excluded.away_player,
                home_score = excluded.home_score,
                away_score = excluded.away_score,
                home_odds = excluded.home_odds,
                away_odds = excluded.away_odds,
                scraped_at = excluded.scraped_at
            """,
            deduped_rows,
        )
        conn.commit()
    return len(deduped_rows)


def save_odds_to_csv(csv_path: Path | str, rows: list[dict[str, Any]]) -> Path:
    """Write scraped OddsPortal rows to a UTF-8 CSV file."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "tournament_slug",
        "match_date",
        "stage",
        "home_player",
        "away_player",
        "home_score",
        "away_score",
        "home_odds",
        "away_odds",
        "match_url",
        "scraped_at",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _clean_text(value: str) -> str:
    """Normalize unicode accents, curly apostrophes, and whitespace."""
    normalized = unicodedata.normalize("NFKD", value)
    ascii_str = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    ascii_str = ascii_str.replace("’", "'").replace("‘", "'").replace("`", "'")
    return re.sub(r"\s+", " ", ascii_str).strip()


def normalize_oddsportal_name(name: str) -> tuple[str, str | None]:
    """Normalize an OddsPortal player name into (surname_lower, first_initial_lower).

    Examples:
        "Littler L."        -> ("littler", "l")
        "van Veen G."       -> ("van veen", "g")
        "Van den Bergh D."  -> ("van den bergh", "d")
        "O'Connor W."       -> ("o'connor", "w")
        "Lauby D. Jr."      -> ("lauby", "d")
    """
    cleaned = _clean_text(name)
    cleaned = _GENERATIONAL_SUFFIX_RE.sub("", cleaned).strip()
    tokens = cleaned.split()
    if not tokens:
        return "", None

    if len(tokens) >= 2 and _INITIAL_TOKEN_RE.match(tokens[-1]):
        initial = tokens[-1].rstrip(".").lower()[0]
        surname = " ".join(tokens[:-1]).lower()
        return surname, initial

    if len(tokens) >= 2 and len(tokens[-1]) == 1 and tokens[-1].isalpha():
        initial = tokens[-1].lower()
        surname = " ".join(tokens[:-1]).lower()
        return surname, initial

    return cleaned.lower(), None


def normalize_dartconnect_name(name: str) -> str:
    """Normalize a DartConnect player name (strips seeding like '(5)' and suffixes)."""
    cleaned = _clean_text(name)
    cleaned = _SEEDING_SUFFIX_RE.sub("", cleaned).strip()
    cleaned = _GENERATIONAL_SUFFIX_RE.sub("", cleaned).strip()
    return cleaned.lower()


def names_match(dc_name: str, op_name: str) -> bool:
    """Return True if a DartConnect player name matches an OddsPortal player name."""
    dc_norm = normalize_dartconnect_name(dc_name)
    op_surname, op_initial = normalize_oddsportal_name(op_name)
    if not dc_norm or not op_surname:
        return False

    # Case 1: DartConnect stores surname only (e.g. "littler", "van veen", "o'connor")
    if dc_norm == op_surname:
        return True

    # Case 2: DartConnect stores full name (e.g. "luke littler", "dimitri van den bergh")
    suffix = " " + op_surname
    if dc_norm.endswith(suffix):
        if op_initial is None:
            return True
        return dc_norm[0] == op_initial

    return False


def match_odds_to_dartconnect(
    db_path: Path | str,
    tournament_id: str = "pdcuko25",
    tournament_slug: str | None = None,
) -> dict[str, Any]:
    """Match OddsPortal `odds` rows against DartConnect `matches` for a tournament."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        dc_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT mi, tournament_id, round_label, home_name, away_name,
                       home_score, away_score, match_start_date
                FROM matches
                WHERE tournament_id = ?
                ORDER BY rowid
                """,
                (tournament_id,),
            ).fetchall()
        ]

        if tournament_slug is not None:
            op_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM odds WHERE tournament_slug = ?",
                    (tournament_slug,),
                ).fetchall()
            ]
        else:
            op_rows = [dict(r) for r in conn.execute("SELECT * FROM odds").fetchall()]

    matched: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []

    for dc in dc_rows:
        dc_home = dc["home_name"] or ""
        dc_away = dc["away_name"] or ""
        dc_hs = dc["home_score"]
        dc_as = dc["away_score"]

        found: dict[str, Any] | None = None
        swapped = False

        for op in op_rows:
            op_home = op["home_player"]
            op_away = op["away_player"]
            op_hs = op["home_score"]
            op_as = op["away_score"]

            if (
                names_match(dc_home, op_home)
                and names_match(dc_away, op_away)
                and dc_hs == op_hs
                and dc_as == op_as
            ):
                found = op
                swapped = False
                break

            if (
                names_match(dc_home, op_away)
                and names_match(dc_away, op_home)
                and dc_hs == op_as
                and dc_as == op_hs
            ):
                found = op
                swapped = True
                break

        if found is not None:
            aligned_home_odds = found["away_odds"] if swapped else found["home_odds"]
            aligned_away_odds = found["home_odds"] if swapped else found["away_odds"]
            matched.append(
                {
                    "mi": dc["mi"],
                    "round_label": dc["round_label"],
                    "dc_home": dc_home,
                    "dc_away": dc_away,
                    "dc_home_score": dc_hs,
                    "dc_away_score": dc_as,
                    "op_home": found["home_player"],
                    "op_away": found["away_player"],
                    "op_home_odds": found["home_odds"],
                    "op_away_odds": found["away_odds"],
                    "home_odds": aligned_home_odds,
                    "away_odds": aligned_away_odds,
                    "swapped": swapped,
                    "match_date": found["match_date"],
                    "stage": found["stage"],
                    "match_url": found["match_url"],
                }
            )
        else:
            unmatched.append(dc)

    return {
        "tournament_id": tournament_id,
        "total_dc_matches": len(dc_rows),
        "total_odds_rows": len(op_rows),
        "matched_count": len(matched),
        "unmatched_count": len(unmatched),
        "matched": matched,
        "unmatched": unmatched,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape OddsPortal darts results and match against DartConnect DB."
    )
    parser.add_argument(
        "--url",
        default="https://www.oddsportal.com/darts/united-kingdom/uk-open-2025/results/",
        help="OddsPortal results URL to scrape.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=config.DEFAULT_DB_PATH,
        help="Path to SQLite database.",
    )
    parser.add_argument(
        "--tournament-id",
        default="pdcuko25",
        help="DartConnect tournament_id to match against.",
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        default=None,
        help="Optional path to also export scraped odds as CSV.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Optional max pages to scrape.",
    )
    parser.add_argument(
        "--skip-scrape",
        action="store_true",
        help="Skip scraping and only run matching against existing DB rows.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    slug = extract_tournament_slug(args.url)

    pages_scraped = 0
    if not args.skip_scrape:
        rows, pages_scraped = scrape_oddsportal_results(
            args.url,
            tournament_slug=slug,
            max_pages=args.max_pages,
        )
        saved = save_odds_to_db(args.db_path, rows)
        print(f"Scraped {len(rows)} rows across {pages_scraped} pages; upserted {saved} rows to {args.db_path}")
        if args.csv_out is not None:
            csv_path = save_odds_to_csv(args.csv_out, rows)
            print(f"Saved CSV to {csv_path}")

    summary = match_odds_to_dartconnect(
        args.db_path,
        tournament_id=args.tournament_id,
        tournament_slug=slug,
    )
    print(
        f"Matched {summary['matched_count']}/{summary['total_dc_matches']} "
        f"DartConnect matches (from {summary['total_odds_rows']} OddsPortal rows)."
    )
    for m in summary["matched"][:10]:
        swap_flag = " [SWAPPED]" if m["swapped"] else ""
        print(
            f"  {m['round_label']}: {m['dc_home']} {m['dc_home_score']}-{m['dc_away_score']} {m['dc_away']} "
            f"| odds: {m['home_odds']} / {m['away_odds']}{swap_flag}"
        )
    if summary["unmatched"]:
        print("Unmatched DartConnect matches:")
        for u in summary["unmatched"]:
            print(f"  {u['round_label']}: {u['home_name']} {u['home_score']}-{u['away_score']} {u['away_name']}")


if __name__ == "__main__":
    main()
