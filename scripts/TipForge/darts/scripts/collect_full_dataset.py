"""Full 2022-2025 historical data collection script for DartConnect and OddsPortal."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path
from typing import Any

from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from scrapers.dartconnect_discovery import DartConnectDiscoveryClient
from scrapers.dartconnect_recap import (
    DartConnectRecapScraper,
    RecapStorage,
    seed_from_db,
)
from scrapers.oddsportal_darts import (
    get_scraped_slugs,
    save_odds_to_db,
    scrape_oddsportal_results,
)

logger = logging.getLogger(__name__)

PDC_TV_MAJORS: tuple[tuple[str, str], ...] = (
    ("world", "pdc-world-championship"),
    ("world", "premier-league"),
    ("world", "world-matchplay"),
    ("world", "world-grand-prix"),
    ("world", "grand-slam"),
    ("united-kingdom", "uk-open"),
    ("europe", "european-championship"),
    ("world", "players-championship-finals"),
)


def is_target_pdc_event(
    event: dict[str, Any],
    *,
    include_challenge_tour: bool = False,
) -> bool:
    """Return True if a PDC archive event is Players Championship, UK Open, or optional Challenge Tour."""
    tid = str(event.get("id") or "").strip().lower()
    title = str(event.get("dctv_title") or event.get("title") or "").strip().lower()

    if tid.startswith("pdcpc") or (
        "pdc players championship" in title and "qualifier" not in title
    ):
        return True
    if tid.startswith("pdcuko") or (
        "pdc uk open" in title and "qualifier" not in title
    ):
        return True
    if include_challenge_tour and (
        tid.startswith("pdcct") or "pdc challenge tour" in title
    ):
        return True
    return False


def is_target_wdf_event(event: dict[str, Any]) -> bool:
    """Return True for WDF archive events (validates non-empty tournament ID)."""
    return bool(str(event.get("id") or "").strip())


def estimate_match_count(tid: str, title: str, category: str) -> int:
    """Estimate completed match count for dry-run reporting."""
    tid_l = tid.lower()
    title_l = title.lower()
    if tid_l.startswith("pdcuko") or "uk open" in title_l:
        return 159
    if tid_l.startswith("pdcct") or "challenge tour" in title_l:
        return 153
    if tid_l.startswith("pdcpc") or "players championship" in title_l:
        return 127
    if category == "wdf" and "world championship" in title_l:
        return 82
    if category == "wdf":
        return 50
    return 100


def build_oddsportal_targets(
    years: list[int],
    *,
    include_modus: bool = False,
) -> list[dict[str, str]]:
    """Build OddsPortal tournament URL targets for 2022-2025 (and cross-year seasons)."""
    targets: list[dict[str, str]] = []
    seen_slugs: set[str] = set()
    base = config.ODDSPORTAL_BASE_URL.rstrip("/")

    def _add(region: str, slug: str) -> None:
        if slug in seen_slugs:
            return
        seen_slugs.add(slug)
        targets.append(
            {
                "slug": slug,
                "url": f"{base}/darts/{region}/{slug}/results/",
            }
        )

    for region, base_slug in PDC_TV_MAJORS:
        for year in years:
            if base_slug == "pdc-world-championship":
                _add(region, f"{base_slug}-{year - 1}-{year}")
                if year == max(years):
                    _add(region, f"{base_slug}-{year}-{year + 1}")
            else:
                _add(region, f"{base_slug}-{year}")

    for year in years:
        _add("world", f"wdf-world-championship-{year}")

    if include_modus:
        for year in years:
            _add("world", f"modus-super-series-{year}")

    return targets


async def discover_dartconnect_events(
    years: list[int],
    *,
    include_challenge_tour: bool = False,
    include_wdf: bool = False,
) -> list[dict[str, Any]]:
    """Discover filtered DartConnect archive events across the requested years."""
    discovered: list[dict[str, Any]] = []
    seen_tids: set[str] = set()

    async with DartConnectDiscoveryClient() as client:
        for year in years:
            pdc_events = await client.get_all_archive_events("pdc", year)
            for ev in pdc_events:
                if not is_target_pdc_event(
                    ev, include_challenge_tour=include_challenge_tour
                ):
                    continue
                tid = str(ev.get("id") or "").strip()
                if not tid or tid in seen_tids:
                    continue
                seen_tids.add(tid)
                title = str(ev.get("dctv_title") or ev.get("title") or "").strip() or None
                start_date = ev.get("start_date")
                discovered.append(
                    {
                        "tournament_id": tid,
                        "category": "pdc",
                        "title": title,
                        "start_date": str(start_date) if start_date is not None else None,
                        "year": year,
                        "estimated_matches": estimate_match_count(tid, title or "", "pdc"),
                    }
                )

            if include_wdf:
                wdf_events = await client.get_all_archive_events("wdf", year)
                for ev in wdf_events:
                    if not is_target_wdf_event(ev):
                        continue
                    tid = str(ev.get("id") or "").strip()
                    if not tid or tid in seen_tids:
                        continue
                    seen_tids.add(tid)
                    title = str(ev.get("dctv_title") or ev.get("title") or "").strip() or None
                    start_date = ev.get("start_date")
                    discovered.append(
                        {
                            "tournament_id": tid,
                            "category": "wdf",
                            "title": title,
                            "start_date": (
                                str(start_date) if start_date is not None else None
                            ),
                            "year": year,
                            "estimated_matches": estimate_match_count(
                                tid, title or "", "wdf"
                            ),
                        }
                    )

    return discovered


async def run_dartconnect_collection(
    events: list[dict[str, Any]],
    *,
    db_path: Path,
    concurrency: int = config.MAX_CONCURRENCY,
    batch_size: int = 25,
) -> dict[str, Any]:
    """Fetch match lists, save tournament metadata, and scrape recaps in batches."""
    if db_path.resolve() != config.DEFAULT_DB_PATH.resolve():
        seeded = seed_from_db(config.DEFAULT_DB_PATH, db_path)
        if seeded:
            logger.info("Seeded %s from %s", db_path, config.DEFAULT_DB_PATH)

    all_match_pairs: list[tuple[str, str | None]] = []
    with RecapStorage(db_path) as storage:
        async with DartConnectDiscoveryClient() as disc:
            total_events = len(events)
            pbar_disc = tqdm(
                events,
                desc="DartConnect Discovery",
                unit="event",
                dynamic_ncols=True,
            )
            for idx, ev in enumerate(pbar_disc, start=1):
                tid = ev["tournament_id"]
                pbar_disc.set_postfix_str(tid)
                try:
                    info = await disc.get_tournament_matches(tid)
                except Exception as exc:
                    logger.warning(
                        "[%d/%d] Failed match discovery for %s (%s): %s",
                        idx,
                        total_events,
                        tid,
                        ev.get("title"),
                        exc,
                    )
                    continue

                completed = info["matches_completed"]
                live = info["matches_live"]
                storage.save_tournament(
                    tournament_id=tid,
                    category=ev.get("category"),
                    title=ev.get("title"),
                    start_date=ev.get("start_date"),
                    matches_completed_count=len(completed),
                    matches_live_count=len(live),
                    raw_payload=info["raw"],
                )
                for m in completed:
                    mi = m.get("mi")
                    if mi:
                        all_match_pairs.append((str(mi), tid))

        scraper = DartConnectRecapScraper(concurrency=concurrency)
        summary = await scraper.scrape_matches(
            match_items=all_match_pairs,
            storage=storage,
            skip_existing=True,
            batch_size=batch_size,
        )
        summary["db_stats"] = storage.get_stats()
    return summary


def run_oddsportal_collection(
    targets: list[dict[str, str]],
    *,
    db_path: Path,
    force: bool = False,
) -> dict[str, Any]:
    """Scrape OddsPortal closing odds for target tournaments, skipping already-scraped slugs."""
    scraped_slugs = set() if force else get_scraped_slugs(db_path)
    skipped_slugs: list[str] = []
    collected_slugs: list[str] = []
    failed_slugs: list[dict[str, str]] = []
    total_rows_saved = 0

    pbar_op = tqdm(
        targets,
        desc="OddsPortal Tournaments",
        unit="event",
        dynamic_ncols=True,
    )
    for idx, target in enumerate(pbar_op, start=1):
        slug = target["slug"]
        url = target["url"]
        pbar_op.set_postfix_str(slug)
        if slug in scraped_slugs:
            skipped_slugs.append(slug)
            logger.info("[%d/%d] Skipping already-scraped slug: %s", idx, len(targets), slug)
            continue

        logger.info("[%d/%d] Scraping OddsPortal: %s (%s)", idx, len(targets), slug, url)
        try:
            rows, pages_scraped = scrape_oddsportal_results(url, tournament_slug=slug)
            if rows:
                saved = save_odds_to_db(db_path, rows)
                total_rows_saved += saved
                collected_slugs.append(slug)
                logger.info(
                    "Saved %d rows across %d pages for %s",
                    saved,
                    pages_scraped,
                    slug,
                )
            else:
                logger.warning("No rows found for %s (%s)", slug, url)
        except Exception as exc:
            logger.warning("Failed OddsPortal scrape for %s: %s", slug, exc)
            failed_slugs.append({"slug": slug, "error": str(exc)})

    return {
        "targets_total": len(targets),
        "skipped_slugs": len(skipped_slugs),
        "collected_slugs": len(collected_slugs),
        "total_rows_saved": total_rows_saved,
        "failed": failed_slugs,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect full 2022-2025 DartConnect + OddsPortal historical dataset."
    )
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=list(config.FULL_COLLECTION_YEARS),
        help="Years to collect (default: 2022 2023 2024 2025).",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=config.FULL_DB_PATH,
        help=f"Target SQLite database path (default: {config.FULL_DB_PATH}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run discovery only and print tournament/estimated match counts without scraping.",
    )
    parser.add_argument(
        "--skip-dartconnect",
        action="store_true",
        help="Skip DartConnect collection.",
    )
    parser.add_argument(
        "--skip-oddsportal",
        action="store_true",
        help="Skip OddsPortal collection.",
    )
    parser.add_argument(
        "--include-challenge-tour",
        action="store_true",
        help="Include PDC Challenge Tour events in DartConnect discovery.",
    )
    parser.add_argument(
        "--include-wdf",
        action="store_true",
        help="Include WDF events in DartConnect discovery.",
    )
    parser.add_argument(
        "--include-modus",
        action="store_true",
        help="Include Modus Super Series in OddsPortal targets.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-scrape OddsPortal slugs even if already present in SQLite.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=config.MAX_CONCURRENCY,
        help=f"DartConnect HTTP concurrency (default: {config.MAX_CONCURRENCY}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=25,
        help="DartConnect SQLite checkpoint batch size (default: 25).",
    )
    return parser.parse_args()


async def _async_main(args: argparse.Namespace) -> list[dict[str, str]]:
    config.ensure_directories()

    dc_events: list[dict[str, Any]] = []
    if not args.skip_dartconnect:
        dc_events = await discover_dartconnect_events(
            args.years,
            include_challenge_tour=args.include_challenge_tour,
            include_wdf=args.include_wdf,
        )

    op_targets: list[dict[str, str]] = []
    if not args.skip_oddsportal:
        op_targets = build_oddsportal_targets(
            args.years,
            include_modus=args.include_modus,
        )

    if args.dry_run:
        est_matches = sum(ev["estimated_matches"] for ev in dc_events)
        by_year: dict[int, int] = {}
        by_cat: dict[str, int] = {}
        for ev in dc_events:
            by_year[ev["year"]] = by_year.get(ev["year"], 0) + 1
            by_cat[ev["category"]] = by_cat.get(ev["category"], 0) + 1

        print("=== DRY RUN SUMMARY ===")
        print(f"Target DB: {args.db}")
        print(f"Years: {args.years}")
        if not args.skip_dartconnect:
            print(f"DartConnect tournaments discovered: {len(dc_events)}")
            print(f"  By category: {by_cat}")
            print(f"  By year: {dict(sorted(by_year.items()))}")
            print(f"  Estimated DartConnect matches: ~{est_matches:,}")
        if not args.skip_oddsportal:
            existing_slugs = get_scraped_slugs(args.db)
            pending_op = [t for t in op_targets if args.force or t["slug"] not in existing_slugs]
            print(
                f"OddsPortal target tournaments: {len(op_targets)} "
                f"(already in DB: {len(op_targets) - len(pending_op)}, pending: {len(pending_op)})"
            )
        return []

    if not args.skip_dartconnect and dc_events:
        dc_summary = await run_dartconnect_collection(
            dc_events,
            db_path=args.db,
            concurrency=args.concurrency,
            batch_size=args.batch_size,
        )
        print("DartConnect collection summary:", dc_summary)

    return op_targets


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _parse_args()
    op_targets = asyncio.run(_async_main(args))

    if not args.dry_run and not args.skip_oddsportal and op_targets:
        op_summary = run_oddsportal_collection(
            op_targets,
            db_path=args.db,
            force=args.force,
        )
        print("OddsPortal collection summary:", op_summary)


if __name__ == "__main__":
    main()
