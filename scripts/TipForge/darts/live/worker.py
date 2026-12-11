"""Live polling worker for SofaScore + TippmixPro + Phase Evaluator + Telegram Notifier."""

from __future__ import annotations

import argparse
import time

from live.evaluator import LiveEvaluator, append_live_log
from live.notifier import AlertTracker, dispatch_alerts
from live.sofascore_live import SofaScoreLiveClient
from live.tippmix_live import DEFAULT_TIPPMIX_DARTS_URL, TippmixScrapeResult, fetch_tippmix_matches


def run_poll_cycle(
    sofa_client: SofaScoreLiveClient,
    evaluator: LiveEvaluator,
    tracker: AlertTracker,
    min_edge: float = 0.05,
    to: str = "owner",
    dry_run: bool = False,
    use_tippmix: bool = True,
    tippmix_url: str = DEFAULT_TIPPMIX_DARTS_URL,
) -> dict[str, object]:
    """Execute one poll-evaluate-log-notify cycle."""
    events = sofa_client.get_live_and_scheduled_states(include_scheduled=True, fetch_pbp_for_live=True)

    if use_tippmix:
        tm_res = fetch_tippmix_matches(url=tippmix_url)
    else:
        tm_res = TippmixScrapeResult(matches=[], ok=True, status="skipped (--no-tippmix)")

    evaluated = evaluator.evaluate_all(events, tippmix_matches=tm_res.matches)
    logged_count = append_live_log(evaluated)
    alerts = dispatch_alerts(
        evaluated=evaluated,
        tracker=tracker,
        min_edge=min_edge,
        to=to,
        dry_run=dry_run,
    )

    live_count = sum(1 for ev in events if ev.is_live)
    return {
        "sofascore_total": len(events),
        "sofascore_live": live_count,
        "tippmix_ok": tm_res.ok,
        "tippmix_status": tm_res.status,
        "tippmix_matches": len(tm_res.matches),
        "evaluated": len(evaluated),
        "logged": logged_count,
        "alerts_sent": len(alerts),
        "alerts": alerts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live Darts SofaScore + TippmixPro polling worker")
    parser.add_argument("--interval", type=int, default=25, help="Polling interval in seconds (default: 25)")
    parser.add_argument("--once", action="store_true", help="Run a single poll cycle and exit")
    parser.add_argument("--min-edge", type=float, default=0.05, help="Minimum edge threshold for alerts (default: 0.05)")
    parser.add_argument("--dry-run", action="store_true", help="Do not send real Telegram messages")
    parser.add_argument("--to", choices=("owner", "group", "channel"), default="owner", help="Telegram target")
    parser.add_argument("--no-tippmix", action="store_true", help="Skip TippmixPro Playwright scraping")
    parser.add_argument("--tippmix-url", default=DEFAULT_TIPPMIX_DARTS_URL, help="TippmixPro darts URL")
    args = parser.parse_args(argv)

    sofa_client = SofaScoreLiveClient()
    evaluator = LiveEvaluator()
    tracker = AlertTracker(cooldown_seconds=300.0)

    while True:
        summary = run_poll_cycle(
            sofa_client=sofa_client,
            evaluator=evaluator,
            tracker=tracker,
            min_edge=args.min_edge,
            to=args.to,
            dry_run=args.dry_run,
            use_tippmix=not args.no_tippmix,
            tippmix_url=args.tippmix_url,
        )
        print(
            f"[worker] sofa={summary['sofascore_total']} (live={summary['sofascore_live']}) | "
            f"tippmix={summary['tippmix_matches']} ({summary['tippmix_status']}) | "
            f"logged={summary['logged']} | alerts={summary['alerts_sent']}"
        )
        for msg in summary["alerts"]:  # type: ignore[union-attr]
            print("--- ALERT ---")
            print(msg)

        if args.once:
            break
        time.sleep(max(1, args.interval))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
