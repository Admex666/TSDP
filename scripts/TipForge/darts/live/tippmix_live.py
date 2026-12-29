"""Playwright scraper for TippmixPro live & upcoming darts odds.

Navigates to TippmixPro, dismisses OneTrust/CMS modals via JS click,
switches into ``iframe[src*='sports2']``, and extracts match cards
without crashing if the browser or site is unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime as dt
import re
from typing import Any

DEFAULT_TIPPMIX_DARTS_URL = (
    "https://www.tippmixpro.hu/hu/fogadas/i/bajnoksag-lokacio/darts/45/vilag/240/pdc-vb-2027/291573949407727616"
)


@dataclass
class TippmixMatchOdds:
    """Single darts match card extracted from TippmixPro."""

    home_player: str
    away_player: str
    home_odds: float
    away_odds: float
    is_live: bool = False
    match_time_or_status: str = ""
    source_url: str = DEFAULT_TIPPMIX_DARTS_URL


@dataclass
class TippmixSetOdds:
    """Set-winner market odds extracted from a TippmixPro match detail page."""

    timestamp_utc: str
    home_player: str
    away_player: str
    market_name: str
    home_odds: float
    away_odds: float
    is_live: bool = True
    source_url: str = DEFAULT_TIPPMIX_DARTS_URL


@dataclass
class TippmixScrapeResult:
    """Result container for TippmixPro scraping."""

    matches: list[TippmixMatchOdds] = field(default_factory=list)
    set_odds: list[TippmixSetOdds] = field(default_factory=list)
    ok: bool = True
    status: str = "ok"


def _parse_odds_float(text: str) -> float | None:
    cleaned = text.strip().replace(",", ".")
    m = re.search(r"\b(\d+\.\d{1,3})\b", cleaned)
    if not m:
        return None
    val = float(m.group(1))
    return val if val > 1.0 else None


def _dismiss_modals(page: Any) -> None:
    """Dismiss OneTrust cookie banner and any CMS overlay modals via JS click."""
    selectors = [
        "#onetrust-accept-btn-handler",
        "button[id*='onetrust-accept']",
        ".onetrust-close-btn-handler",
        "[data-testid='cookie-accept']",
        "button[aria-label='Bezárás']",
        "button[aria-label='Close']",
    ]
    for sel in selectors:
        try:
            loc = page.locator(sel).first
            if loc.count() > 0:
                loc.evaluate("el => el.click()")
                page.wait_for_timeout(300)
        except Exception:
            continue


def _extract_cards_with_links_from_frame(
    frame: Any,
    source_url: str,
) -> tuple[list[TippmixMatchOdds], list[tuple[TippmixMatchOdds, str]]]:
    """Extract match cards and live detail links from the TippmixPro ``sports2`` iframe DOM."""
    js_extract = r"""
    () => {
        const results = [];
        // Altenar / sports2 match containers
        const cardSelectors = [
            ".EventItem",
            "[class*='EventBox']",
            "[class*='event-row']",
            "[class*='EventRow']",
            "[data-testid*='event']",
            "article",
            "tr"
        ];
        let cards = [];
        for (const sel of cardSelectors) {
            const found = Array.from(document.querySelectorAll(sel));
            if (found.length > 0) {
                cards = found;
                break;
            }
        }
        // Fallback: scan blocks that contain at least 2 decimal odds buttons
        if (cards.length === 0) {
            cards = Array.from(document.querySelectorAll("div")).filter(el => {
                const btns = el.querySelectorAll("button, [role='button']");
                return btns.length >= 2 && btns.length <= 6 && el.innerText.split('\n').length <= 12;
            });
        }

        const MARKET_LABEL_RE = /^(hazai|vendég|döntetlen|több,\s*mint|kevesebb,\s*mint|over|under|draw|home|away|1|x|2)\b/i;
        const NON_NAME_RE = /^(\d+([.,]\d+)?|\d{1,2}:\d{2}|\d{1,2}\.\d{2}|élő|live|\d+\.\s*játszma.*|\d+\.\s*leg.*)$/i;

        const seen = new Set();
        for (const card of cards) {
            const text = (card.innerText || "").trim();
            if (!text || text.length < 6) continue;

            // Extract competitor names (flatten multi-line wrappers and deduplicate)
            const nameEls = card.querySelectorAll(
                "[class*='Competitor'], [class*='competitor'], [class*='Participant'], [class*='participant'], [class*='team'], [class*='Team'], [class*='Player'], [class*='player']"
            );
            const rawNames = Array.from(nameEls)
                .flatMap(e => (e.innerText || "").split("\n"))
                .map(n => n.trim())
                .filter(n => n && !MARKET_LABEL_RE.test(n) && !NON_NAME_RE.test(n));
            let names = Array.from(new Set(rawNames));

            if (names.length < 2) {
                // Exclude odds group text so market labels never leak into player names
                const clone = card.cloneNode(true);
                clone.querySelectorAll("[class*='OddsGroup'], [class*='ButtonsGroup'], button, [role='button']").forEach(el => el.remove());
                const lines = (clone.innerText || "").split("\n").map(l => l.trim()).filter(Boolean);
                const candidateNames = lines.filter(l => l.length >= 3 && !MARKET_LABEL_RE.test(l) && !NON_NAME_RE.test(l));
                if (candidateNames.length >= 2) {
                    names = candidateNames.slice(0, 2);
                }
            }

            // Extract Head-to-Head / Match Winner (1-2) odds:
            // Prefer a 2-column ButtonsGroup whose buttons are not Over/Under or Draw
            let odds = [];
            const btnGroups = Array.from(card.querySelectorAll("[class*='ButtonsGroup']"));
            for (const grp of btnGroups) {
                const btns = Array.from(grp.querySelectorAll("button, [role='button']"));
                if (btns.length !== 2) continue;
                const grpText = (grp.innerText || "").toLowerCase();
                if (grpText.includes("több, mint") || grpText.includes("kevesebb, mint") || grpText.includes("döntetlen")) {
                    continue;
                }
                const parsed = [];
                for (const b of btns) {
                    const m = (b.innerText || "").replace(",", ".").match(/\b(\d+\.\d{1,3})\b/);
                    if (m) parsed.push(parseFloat(m[1]));
                }
                if (parsed.length === 2) {
                    odds = parsed;
                    break;
                }
            }

            // Fallback odds extraction if no 2-column ButtonsGroup matched
            if (odds.length < 2) {
                const oddEls = card.querySelectorAll(
                    "button, [class*='Odd'], [class*='odd'], [class*='Price'], [class*='price']"
                );
                for (const o of oddEls) {
                    const oText = (o.innerText || "").trim();
                    if (/^(több|kevesebb|döntetlen)/i.test(oText)) continue;
                    const m = oText.replace(",", ".").match(/\b(\d+\.\d{1,3})\b/);
                    if (m) {
                        odds.push(parseFloat(m[1]));
                    }
                }
            }

            if (names.length >= 2 && odds.length >= 2) {
                const home = names[0];
                const away = names[1];
                const key = `${home}|${away}`;
                if (seen.has(key)) continue;
                seen.add(key);

                const lower = text.toLowerCase();
                const isLive = card.classList.contains("EventItem--isLive") || lower.includes("élő") || lower.includes("live") || lower.includes("játszma") || lower.includes("leg");
                const timeMatch = text.match(/\b(\d{1,2}:\d{2}|Ma\s+\d{1,2}:\d{2}|Holnap\s+\d{1,2}:\d{2}|Élő)\b/i);
                const linkEl = card.querySelector("a[href]");
                const detailHref = linkEl ? (linkEl.getAttribute("href") || "") : "";
                results.push({
                    home_player: home,
                    away_player: away,
                    home_odds: odds[0],
                    away_odds: odds[1],
                    is_live: isLive,
                    match_time_or_status: timeMatch ? timeMatch[0] : (isLive ? "LIVE" : ""),
                    detail_href: detailHref,
                });
            }
        }
        return results;
    }
    """
    raw_cards = frame.evaluate(js_extract)
    matches: list[TippmixMatchOdds] = []
    live_links: list[tuple[TippmixMatchOdds, str]] = []
    for item in raw_cards or []:
        h_odds = float(item.get("home_odds", 0.0))
        a_odds = float(item.get("away_odds", 0.0))
        if h_odds > 1.0 and a_odds > 1.0:
            match_obj = TippmixMatchOdds(
                home_player=str(item["home_player"]).strip(),
                away_player=str(item["away_player"]).strip(),
                home_odds=h_odds,
                away_odds=a_odds,
                is_live=bool(item.get("is_live", False)),
                match_time_or_status=str(item.get("match_time_or_status", "")).strip(),
                source_url=source_url,
            )
            matches.append(match_obj)
            href = str(item.get("detail_href", "")).strip()
            if match_obj.is_live and href:
                live_links.append((match_obj, href))
    return matches, live_links


def _extract_cards_from_frame(frame: Any, source_url: str) -> list[TippmixMatchOdds]:
    """Extract match cards from the TippmixPro ``sports2`` iframe DOM."""
    matches, _ = _extract_cards_with_links_from_frame(frame, source_url=source_url)
    return matches


def _to_sports2_detail_url(href: str) -> str:
    """Convert a TippmixPro event href into the direct ``sports2`` iframe detail URL."""
    url = href.strip()
    if "www.tippmixpro.hu/hu/fogadas/i/" in url:
        url = url.replace("www.tippmixpro.hu/hu/fogadas/i/", "sports2.tippmixpro.hu/hu/")
    if url.startswith("/"):
        url = f"https://sports2.tippmixpro.hu{url}"
    if not url.rstrip("/").endswith("/all"):
        url = url.rstrip("/") + "/all"
    return url


_SET_WINNER_MARKET_RE = re.compile(
    r"^(ki nyeri\?\s*-\s*\d+\.\s*játszma|\d+\.\s*játszma\s+győztese|következő\s+játszma)\b",
    re.IGNORECASE,
)


def _extract_set_odds_from_detail_frame(
    frame: Any,
    home_player: str,
    away_player: str,
    is_live: bool,
    source_url: str,
    timestamp_utc: str,
) -> list[TippmixSetOdds]:
    """Extract set-winner markets (e.g. ``Ki nyeri? - 6. játszma``) from a match detail frame."""
    js_markets = r"""
    () => {
        const out = [];
        const markets = Array.from(document.querySelectorAll(".Market"));
        for (const m of markets) {
            const titleEl = m.querySelector(".Market__CollapseText, .Market__Legend");
            const title = titleEl ? (titleEl.innerText || "").trim() : "";
            if (!title) continue;
            const items = Array.from(m.querySelectorAll(".Market__OddsGroupItem"));
            if (items.length !== 2) continue;
            const parsed = items.map(el => (el.innerText || "").trim());
            out.push({ title, items: parsed });
        }
        return out;
    }
    """
    raw_markets = frame.evaluate(js_markets) or []
    results: list[TippmixSetOdds] = []
    home_low = home_player.lower()
    away_low = away_player.lower()

    for m in raw_markets:
        title = str(m.get("title", "")).strip()
        title_low = title.lower()
        if "leg" in title_low or "+" in title_low:
            continue
        if not _SET_WINNER_MARKET_RE.match(title):
            continue

        items = m.get("items") or []
        if len(items) != 2:
            continue

        odds_vals: list[float | None] = [_parse_odds_float(str(it)) for it in items]
        if odds_vals[0] is None or odds_vals[1] is None:
            continue

        item0_low = str(items[0]).lower()
        item1_low = str(items[1]).lower()
        if away_low in item0_low and home_low in item1_low:
            h_odds, a_odds = odds_vals[1], odds_vals[0]
        else:
            h_odds, a_odds = odds_vals[0], odds_vals[1]

        results.append(
            TippmixSetOdds(
                timestamp_utc=timestamp_utc,
                home_player=home_player,
                away_player=away_player,
                market_name=title,
                home_odds=h_odds,
                away_odds=a_odds,
                is_live=is_live,
                source_url=source_url,
            )
        )
    return results


def fetch_tippmix_matches(
    url: str = DEFAULT_TIPPMIX_DARTS_URL,
    headless: bool = True,
    timeout_ms: int = 20000,
    max_live_detail: int = 5,
) -> TippmixScrapeResult:
    """Scrape TippmixPro darts odds using sync Playwright.

    Always returns a ``TippmixScrapeResult`` without raising on browser/network errors.
    """
    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:
        return TippmixScrapeResult(matches=[], set_odds=[], ok=False, status=f"Playwright import unavailable: {exc}")

    def _run_scrape() -> TippmixScrapeResult:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=headless)
            context = browser.new_context(
                viewport={"width": 1440, "height": 900},
                locale="hu-HU",
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/131.0.0.0 Safari/537.36"
                ),
            )
            page = context.new_page()
            page.set_default_timeout(timeout_ms)
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            page.wait_for_timeout(2000)

            _dismiss_modals(page)

            iframe_loc = page.locator("iframe[src*='sports2']").first
            iframe_loc.wait_for(state="attached", timeout=timeout_ms)
            frame_handle = iframe_loc.element_handle()
            if frame_handle is None:
                browser.close()
                return TippmixScrapeResult(matches=[], set_odds=[], ok=False, status="sports2 iframe handle not found")

            frame = frame_handle.content_frame()
            if frame is None:
                browser.close()
                return TippmixScrapeResult(matches=[], set_odds=[], ok=False, status="sports2 content frame unavailable")

            # Wait briefly for odds buttons to hydrate inside sports2 iframe
            frame.wait_for_timeout(3000)
            matches, live_links = _extract_cards_with_links_from_frame(frame, source_url=url)

            set_odds: list[TippmixSetOdds] = []
            ts_utc = dt.datetime.now(dt.timezone.utc).isoformat()
            for match_obj, href in live_links[:max(0, max_live_detail)]:
                detail_url = _to_sports2_detail_url(href)
                try:
                    frame.goto(detail_url, wait_until="domcontentloaded", timeout=timeout_ms)
                    frame.wait_for_selector(".Market", timeout=min(timeout_ms, 5000))
                    frame.wait_for_timeout(500)
                    extracted = _extract_set_odds_from_detail_frame(
                        frame,
                        home_player=match_obj.home_player,
                        away_player=match_obj.away_player,
                        is_live=match_obj.is_live,
                        source_url=href,
                        timestamp_utc=ts_utc,
                    )
                    set_odds.extend(extracted)
                except Exception:
                    continue

            browser.close()

            status = f"ok ({len(matches)} matches, {len(set_odds)} set markets)" if matches else "ok (0 matches found on page)"
            return TippmixScrapeResult(matches=matches, set_odds=set_odds, ok=True, status=status)

    try:
        import asyncio
        from concurrent.futures import ThreadPoolExecutor
        import json
        import subprocess
        import sys

        if sys.platform == "win32" and isinstance(
            asyncio.get_event_loop_policy(),
            getattr(asyncio, "WindowsSelectorEventLoopPolicy", type(None)),
        ):
            proc = subprocess.run(
                [sys.executable, "-m", "live.tippmix_live", url, "1" if headless else "0", str(timeout_ms)],
                capture_output=True,
                text=True,
                timeout=max(30, timeout_ms // 1000 + 25),
            )
            if proc.returncode == 0 and proc.stdout.strip():
                payload = json.loads(proc.stdout.strip().splitlines()[-1])
                matches = [TippmixMatchOdds(**m) for m in payload.get("matches", [])]
                set_odds = [TippmixSetOdds(**s) for s in payload.get("set_odds", [])]
                return TippmixScrapeResult(
                    matches=matches,
                    set_odds=set_odds,
                    ok=bool(payload.get("ok", True)),
                    status=str(payload.get("status", "ok")),
                )
            err = (proc.stderr or proc.stdout or "").strip()
            return TippmixScrapeResult(matches=[], ok=False, status=f"TippmixPro scrape error: {err[:200]}")

        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(_run_scrape).result()
    except Exception as exc:
        return TippmixScrapeResult(matches=[], ok=False, status=f"TippmixPro scrape error: {exc}")


if __name__ == "__main__":
    from dataclasses import asdict
    import json
    import sys

    _url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_TIPPMIX_DARTS_URL
    _headless = (sys.argv[2] == "1") if len(sys.argv) > 2 else True
    _timeout = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
    _res = fetch_tippmix_matches(url=_url, headless=_headless, timeout_ms=_timeout)
    print(
        json.dumps(
            {
                "ok": _res.ok,
                "status": _res.status,
                "matches": [asdict(m) for m in _res.matches],
                "set_odds": [asdict(s) for s in _res.set_odds],
            }
        )
    )
