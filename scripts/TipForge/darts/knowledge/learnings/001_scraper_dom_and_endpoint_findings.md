# Learning 001: Scraper DOM & Endpoint Findings

- **Date:** 2026-12-06
- **Context:** Initial test collection for DartConnect (`pdcuko25`, `wdflakeside26`) and OddsPortal (`uk-open-2025`).

## Key Findings

1. **Legacy `E:\Data\TSDP\modules\oddsportal.py` vs. Current OddsPortal DOM:**
   - The legacy Selenium helper (`scrape_oddsportal_fixed`) waits on `div.eventRow`, `div[data-testid='game-row']`, and `div[data-testid^='odd-container']`.
   - OddsPortal's current Next.js/Tailwind frontend no longer renders those selectors (`0` matches, causing `TimeoutException`).
   - `scrapers/oddsportal_darts.py` uses Playwright (`a[href*="/darts/h2h/"]` rows + preceding date/stage headers + pagination), successfully scraping `4` pages (`158`–`159` rows) for `uk-open-2025`.

2. **DartConnect Matches Endpoint:**
   - `GET /api/event/{id}/matches` returns `405 Method Not Allowed`, whereas **`POST /api/event/{id}/matches`** (with `X-XSRF-TOKEN`) reliably returns `200 OK` with `payload.completed` and `payload.live`.
   - `GET /event/{tournament_id}/state/matches` can return empty `[]` (`persisted_fetch` cold) on archived tournaments, so `POST /api/event/{id}/matches` should be primary with `state/matches` as fallback.

3. **DartConnect Set-Play & Leg Darts:**
   - In `legs`, `home_darts_thrown` / `away_darts_thrown` are populated for the leg winner and `None` for the leg loser.
   - In set-play events (e.g. `wdflakeside26`), `matches.home_score`/`away_score` reflect sets won, while `legs.set_index` and `legs.set_game_number` track set/leg numbering.

4. **Name Matching (`OddsPortal` ↔ `DartConnect`):**
   - OddsPortal uses abbreviated names (`"Littler L."`, `"van Veen G."`, `"Van den Bergh D."`, `"O'Connor W."`, `"Lauby D. Jr."`), while DartConnect includes full names and occasional seeding suffixes like `"(5)"`.
   - Normalizing surnames + first initial + scores (with home/away swap handling) achieved `15 / 15` (`100%`) matching on the `pdcuko25` test set.
