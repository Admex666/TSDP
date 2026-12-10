# Canonical Data Sources

This document defines the authoritative data sources, endpoints, schemas, and coverage boundaries for the Darts Betting & Analytics project (derived from `handover.md`).

---

## 1. DartConnect (`tv.dartconnect.com` & `recap.dartconnect.com`)

- **Transport:** 100% pure HTTP JSON (Laravel + Inertia.js behind Cloudflare). No browser/Playwright, authentication, or CAPTCHA required.
- **Valid Categories:** `pdc`, `wdf`, `wsdt`, `dartconnect`.

### Discovery Endpoints (`tv.dartconnect.com`)
1. **XSRF Token:**
   - `GET https://tv.dartconnect.com/events/{category}` → stores `XSRF-TOKEN` cookie.
2. **Tournament Archive:**
   - `POST https://tv.dartconnect.com/api/events/{category}/archive/count` (header `X-XSRF-TOKEN`) → returns yearly tournament counts (`{years, count, year}`).
   - `POST https://tv.dartconnect.com/api/events/{category}/archive` with JSON body `{"year": <int>, "offset": <int>, "limit": <int>}` → returns tournament objects (`id`, `dctv_title`, `start_date`, `expiration_date`, `country_code`, `avg_ppr`, `champions`).
   - Also available: `POST /api/events/{category}/scheduled` and `POST /api/events/{category}/soon`.
3. **Tournament Matches (no XSRF required):**
   - `GET https://tv.dartconnect.com/event/{tournament_id}/state/matches` (`Accept: application/json`) → `matches_completed` and `matches_live`.
   - Alternative: `/api/event/{id}/matches` (`payload.completed`).
   - Match fields include `mi` (match ID), round (`r` / `ro`), player names (`hc` / `ac`), player IDs (`hmi` / `ami`, `hci` / `aci`), and scores (`hs` / `as` / `ms`).

### Match Recap Endpoint (`recap.dartconnect.com`)
- **URL:** `https://recap.dartconnect.com/games/{mi}`
- **Extraction Method:** Plain `GET` request; parse `<script data-page="app" type="application/json">...</script>` from HTML (avoids `409` errors caused by `X-Inertia-Version` hash changes).
- **JSON Structure (`component: "Games/Show"`):**
  - `props.matchInfo`: `competition_title`, `event_title`, `tournament_id`, `match_start_date`, `match_end_date`, `ppr_01`, `total_01_darts_thrown`, `match_winner`, `tournament_match` (round, `match_score`, `competitor_home_id`, `competitor_away_id`), `opponents` (`name`, `ppr`, `darts_thrown_ppr`, `leg_wins`, `set_wins`, `score`).
  - `props.segments[""]`: list of sets → legs:
    - Leg fields: `set_index`, `set_game_number`, `winner_index`, `starting_opponent_index`, `cork_winner`, `duration`, `out_format`, `is_nine_darter`, `home`/`away` summaries (`ppr`, `darts_thrown`, `ending_points`), `turns`.
    - Turn fields (`turns[i].home` / `turns[i].away`): `opponent_index`, `is_starting_opponent`, `won_cork`, `turn_score` (3-dart visit score or `null` if opponent already checked out), `current_score` (`0` on checkout), `notable` (`"100"`, `"120"`, `"180"`, or winning checkout dart `"DO (1)"`, `"DO (2)"`, `"DO (3)"`), `color` (`"TON"`, `"TON 20"`, `"BUST"`, etc.).
- **Known Data Limitation:** Missed doubles inside non-winning visits are **not** explicitly recorded in `turns`—only the 3-dart visit total, winning checkout dart index (`DO (1|2|3)`), and exact leg `darts_thrown` are available.

### Volume (`pdc` archive)
- **PDC total events:** 2024: `290`, 2025: `471`, 2026: `565`.
  - **Players Championship (floor):** `30` (2024) / `34` (2025) events, `127` matches/event.
  - **Challenge Tour:** `24` (2024) / `33` (2025) events, `~153` matches/event.
  - **UK Open:** `1` event/year, `159` matches (`pdcuko24`, `pdcuko25`).
- **WDF:** 2024: `74`, 2025: `81`, 2026: `79` events (e.g. `wdflakeside26`: `82` matches).
- **WSDT (Senior):** 2024: `25`, 2025: `2` events.

---

## 2. OddsPortal (`oddsportal.com/darts/...`)

- **Transport:** Client-side rendered (requires browser automation: Selenium via `E:\Data\TSDP\modules\oddsportal.py` or Playwright/XHR).
- **Coverage (historical closing odds):**
  - **8 PDC TV Majors (16–17 seasons, 2009–2025):** `PDC World Championship`, `Premier League`, `World Matchplay`, `World Grand Prix`, `Grand Slam of Darts`, `UK Open`, `European Championship` (17 seasons), `Players Championship Finals` (16 seasons).
  - **WDF World Championship:** `4` seasons (2022–2025).
  - **Modus Super Series:** `3` seasons (2023–2025).
- **Missing on OddsPortal:** Floor `Players Championship` (`PC 1..34`) and `European Tour` (`0` seasons).

### Cross-Source Overlap Strategy
- **Direct 1-to-1 overlap:** `UK Open` and `WDF World Championship` exist in both DartConnect and OddsPortal.
- **Bridge for PDC TV Majors:** Most PDC TV stars regularly play `Players Championship` (`~3,800–4,300` matches/year) and `UK Open` on DartConnect. Player strength and visit distributions learned from DartConnect can therefore be evaluated against OddsPortal closing odds on all PDC TV Majors.
- **Future Live Odds:** Daily opening/closing odds collection for floor events can follow the existing `tippmix_api.py` pattern.

---

## 3. Local Storage & Reports (`data/`, `reports/`)

- `data/raw/dartconnect_test.db` — Mini Pilot SQLite checkpoint DB (`1,416` matches, `14,284` legs, `159,122` turns, `362` odds).
- `data/raw/dartconnect_full.db` — Full historical SQLite DB (`534.53 MB`: `476` tournaments, `12,793` matches, `62,792` legs, `977,382` turns, `2,295` OddsPortal rows across `37` tournaments with `3.07%` mean overround).
- `data/processed/` — Mini Pilot Parquet tables (`matches.parquet`, `legs.parquet`, `turns.parquet`, `odds.parquet`) and JSON summaries (`eda_summary.json`, `backtest_summary.json`, `eda_full_summary.json`, `backtest_full_summary.json`, `phase_analysis_summary.json`, `phase_boundary_analysis.json`, `phase_models_summary.json`, `inplay_tracking_summary.json`, `player_phase_clusters.parquet`).
- `data/processed/full/` — Full-dataset normalized Parquet tables (`matches.parquet`, `legs.parquet`, `turns.parquet`, `odds.parquet`).
- `reports/` — Quarto `.qmd` sources and self-contained HTML reports (`darts_pilot_thesis.html`, `darts_full_thesis.html`, `darts_phase_clustering.html`, `darts_inplay_tracking.html`) + `reports/figures/*.png` (180-dpi charts).
