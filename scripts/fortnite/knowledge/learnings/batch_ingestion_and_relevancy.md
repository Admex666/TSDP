# Batch Ingestion & Empirical Data Findings (100 Replays)

**Date:** 2026-12-23
**Batch Run Summary:** `100` discovered `.replay` files (`C:\Users\Adam\AppData\Local\FortniteGame\Saved\Demos`) processed in `88.9 s` (`4` parallel workers, `60 s` per-file subprocess timeout).

## 1. Ingestion Outcome (`ingest_manifest`)
- **`ok`:** `98` matches (`96` Zero Build BR across Duo/Trio/Squad + `2` UEFN/Creative empty ocean sessions with `playlist IS NULL`, `human_count=1`, `bot_count=0`).
- **`timeout`:** `1` file — `UnsavedReplay-2026.02.18-20.47.11.replay` (`15.05 MB`, hit `60s` subprocess timeout; validates ADR-001 isolated subprocess guard).
- **`error`:** `1` file — `UnsavedReplay-2026.03.26-20.52.04.replay` (`3.10 MB`, `InvalidReplayException: Replay is marked encrypted but not yet marked as completed!`).

## 2. Empirical Schema & Unit Discoveries
1. **`KillFeed.Distance` is in Unreal Centimeters (`cm`), NOT Meters:**
   - Cross-checking `KillFeed.Distance` against actual `(x, y)` coordinates of killer & victim confirmed `KillFeed.Distance` is stored in `cm`. `batch_export.py` divides `KillFeed.Distance / 100.0` so `killfeed.distance_m` is strictly in meters.
2. **`match_start_time` Nullability (`14` BR + `2` Creative = `16 / 98` matches):**
   - When `match_start_time` is `NULL`, `MoreFortniteReplayDecompression` leaves `PlayerStats.DistanceTraveled` (`distance_traveled_parser_m`) at `0.0`. Always use `distance_traveled_2d_m` (derived directly from `positions` in `batch_export.py`) for movement analytics.
3. **Dataset Scale (98 `ok` matches):**
   - `players`: `9,168` rows | `positions`: `398,191` rows | `storm_phases`: `540` rows
   - `fights`: `6,602` rows | `damage_events`: `17,389` rows | `weapon_stats`: `4,709` rows
   - `killfeed`: `15,070` rows | `health_timeline`: `5,997` rows | `map_objects`: `6,666` rows
   - `builds` / `edits`: `0` rows (no Build-mode BR matches in this 100-replay corpus).
4. **Playlist & Mode Mix:**
   - `59` Zero Build Duo (`Playlist_NoBuildBR_Duo`: 38, Reload/ForbiddenFruit Duo: 15, Ranked/Habanero Duo: 4, SourSpawn Duo: 2)
   - `30` Zero Build Trio (`Playlist_NoBuildBR_Trio`: 30)
   - `7` Zero Build Squad (ForbiddenFruit Squad: 5, OG/Figment Squad: 2)
   - `2` UEFN/Creative (`playlist IS NULL`)
   - Note for ML modeling: Filter out the `2` Creative/UEFN rows (`playlist IS NOT NULL` or `is_zero_build == True`) before training BR survival / placement models.
5. **Timebase Difference (`killfeed.t` vs `positions.t` / `players.death_time`):**
   - `killfeed.t` (`ReplicatedWorldTimeSecondsDouble`) uses Unreal server world time (with a per-match offset from replay `t=0`), whereas `positions.t`, `damage_events.t`, `fights.start_t`, and `players.death_time` use replay time (`t=0` at recording start).
   - **Rule:** When joining elimination locations to player positions by timestamp, use `players.death_time` (or align `killfeed.t` via `death_time` offset) rather than joining `ABS(positions.t - killfeed.t)` directly.
