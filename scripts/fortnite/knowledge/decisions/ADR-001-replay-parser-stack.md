# ADR-001: Replay Parser Stack & Isolated Batch Execution

- **Status:** Accepted
- **Date:** 2026-12-23
- **Context:** We need to extract rich match, player, trajectory (~1s), storm phase, combat/hit, weapon, fight/TTK, health, build/edit, and map object telemetry from ~100 Fortnite 2026 UE5 `.replay` files (`Release-40.10` to `41.00+`).

## Options Considered
1. **Node.js `fortnite-replay-analysis@2.0.0`:**
   - Pros: Fast (`~1.7 s`), zero SDK install.
   - Cons: Missing `Positions` trajectories (`[]`), `SafeZones` (`[]`), per-weapon shots/hits, per-hit damage events, fights/TTK, and non-owner combat telemetry.
2. **.NET 10 `MoreFortniteReplayDecompression` (`3.6.0`) + `OozSharp` (`ReplayExporter.ReadMany` in-process):**
   - Pros: Complete UE5 `FullExport` telemetry (`Positions`, `StormPhases`, `WeaponShots`, `DamageDealtEvents`, `Fights`, `HealthTimeline`, `Builds`, `Edits`, `ChannelsOpened`). Pure C# `OozSharp` requires no external Oodle DLL.
   - Cons: Observed CPU hang (`548s+`) when scanning all ~100 files in a single .NET process (`ReplayExporter.ReadMetadata`). An unhandled exception or infinite loop in one corrupt replay freezes an in-process `ReadMany` batch.
3. **Compiled .NET 10 Single-File CLI (`FortniteReplayExporter`) + Python `pyarrow`/`duckdb` Parallel Orchestrator:**
   - Combines `MoreFortniteReplayDecompression` `3.6.0` (`ExportSettings.Full`) with a Python `ThreadPoolExecutor` / subprocess runner that enforces a hard per-file timeout (`60s`) and writes an `ingest_manifest`.

## Decision
Select **Option 3**: A thin, compiled `.NET 10` CLI (`src/dotnet/FortniteReplayExporter`) that exports one `.replay` file per invocation to JSON, orchestrated in parallel by Python (`src/python/batch_export.py`) with per-file timeout isolation, incremental skip/resume support, `pyarrow` Parquet serialization, and `duckdb` database materialization.

## Consequences
- **Positive:** One bad or hung `.replay` file cannot block the other 99 files; incremental runs only process new/changed `.replay` files; Python handles all tabular normalization, schema enforcement, Parquet compression, and DuckDB loading cleanly.
- **Negative:** Slight process-spawn overhead (~50–100 ms per file on compiled binary), negligible compared to ~1–4 s parse time per replay.
