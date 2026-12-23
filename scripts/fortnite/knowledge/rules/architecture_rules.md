# Architectural Rules & Module Boundaries

## 1. Directory & Responsibility Boundaries
- `src/dotnet/` — Low-level Unreal Engine `.replay` binary decompression and single-file JSON extraction ONLY. No analytical aggregations, no Parquet/DB writes, no multi-file batch orchestration inside C#.
- `src/python/` — Batch orchestration, timeout/error isolation, schema enforcement (`pyarrow`), Parquet generation, DuckDB materialization, and future ML/analytics pipelines.
- `data/parquet/` & `data/fortnite.duckdb` — Derived analytical artifacts generated strictly by `src/python/batch_export.py`. Never hand-edit `.parquet` or `.duckdb` files.
- `scripts/` — Standalone report/visualizer generators and operational utilities consuming derived data (never duplicating parsing logic).
- `reports/` — Generated HTML/visual outputs.
- `knowledge/` & `context/` — Persistent architectural, schema, decision, and operational documentation.

## 2. Fault-Tolerance & Ingestion Rules
1. **Per-File Subprocess Isolation:** Every `.replay` file MUST be parsed in an isolated subprocess with an explicit timeout (default `60s`) because `MoreFortniteReplayDecompression` can hang or throw on specific corrupted/unsupported replay chunks (observed during `ReadMetadata` scan).
2. **Auditability (`ingest_manifest`):** Every discovered `.replay` file MUST have a row in `ingest_manifest.parquet` recording `status` (`ok`, `timeout`, `error`), `parse_time_ms`, and `error_message`. Silent skips are forbidden.
3. **Read-Only Source Guarantee:** Never write to, move, or delete files in `C:\Users\Adam\AppData\Local\FortniteGame\Saved\Demos`.
4. **Zero-Silently-Dropped-Build-Data:** Even if initial test matches are Zero Build, `builds` and `edits` tables MUST always be emitted (with 0 rows when empty) using a fixed `pyarrow` schema so downstream SQL/Parquet consumers never break on schema drift.

## 3. Data Integrity & Analytics Rules
1. **Coordinate & Distance Accuracy:** `Positions` and `DeathLocation` are in Unreal centimeters (`cm`) unless explicitly suffixed `_m`. Because `PlayerStats.DistanceTraveled` can report `0.0` when `MatchStartTime` is `null`, always compute `distance_traveled_2d_m` directly from `Positions` (`hypot(dx, dy) / 100.0`) as the canonical movement distance metric (filtering unrealistic teleport spikes / bus jumps if needed in downstream feature engineering, while keeping raw `2d` distance clear).
2. **Network Relevancy Awareness:** Client-side `.replay` files only replicate continuous actor positions, shots, and damage within the replay owner's network relevancy bubble (~300–500 m). Absence of `positions` or `shots_fired` for a distant human/bot means *not observed in relevancy*, not necessarily 0 activity.

## 4. Quality Gates
- Schema consistency must be verified after every batch export (`qa-validator`): row counts, primary/foreign key uniqueness, Parquet <-> DuckDB row count parity, and zero non-finite (`NaN`/`Infinity`) coordinates.
