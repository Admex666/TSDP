# Canonical Sources & Data Lineage

## 1. Raw Source Data
- **Replay Directory (Authoritative Raw Input):** `C:\Users\Adam\AppData\Local\FortniteGame\Saved\Demos\*.replay`
  - Client-recorded Unreal Engine 5 `.replay` binaries (observed versions: `++Fortnite+Release-40.10`, `40.40`, `41.00`; 100 files at project initialization).
  - Read-only source: the pipeline MUST NEVER modify, rename, or delete raw `.replay` files.

## 2. Extraction & Transformation Layer
- **.NET 10 Single-Replay Exporter:** `src/dotnet/FortniteReplayExporter/FortniteReplayExporter.csproj`
  - Uses `MoreFortniteReplayDecompression` (`3.6.0`) + `MoreFortniteReplayDecompression.OozSharp` (`3.6.0`) on `.NET 10.0`.
  - Reads a single `.replay` file with `ExportSettings.Full` (`TrackMovementDetails = true`, `PositionInterval = 1.0f`) and emits a normalized JSON payload for Python ingestion.
- **Python Batch Orchestrator & ETL:** `src/python/batch_export.py`
  - Discovers `.replay` files, checks incremental state (`ingest_manifest.parquet`), invokes the compiled `FortniteReplayExporter` in isolated per-file subprocesses with timeout protection, normalizes types with `pyarrow`, writes Parquet tables, and refreshes `data/fortnite.duckdb`.

## 3. Analytical Data Stores (Canonical Derived Truth)
- **Parquet Lakehouse Directory:** `data/parquet/`
  - 13 typed, ZSTD-compressed `.parquet` files (`matches.parquet`, `players.parquet`, `positions.parquet`, `storm_phases.parquet`, `fights.parquet`, `damage_events.parquet`, `weapon_stats.parquet`, `killfeed.parquet`, `health_timeline.parquet`, `builds.parquet`, `edits.parquet`, `map_objects.parquet`, `ingest_manifest.parquet`).
- **DuckDB Analytical Database:** `data/fortnite.duckdb`
  - Materialized SQL tables loaded directly from `data/parquet/*.parquet` for fast ad-hoc SQL queries, BI inspection, and cross-table joins.

## 4. Modeling, Visualization & Reporting Layer
- **Econometric & ML Modeling Pipeline:** `src/python/placement_win_modeling.py` → `data/models/` (`panel_checkpoints.parquet`, `match_features.parquet`, `checkpoint_predictions.parquet`, `modeling_summary.json`)
- **Match Visualizer Generator:** `scripts/build_match_visualizer.py` → `reports/match_visualizer.html` + `reports/match_data/*.js` (`96` lazy-loaded Zero Build BR match chunks, `file:///` compatible)
- **Quarto Reports:** `reports/data_audit_report.qmd` → `reports/data_audit_report.html`, `reports/placement_win_models.qmd` → `reports/placement_win_models.html`

## 5. Data Lineage
```text
Saved\Demos\*.replay (read-only)
        │  [.NET 10 FortniteReplayExporter, per-file subprocess + timeout]
        ▼
  Normalized JSON (ephemeral / optional cache)
        │  [Python pyarrow ETL]
        ▼
data/parquet/*.parquet (canonical analytical tables)
        │  [DuckDB materialization]
        ▼
data/fortnite.duckdb (SQL query layer)
        │
        ▼
ML models / tactical analytics / HTML reports (reports/)
```
