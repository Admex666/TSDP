# Architecture Overview: Fortnite Analytics

## System Pipeline
1. **Raw Source (`Saved\Demos\*.replay`):** Client-side Fortnite UE5 replay recordings.
2. **Binary Decompression (`src/dotnet/FortniteReplayExporter`):** `.NET 10` CLI wrapping `MoreFortniteReplayDecompression` (`3.6.0`) and pure-C# `OozSharp` to decode encrypted/compressed network chunks for one replay at a time.
3. **Fault-Tolerant Batch ETL (`src/python/batch_export.py`):** Runs `FortniteReplayExporter` in parallel isolated subprocesses with a per-file timeout, tracks every file in `ingest_manifest`, transforms records into 13 normalized `pyarrow` tables (`data/parquet/*.parquet`), and materializes them in `data/fortnite.duckdb`.
4. **Visualization & Modeling (`scripts/`, `reports/`):** Interactive HTML match explorer (`reports/match_visualizer.html`) and downstream ML/statistical models (Expected Placement, Survival, Fight Selection, Rotations).

## Related Knowledge
- [[canonical_sources]]
- [[data_schema]]
- [[ADR-001-replay-parser-stack]]
- [[ADR-002-analytical-storage-schema]]
- [[architecture_rules]]
