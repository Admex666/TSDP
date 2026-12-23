# ADR-002: Analytical Storage Schema (Parquet + DuckDB)

- **Status:** Accepted
- **Date:** 2026-12-23
- **Context:** Parsed Fortnite replay exports are deeply nested JSON documents (`2–15 MB` per match) containing match metadata, ~120 players/bots, thousands of 1-second position samples, storm phases, fights, hit-level damage events, weapon breakdowns, killfeed events, health timelines, builds/edits, and map objects. Storing raw JSON per match is unsuitable for cross-match SQL analytics, survival modeling, and ML feature engineering.

## Options Considered
1. **SQLite only (`.db`):** Simple single file, but row-oriented, slower for analytical scans over hundreds of thousands of `positions` rows, and lacks native Parquet ecosystem interoperability.
2. **Parquet only (`data/parquet/*.parquet`):** Columnar, ZSTD-compressed, strongly typed via `pyarrow`, ideal for Pandas/Polars/ML pipelines, but requires opening files via code for ad-hoc SQL.
3. **Parquet + DuckDB (`data/parquet/*.parquet` + `data/fortnite.duckdb`):** Columnar Parquet as the canonical portable analytical format, paired with a materialized `fortnite.duckdb` file for zero-setup SQL analytics and BI inspection.

## Decision
Select **Option 3**: Generate **13 normalized Parquet tables** under `data/parquet/` with explicit `pyarrow` schemas, and materialize them as tables in `data/fortnite.duckdb`.

## Consequences
- **Positive:** Best of both worlds — fast columnar scans for Python ML (`pyarrow`/`pandas`/`duckdb`) and instant SQL joins across all 100 matches in `data/fortnite.duckdb`.
- **Positive:** Explicit `pyarrow` schemas ensure empty tables (e.g., `builds`/`edits` in Zero Build matches) still have valid column types.
- **Constraint:** `batch_export.py` rebuilds the Parquet tables and `fortnite.duckdb` deterministically from parsed outputs so both stores always remain 100% synchronized.
