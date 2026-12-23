# 🗺️ Project Knowledge Index: Fortnite

This document is the root navigational index of persistent project truth.
Agents must consult this map before making architectural assumptions.

---

## 📚 Structure Overview

### 1. Facts (`knowledge/facts/`)
Canonical truth, runtime configuration, data sources, endpoints, ports, schemas.
- `canonical_sources.md` — Primary data stores, runtime tools, and data lineage.
- `data_schema.md` — Complete column-level relational & Parquet/DuckDB schema specification (13 tables).

### 2. Architectural Decisions (`knowledge/decisions/`)
Numbered Architectural Decision Records (ADRs).
- `ADR-001-replay-parser-stack.md` — Selection of `.NET 10` `MoreFortniteReplayDecompression` + `OozSharp` + Python isolated-subprocess batch orchestrator.
- `ADR-002-analytical-storage-schema.md` — Selection of normalized Parquet star/event tables + DuckDB analytical database.

### 3. Inviolable Rules (`knowledge/rules/`)
Non-negotiable engineering principles, safety constraints, and QA quality gates.
- `architecture_rules.md` — Module boundaries, fault-tolerance rules, and QA requirements.

### 4. Operational Learnings (`knowledge/learnings/`)
Reusable operational insights, debugging solutions, and edge-case recoveries.
- `replay_parser_evaluation.md` — Benchmark & field comparison between `fortnite-replay-analysis@2.0.0` and `MoreFortniteReplayDecompression@3.6.0` on 2026 UE5 replays.
- `batch_ingestion_and_relevancy.md` — Empirical findings from the 100-replay batch export (`98 ok`, `1 timeout`, `1 error`), unit conversions (`KillFeed.Distance` cm→m), and dataset mix.
- `placement_win_modeling_findings.md` — Econometric & ML findings (`Design A` panel & `Design B` rate models), schema discoveries (`team_size`, `amount_without_overkill`), and optimal Zero Build strategy levers.

### 5. Context Layer (`context/`)
High-level overview and terminology.
- `overview.md` — Project mission and North Star.
- `architecture.md` — High-level pipeline architecture and data flow.
- `domain.md` — Core Fortnite sports-analytics entities and coordinate/relevancy semantics.
