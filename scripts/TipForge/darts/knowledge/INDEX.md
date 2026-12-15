# 🗺️ Project Knowledge Index: Darts

This document is the root navigational index of persistent project truth.
Agents must consult this map before making architectural assumptions.

---

## 📚 Structure Overview

### 1. Facts (`knowledge/facts/`)
Canonical truth, runtime configuration, data sources, endpoints, ports, schemas.
- `canonical_sources.md` — Primary data stores, DartConnect & OddsPortal endpoints/schemas, and overlap boundaries.

### 2. Architectural Decisions (`knowledge/decisions/`)
Numbered Architectural Decision Records (ADRs).
- `001_data_and_modeling_architecture.md` — Visit-by-visit data bridging & 3-level probabilistic modeling pipeline.
- `002_analysis_and_modeling_blueprint.md` — 5-phase EDA, pre-match feature engineering, simulation & walk-forward evaluation blueprint (with Mermaid diagrams).
- `003_phase_indices_and_inplay_modeling.md` — 4-phase indices (`Széles kiszálló`), tier-separated EMA priors, PCA & within-match Bayesian tracking.

### 3. Inviolable Rules (`knowledge/rules/`)
Non-negotiable engineering principles, safety constraints, and QA quality gates.
- `architecture_rules.md` — Module boundaries, rate limits, checkpointing, and leakage-free validation rules.

### 4. Operational Learnings (`knowledge/learnings/`)
Reusable operational insights, debugging solutions, and edge-case recoveries.
- `001_scraper_dom_and_endpoint_findings.md` — OddsPortal Next.js DOM, DartConnect endpoints & name matching.
- `002_full_dataset_and_modeling_findings.md` — Playwright/asyncio separation, 10+ match cold-start effect, WDF vs PDC prior split, phase stability & in-play comeback lift.
- `003_live_pipeline_defects_and_snapshots.md` — Verified live-pipeline backlog (model-cache key, surname priors, per-set leg counts, Tippmix card parsing) + saved Cullen–Morris snapshot fixtures under `data/live/snapshots/`.
- `004_live_scraping_and_paper_settlement.md` — TippmixPro `.EventItem` & Windows subprocess Playwright isolation, SofaScore `www.sofascore.com` + `events/last/0` settlement, `"Kist C."` name matching, and paper-betting cold-start observations.

### 5. Context Layer (`context/`)
High-level overview and terminology.
- `overview.md` — Project mission and North Star.
- `architecture.md` — High-level block diagram.
- `domain.md` — Core entities and terminology.
