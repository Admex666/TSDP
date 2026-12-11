# Learning 003: Live Pipeline Defects & Live Match Snapshots

- **Date:** 2026-12-11
- **Context:** Live verification run of `live/sofascore_live.py` + `live/tippmix_live.py` + `live/evaluator.py` against the then-running PDC World Championship 26/27 match **Joe Cullen vs Tommy Morris** (`event_id=17642407`).
- **Snapshot folder:** `data/live/snapshots/2026-12-11_cullen-morris/`

This node is the actionable backlog for the live betting pipeline. The defects below were **observed in a real run**, not inferred; each includes the evidence file and the intended fix direction. The pre-match/full-dataset pipeline is not affected by items 1–5.

---

## 1. Snapshot inventory

Captured at **2026-12-11 19:44 UTC** (match state: 2–0 sets Cullen, 3rd set 2nd leg in progress, live PPR 92.8 / 89.6).

| File | Content |
| :--- | :--- |
| `meta.json` | Capture timestamp, event id, set/leg state, file list |
| `sofascore_live_events.json` | Raw `sport/darts/events/live` response (1 event) |
| `sofascore_event_17642407.json` | Raw event object |
| `sofascore_point_by_point_17642407.json` | Raw point-by-point JSON (all sets/legs/points) |
| `parsed_turns.csv` | `ParsedTurn` rows (phase + phase score per visit) |
| `parsed_legs.csv` | Per-leg winner + last turn (shows the per-set bug) |
| `tippmix_page_text.txt` | Full `sports2` iframe `innerText` — contains live odds, upcoming odds, set/leg status |
| `tippmix_scraper_cards.json` | Output of `fetch_tippmix_matches()` — demonstrates the market-row bug |
| `evaluator_snapshot.json` | `EvaluatedMatch` produced from the same state + 1.20/4.30 odds |

Reference observations from the snapshot:
- SofaScore legs: set 1 = 3–2 Cullen, set 2 = 3–0 Cullen, set 3 = 0–1 Morris at capture; 9 legs completed.
- Parser reported `home_legs=3, away_legs=2` (set 1 only) while `total_legs_completed=9`.
- Tippmix live: `2. játszma`-type status, **1.21 / 4.20**, O/U 4.5 legs **1.87 / 1.83**.
- Tippmix upcoming on the same page: Hopp–Ritchie 1.57/2.47, Littler–Kist 1.03/14.50, De Graaf–Fidler 1.14/6.00, Williams–De Zwaan 1.46/2.80.

---

## 2. Verified defects (priority order)

### D1 — Trained in-play models are never loaded (silent fallback) — CRITICAL
- **Where:** `live/evaluator.py:181`; UI counter at `live_app.py:290`.
- **Symptom:** `_predict_probs` reads `inplay_models["match_leg_models"]` or `inplay_models["models"]`, but `live/player_cache.py` writes `{"metadata", "by_leg", "unified"}`. The lookup is always empty, so every live P is produced by the hardcoded fallback logit at the end of `_predict_probs`. The sidebar always shows "In-play modellek: 0".
- **Evidence:** `data/processed/live_inplay_models.json` keys = `metadata, by_leg, unified`; `evaluator_snapshot.json` numbers are fallback-only.
- **Fix:** resolve `by_leg[str(max(1,min(8,total_legs)))]`, fall back to `unified`, then to the hardcoded logit. Fix the sidebar counter the same way. Add a unit test that builds a model cache with `by_leg`/`unified` and asserts the cached coefficients are actually scored (e.g. compare against a known sigmoid value).

### D2 — Player priors are keyed by surname; live lookup never matches them — CRITICAL
- **Where:** `live/player_cache.py` (writes `canonical_player_key` → surname keys such as `cullen`, `morris`); `live/evaluator.py:58` `_names_match`, used by `get_player_prior`.
- **Symptom:** `_names_match("joe cullen", "cullen")` is `False` (token sets differ; the initial rule compares first tokens). Both players fall back to `DEFAULT_PRIOR_PPR=82.0` and neutral phases, even though real priors exist: `cullen` = 88.43 PPR / 43 matches / PDC, `morris` = 73.34 PPR / 15 matches / PDC.
- **Impact:** the Bayesian live blending is effectively prior-blind; every player starts from a neutral 82 PPR and 50 phase index.
- **Fix:** match on the last token (surname) with a tier/alias guard, or export priors keyed by the full normalized name plus a surname→player alias map. Add tests for `Joe Cullen`→`cullen`, `Luke Littler`→`littler`, `Littler, Luke`, and a genuine surname collision (e.g. two players named Smith) that must not silently merge.

### D3 — Leg counts are per-set, not cumulative — CRITICAL
- **Where:** `live/sofascore_live.py` `parse_point_by_point` (`curr_home_legs = max(..., leg_score.homeScore)`) and `parse_event_state`.
- **Symptom:** SofaScore `leg.score` is the score **inside the current set**, so `home_legs`/`away_legs` reflect one set (3–2) while `total_legs_completed` counts all legs (9). `leg_diff` passed to the model is therefore wrong; in the snapshot the real match leg lead was 6–3 but the model saw 3–2.
- **Fix:** accumulate leg winners across sets (one winner per finished leg) and expose separate `current_set_legs` if needed. Add a regression test using the saved `sofascore_point_by_point_17642407.json` asserting cumulative legs 6–3 at capture.

### D4 — Tippmix scraper returns market rows, not match cards — CRITICAL
- **Where:** `live/tippmix_live.py` `_extract_cards_from_frame`.
- **Symptom:** `fetch_tippmix_matches()` returned 10 rows for the PDC VB page: `Hazai vs Vendég 1.43/2.70`, `Több, mint 6,5 vs Kevesebb, mint 6,5 1.79/1.91`, etc. Player names live in the event **header outside the card**, so the scraper grabs market labels as competitors, `is_live` is always `False`, and odds cannot be attributed to a match.
- **Impact:** in `live_app.py` the odds column is effectively useless for the live match; `_build_unmatched_tippmix_events` creates phantom events named "Hazai vs Vendég".
- **Evidence:** compare `tippmix_scraper_cards.json` with `tippmix_page_text.txt` lines ~118–130.
- **Fix:** parse per-event containers in the `sports2` iframe: header (competitor names + set/leg status + timestamp) followed by market rows; classify markets (1X2, O/U legs, O/U 180s) instead of keeping raw pairs. Add a fixture-based parser test using the saved page text (no browser needed).

### D5 — Fallback logit is overconfident, especially on `set_diff` — HIGH (consequence of D1+D3)
- **Where:** `live/evaluator.py` `_predict_probs`.
- **Symptom:** with 2 sets up and the wrong leg diff, the snapshot produced **P(H)=95.6%** vs a fair market ~82.6% from 1.21 (edge +12.3%), and earlier 86.7% at 1.42. The coefficients (`0.55*leg_diff + 1.15*set_diff`) are hand-set, not calibrated, and grow unbounded in longer formats.
- **Fix:** after D1/D3, verify calibration on saved snapshots; if the fallback must remain, clamp the logit and calibrate the set weight per format (best-of-3/5/7). Do not report edges while the fallback is active.

### D6 — Environment / dependency gaps — HIGH
- The test suite cannot run on a clean machine: `pytest` and `pytest-asyncio` are not declared anywhere (this session installed them manually; 50 tests then pass). Add a dev requirements file (or `pyproject.toml` extras) with `pytest`, `pytest-asyncio`.
- The batch pipeline also imports `scikit-learn`, `pyarrow`, `matplotlib`, `seaborn`, `tqdm`, `duckdb`, none of which are in `requirements_live.txt`. Add a root `requirements.txt` (or requirements-batch.txt) covering the full pipeline; keep `requirements_live.txt` for the dashboard.

### D7 — Full dataset artifacts are missing locally — HIGH (operational)
- `data/raw/dartconnect_full.db` and `data/processed/full/` do not exist in this checkout, yet `knowledge/facts/canonical_sources.md` says the DB is 534.53 MB with 12,793 matches, and `live/player_cache.py`, `features/eda_full.py`, `models/full_backtest.py`, `models/inplay_tracking.py`, `models/phase_feature_models.py` all default to `config.FULL_DB_PATH`.
- Consequence: `live_player_priors.json` and `live_inplay_models.json` cannot be regenerated here; only re-collection (`scripts/collect_full_dataset.py`, ~35–60 min) or copying the DB restores reproducibility.
- Action: decide and document whether the full DB is an external artifact (download/restore instructions) or must be rebuilt; add a preflight check (`config.ensure_full_artifacts()` or a clear error message) to the scripts that need it.

### D8 — Repository hygiene — MEDIUM
- `.gitignore` ignores `data/raw/*.db` and `*.parquet`, but already-tracked files remain: `data/raw/dartconnect_test.db` (~69 MB), all `data/processed/*.parquet` (~3 MB), and `reports/*.html` (~42 MB across 4 self-contained reports).
- Action: decide to untrack the binary DB/parquet/report HTML (`git rm --cached`, keep local) and ship reports via a lighter artifact or regenerate-on-demand. Do not do this without an explicit decision, since it changes history/CI expectations.

### D9 — Knowledge/doc drift — MEDIUM
- `context/overview.md` is a stub; `context/architecture.md` references `app.py` (actual entrypoint is `live_app.py`).
- `knowledge/INDEX.md` did not cover the live pipeline (fixed by adding this node).
- `knowledge/facts/canonical_sources.md` claims `data/processed/full/` exists (see D7).
- `AGENTS.md` mandates `invoke_subagent` and a control plane at `E:\Data\AI_ops`; the 6 agent definitions exist in `.agents/agents/`, but no such tool/control plane is available in this environment. Either document the actual invocation path or mark the protocol as "when the orchestrator runtime is present".

### D10 — pandas chained assignment — LOW (pandas 3.0 blocker)
- `features/phase_feature_models.py:432` and `:482`: `df["col"][row_indexer] = value` raises a `FutureWarning` now and will not update the frame under Copy-on-Write in pandas 3.0.
- Fix: `df.loc[row_indexer, "col"] = value`.

### D11 — Streamlit deprecations — LOW
- `live_app.py` uses `use_container_width` (deprecated in Streamlit ≥1.49) for buttons/dataframes/charts; migrate to `width="stretch"`.
- Auto-refresh uses `time.sleep(25)` + `st.rerun()`, which blocks the script for 25 s; consider `st.fragment(run_every=...)` if the Streamlit version supports it.

---

## 3. Definition of done for the live fixes

1. D1–D4 fixed with regression tests that consume the saved snapshot files (no live network in CI).
2. `live_app.py` shows non-zero model count, real match names from Tippmix, and odds attached to the correct match.
3. A re-run of the same snapshot pipeline reproduces: cumulative legs (6–3), priors actually used (Cullen 88.4, Morris 73.3), and model probabilities produced by the cached `by_leg` coefficients.
4. `pytest` passes from a clean environment using declared dependencies.
5. Snapshot folder retained as fixture; do not delete it when regenerating live artifacts.

---

## 4. Reproduce the snapshot

```python
from live.sofascore_live import SofaScoreLiveClient, parse_event_state
from live.tippmix_live import fetch_tippmix_matches
from live.evaluator import LiveEvaluator

client = SofaScoreLiveClient()
event = client.fetch_live_events()[0]
state = parse_event_state(event, client.fetch_point_by_point(event["id"]))
print(state.home_player, state.home_sets, state.away_sets, state.home_legs, state.away_legs)

print(fetch_tippmix_matches().matches)          # currently returns market rows (D4)
print(LiveEvaluator().evaluate_event(state).p_phase_home)
```

For offline work use `data/live/snapshots/2026-12-11_cullen-morris/sofascore_point_by_point_17642407.json` with `parse_point_by_point(...)`; no browser or network required.
