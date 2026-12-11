"""Export lightweight cloud-ready player priors and in-play model weights.

Generates two compact JSON artifacts from ``data/processed/full/*.parquet`` so
live apps and workers can run without the 535 MB SQLite database:

1. ``data/processed/live_player_priors.json`` — latest shrunk EMA phase & PPR
   profiles per player, with tier (``pdc`` vs ``wdf``) and alias lookup.
2. ``data/processed/live_inplay_models.json`` — plain-JSON ``LogisticRegression``
   + ``StandardScaler`` weights for ``state_only``, ``state_ppr``,
   ``state_phase``, and ``state_phase_ppr`` at legs ``k = 1..8`` plus a unified
   pooled leg-state model.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from features.eda_full import classify_tournament_stage
from features.phase_boundary_analysis import PDC_STAGES
from features.phase_clustering import FULL_PROCESSED_DIR
from features.player_profiles import canonical_player_key
from models.inplay_tracking import (
    MATCH_LEGS,
    MATCH_MODEL_SPECS,
    PHASE_PRIOR_WEIGHTS,
    PPR_PRIOR_VISITS,
    build_match_leg_snapshots,
    extract_prematch_priors,
    score_turns_szeles,
)
from models.phase_feature_models import (
    NEUTRAL_PHASE_INDEX,
    PRIOR_WEIGHT,
    PhaseTimeline,
    build_prematch_phase_timeline,
)
from scrapers.oddsportal_darts import normalize_dartconnect_name, normalize_oddsportal_name

LIVE_PLAYER_PRIORS_PATH: Path = config.PROCESSED_DATA_DIR / "live_player_priors.json"
LIVE_INPLAY_MODELS_PATH: Path = config.PROCESSED_DATA_DIR / "live_inplay_models.json"


def _determine_player_tiers(matches_df: pd.DataFrame) -> dict[str, str]:
    """Assign each canonical player key to 'pdc' (preferred if seen) or 'wdf'."""
    player_tiers: dict[str, str] = {}
    for row in matches_df[["tournament_id", "home_name", "away_name"]].itertuples(index=False):
        stage = classify_tournament_stage(row.tournament_id)
        tier = "pdc" if stage in PDC_STAGES else "wdf"
        for raw_name in (row.home_name, row.away_name):
            if not raw_name:
                continue
            key = canonical_player_key(str(raw_name))
            if not key:
                continue
            if tier == "pdc" or key not in player_tiers:
                player_tiers[key] = tier
    return player_tiers


def export_player_priors(
    timeline: PhaseTimeline,
    matches_df: pd.DataFrame,
    out_path: Path = LIVE_PLAYER_PRIORS_PATH,
) -> dict[str, Any]:
    """Extract each player's latest shrunk EMA profile and save compact JSON."""
    player_tiers = _determine_player_tiers(matches_df)
    pdc_prior = timeline.get_tier_prior_before("pdc", "9999-12-31")
    wdf_prior = timeline.get_tier_prior_before("wdf", "9999-12-31")

    players: dict[str, dict[str, Any]] = {}
    pdc_count = 0
    wdf_count = 0

    for player_key in sorted(timeline._latest.keys()):
        if not player_key:
            continue
        tier = player_tiers.get(player_key, "wdf")
        feat = timeline.get_features_before(player_key, "9999-12-31", tier=tier)
        if tier == "pdc":
            pdc_count += 1
        else:
            wdf_count += 1

        players[player_key] = {
            "ema_ppr": round(float(feat["ema_ppr"]), 4),
            "ema_tomegeles": round(float(feat["ema_tomegeles"]), 4),
            "ema_setup": round(float(feat["ema_setup"]), 4),
            "ema_kiszallo": round(float(feat["ema_kiszallo"]), 4),
            "ema_befejezes": round(float(feat["ema_befejezes"]), 4),
            "ema_osszesitett": round(float(feat["ema_osszesitett"]), 4),
            "matches_played": int(round(float(feat["matches_played"]))),
            "tier": tier,
        }

    payload: dict[str, Any] = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "n_players": len(players),
            "n_pdc": pdc_count,
            "n_wdf": wdf_count,
            "tier_ppr_priors": {
                "pdc": round(float(pdc_prior), 4),
                "wdf": round(float(wdf_prior), 4),
            },
            "neutral_phase_index": NEUTRAL_PHASE_INDEX,
            "prior_weight": PRIOR_WEIGHT,
        },
        "players": players,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return payload


def _pick_best_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Select best player record preferring PDC tier, then higher matches_played."""
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda rec: (1 if rec.get("tier") == "pdc" else 0, int(rec.get("matches_played", 0))),
    )


def lookup_player_prior(name: str, priors: dict[str, Any]) -> dict[str, Any] | None:
    """Look up a player's prior profile by full name, OddsPortal name, or surname.

    Handles ``"Luke Littler"``, ``"Littler L."``, ``"Littler"``,
    ``"van Veen G."``, ``"Gian van Veen"`` cleanly, preferring PDC tier if
    multiple candidates match.
    """
    if not name or not priors:
        return None

    players: dict[str, dict[str, Any]] = priors.get("players", priors)
    dc_norm = normalize_dartconnect_name(name)
    op_surname, op_initial = normalize_oddsportal_name(name)

    # 1. Direct normalized key match ("littler", "van veen", or full name if stored)
    if dc_norm and dc_norm in players:
        return players[dc_norm]

    # 2. OddsPortal format ("Littler L." -> "littler", "van Veen G." -> "van veen")
    if op_surname and op_surname in players:
        return players[op_surname]

    # 3. Full name -> surname suffix lookup ("Luke Littler" -> "littler", "Gian van Veen" -> "van veen")
    tokens = dc_norm.split()
    for start_idx in range(1, len(tokens)):
        suffix = " ".join(tokens[start_idx:])
        if suffix in players:
            return players[suffix]

    # 4. Fallback: search keys that end with " " + surname (e.g. if cache has full name)
    target_surname = op_surname or (tokens[-1] if tokens else "")
    if target_surname:
        suffix = " " + target_surname
        matches: list[dict[str, Any]] = []
        for key, rec in players.items():
            if key == target_surname or key.endswith(suffix):
                if op_initial is not None and not key.startswith(op_initial):
                    continue
                matches.append(rec)
        best = _pick_best_candidate(matches)
        if best is not None:
            return best

    return None


def _fit_logreg_weights(df: pd.DataFrame, features: list[str]) -> dict[str, Any] | None:
    """Fit StandardScaler + LogisticRegression and return plain JSON weights."""
    valid = df.dropna(subset=["home_win"] + features)
    if len(valid) < 25:
        return None
    y = valid["home_win"].to_numpy(dtype=int)
    if len(np.unique(y)) < 2:
        return None

    X = valid[features].to_numpy(dtype=np.float64)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_scaled, y)

    return {
        "features": list(features),
        "intercept": round(float(clf.intercept_[0]), 6),
        "coef": [round(float(c), 6) for c in clf.coef_[0]],
        "scaler_mean": [round(float(m), 6) for m in scaler.mean_],
        "scaler_scale": [round(float(s) if s > 0 else 1.0, 6) for s in scaler.scale_],
        "n_samples": int(len(valid)),
        "n_matches": int(valid["mi"].nunique()) if "mi" in valid.columns else int(len(valid)),
    }


def export_inplay_models(
    match_snapshots: dict[int, pd.DataFrame],
    out_path: Path = LIVE_INPLAY_MODELS_PATH,
) -> dict[str, Any]:
    """Train and export plain-JSON in-play LogisticRegression weights."""
    by_leg: dict[str, dict[str, Any]] = {}
    for k in MATCH_LEGS:
        df_k = match_snapshots.get(k)
        if df_k is None or df_k.empty:
            continue
        leg_models: dict[str, Any] = {}
        for spec in MATCH_MODEL_SPECS:
            weights = _fit_logreg_weights(df_k, spec["features"])
            if weights is not None:
                leg_models[spec["key"]] = weights
        by_leg[str(k)] = leg_models

    # Unified pooled model across legs k = 1..8 (useful for k > 8 or general fallback)
    non_empty = [df for df in match_snapshots.values() if df is not None and not df.empty]
    unified: dict[str, Any] = {}
    if non_empty:
        pooled_df = pd.concat(non_empty, ignore_index=True)
        for spec in MATCH_MODEL_SPECS:
            weights = _fit_logreg_weights(pooled_df, spec["features"])
            if weights is not None:
                unified[spec["key"]] = weights

    payload: dict[str, Any] = {
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "legs": list(MATCH_LEGS),
            "model_keys": [spec["key"] for spec in MATCH_MODEL_SPECS],
            "phase_prior_weights": PHASE_PRIOR_WEIGHTS,
            "ppr_prior_visits": PPR_PRIOR_VISITS,
        },
        "by_leg": by_leg,
        "unified": unified,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return payload


def load_player_priors(path: Path = LIVE_PLAYER_PRIORS_PATH) -> dict[str, Any]:
    """Load the exported player priors JSON cache."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_inplay_models(path: Path = LIVE_INPLAY_MODELS_PATH) -> dict[str, Any]:
    """Load the exported in-play LogisticRegression weights JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def predict_inplay_win_prob(
    feature_values: dict[str, float],
    model_weights: dict[str, Any],
) -> float:
    """Predict home win probability from plain-JSON LogisticRegression weights."""
    z = float(model_weights["intercept"])
    for feat, coef, mean, scale in zip(
        model_weights["features"],
        model_weights["coef"],
        model_weights["scaler_mean"],
        model_weights["scaler_scale"],
    ):
        x = float(feature_values[feat])
        z += float(coef) * ((x - float(mean)) / float(scale))
    # Numerically stable sigmoid
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def main() -> None:
    """Build and export live player priors and in-play model weights."""
    t0 = time.perf_counter()
    processed_dir = FULL_PROCESSED_DIR
    db_path = config.FULL_DB_PATH

    matches_df = pd.read_parquet(processed_dir / "matches.parquet")
    legs_df = pd.read_parquet(processed_dir / "legs.parquet")
    turns_df = pd.read_parquet(processed_dir / "turns.parquet")

    timeline = build_prematch_phase_timeline(db_path=db_path, processed_dir=processed_dir)
    priors_payload = export_player_priors(timeline, matches_df, out_path=LIVE_PLAYER_PRIORS_PATH)

    prematch_df = extract_prematch_priors(matches_df, timeline, db_path=db_path)
    played_turns, _ = score_turns_szeles(turns_df)
    match_snapshots = build_match_leg_snapshots(played_turns, legs_df, matches_df, prematch_df)
    models_payload = export_inplay_models(match_snapshots, out_path=LIVE_INPLAY_MODELS_PATH)

    priors_size = LIVE_PLAYER_PRIORS_PATH.stat().st_size
    models_size = LIVE_INPLAY_MODELS_PATH.stat().st_size
    elapsed = round(time.perf_counter() - t0, 2)

    print(f"Exported player priors: {LIVE_PLAYER_PRIORS_PATH} ({priors_size:,} bytes)")
    print(
        f"  Players: {priors_payload['metadata']['n_players']} "
        f"(PDC: {priors_payload['metadata']['n_pdc']}, WDF: {priors_payload['metadata']['n_wdf']})"
    )
    print(f"Exported in-play models: {LIVE_INPLAY_MODELS_PATH} ({models_size:,} bytes)")
    print(f"  Legs: {list(models_payload['by_leg'].keys())}, unified: {list(models_payload['unified'].keys())}")
    print(f"Total size: {priors_size + models_size:,} bytes ({(priors_size + models_size) / 1024:.1f} KB) in {elapsed}s")


if __name__ == "__main__":
    main()
