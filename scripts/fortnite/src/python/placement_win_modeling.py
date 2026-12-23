#!/usr/bin/env python3
"""Thesis-grade econometric and ML modeling pipeline for Fortnite Zero Build BR
placement and Victory Royale prediction.

Implements two complementary, strictly anti-leakage analytical designs:
  - Design A: Dynamic In-Match State Panel (match_id, t_ckpt) sampled every 30s
    post-landing up to (owner_last_pos_t - 10s), using strictly causal data <= t.
  - Design B: Match-Level Duration-Free Rate & Early-Game Model (N=94 full cohort
    and N=74 Non-Reload robustness subset).

Outputs saved to data/models/:
  - panel_checkpoints.parquet
  - match_features.parquet
  - modeling_summary.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any
import warnings

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import shap
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor
import xgboost as xgb

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = REPO_ROOT / "data" / "fortnite.duckdb"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "models"

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Helpers & JSON serialization
# ---------------------------------------------------------------------------


def _to_serializable(obj: Any) -> Any:
    """Recursively convert numpy/pandas scalars and containers to JSON-safe types."""
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if pd.isna(obj) if not isinstance(obj, (np.ndarray, pd.Series, pd.DataFrame)) else False:
        return None
    if isinstance(obj, np.ndarray):
        return [_to_serializable(v) for v in obj.tolist()]
    return obj


def _parse_squad_size(playlist: str) -> int:
    pl = str(playlist)
    if "Squad" in pl:
        return 4
    if "Trio" in pl:
        return 3
    if "Duo" in pl:
        return 2
    return 1


def _is_oos_era(version: str) -> bool:
    v = str(version)
    if "Release-40." in v or "Release-41." in v:
        return True
    if "Release-39." in v:
        return False
    raise ValueError(f"Unrecognized fortnite_version for temporal split: {v}")


# ---------------------------------------------------------------------------
# Data Loading & Storm / Landing Reconstruction
# ---------------------------------------------------------------------------


@dataclass
class MatchTables:
    matches: pd.DataFrame
    players: pd.DataFrame
    positions: pd.DataFrame
    storm_phases: pd.DataFrame
    fights: pd.DataFrame
    damage_events: pd.DataFrame
    health_timeline: pd.DataFrame


def load_cohort_tables(db_path: Path) -> MatchTables:
    """Load the 94 non-stub Zero Build BR matches and all related tables."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        matches = con.execute("""
            SELECT match_id,
                   file_name,
                   recorded_at_utc,
                   match_started_utc,
                   fortnite_version,
                   playlist,
                   is_zero_build,
                   team_size,
                   total_teams_data,
                   COALESCE(NULLIF(team_size, 0), total_teams_data) AS n_teams,
                   length_sec,
                   match_start_time,
                   match_end_time,
                   human_count,
                   bot_count,
                   owner_player_uid,
                   owner_name,
                   owner_team_index,
                   owner_placement,
                   owner_kills,
                   owner_team_kills,
                   storm_phase_count
            FROM matches
            WHERE playlist IS NOT NULL AND length_sec >= 120.0
            ORDER BY recorded_at_utc, match_id
        """).df()

        if len(matches) != 94:
            raise RuntimeError(f"Expected 94 non-stub BR matches, got {len(matches)}")

        matches["squad_size"] = matches["playlist"].map(_parse_squad_size).astype(int)
        matches["is_reload"] = matches["playlist"].str.contains("ForbiddenFruit", na=False).astype(int)
        matches["n_teams"] = matches["n_teams"].astype(int)
        matches["owner_placement"] = matches["owner_placement"].astype(int)
        matches["placement_pct"] = (matches["owner_placement"] - 1.0) / np.maximum(
            matches["n_teams"] - 1.0, 1.0
        )
        matches["is_win"] = (matches["owner_placement"] == 1).astype(int)
        matches["log_n_teams"] = np.log(matches["n_teams"].astype(float))
        matches["bot_share_lobby"] = matches["bot_count"] / np.maximum(
            matches["human_count"] + matches["bot_count"], 1
        )
        matches["is_oos_era"] = matches["fortnite_version"].map(_is_oos_era).astype(int)
        matches["era_label"] = np.where(matches["is_oos_era"] == 1, "Release-40.x/41.x", "Release-39.x")

        id_list = tuple(matches["match_id"].tolist())

        players = con.execute(f"""
            SELECT match_id, player_uid, name, is_bot, is_replay_owner,
                   team_index, placement, is_eliminated, death_time, time_alive,
                   kills, damage_dealt, damage_taken, hits_dealt, critical_hits
            FROM players
            WHERE match_id IN {id_list}
        """).df()

        positions = con.execute(f"""
            SELECT pos.match_id, pos.player_uid, pos.is_bot, pos.is_replay_owner,
                   pos.team_index, pos.t, pos.x, pos.y, pos.z, pos.speed_ms,
                   pos.is_skydiving, pos.is_gliding, pos.is_sprinting,
                   pos.is_crouched, pos.is_targeting, pos.is_in_storm, pos.is_downed
            FROM positions pos
            JOIN matches m ON pos.match_id = m.match_id
            WHERE pos.match_id IN {id_list}
              AND NOT pos.is_bot
              AND pos.team_index = m.owner_team_index
            ORDER BY pos.match_id, pos.player_uid, pos.t
        """).df()

        storm_phases = con.execute(f"""
            SELECT match_id, phase_index, start_t, end_t, duration_s,
                   from_x, from_y, from_radius, to_x, to_y, to_radius
            FROM storm_phases
            WHERE match_id IN {id_list}
            ORDER BY match_id, phase_index
        """).df()

        fights = con.execute(f"""
            SELECT f.match_id, f.player_uid, f.opponent_uid, f.opponent_is_bot,
                   f.start_t, f.end_t, f.first_hit_dealt_t,
                   f.damage_dealt, f.damage_taken, f.hits_dealt, f.hits_taken,
                   f.outcome
            FROM fights f
            JOIN matches m ON f.match_id = m.match_id
            JOIN players p ON f.match_id = p.match_id AND f.player_uid = p.player_uid
            WHERE f.match_id IN {id_list}
              AND NOT p.is_bot
              AND p.team_index = m.owner_team_index
            ORDER BY f.match_id, f.start_t
        """).df()

        damage_events = con.execute(f"""
            SELECT d.match_id, d.t, d.attacker_uid, d.attacker_is_bot,
                   d.victim_uid, d.victim_is_bot,
                   d.amount, d.amount_without_overkill,
                   d.is_critical, d.is_team_damage, d.is_self_damage, d.is_pre_match,
                   (pa.team_index = m.owner_team_index AND NOT pa.is_bot) AS atk_is_owner_team,
                   (pv.team_index = m.owner_team_index AND NOT pv.is_bot) AS vic_is_owner_team
            FROM damage_events d
            JOIN matches m ON d.match_id = m.match_id
            LEFT JOIN players pa ON d.match_id = pa.match_id AND d.attacker_uid = pa.player_uid
            LEFT JOIN players pv ON d.match_id = pv.match_id AND d.victim_uid = pv.player_uid
            WHERE d.match_id IN {id_list}
              AND NOT d.is_team_damage
              AND NOT d.is_self_damage
              AND NOT d.is_pre_match
              AND (
                  (pa.team_index = m.owner_team_index AND NOT pa.is_bot)
                  OR (pv.team_index = m.owner_team_index AND NOT pv.is_bot)
              )
            ORDER BY d.match_id, d.t
        """).df()

        health_timeline = con.execute(f"""
            SELECT h.match_id, h.player_uid, h.t, h.health, h.shield, h.total_hp
            FROM health_timeline h
            JOIN matches m ON h.match_id = m.match_id
            WHERE h.match_id IN {id_list}
              AND h.player_uid = m.owner_player_uid
            ORDER BY h.match_id, h.t
        """).df()
    finally:
        con.close()

    return MatchTables(
        matches=matches,
        players=players,
        positions=positions,
        storm_phases=storm_phases,
        fights=fights,
        damage_events=damage_events,
        health_timeline=health_timeline,
    )


def clean_match_storm_phases(sp_match: pd.DataFrame) -> pd.DataFrame:
    """Clean parser anomalies in storm_phases for a single match.

    Handles missing from_radius/to_radius (= 0.0) by chaining adjacent phase radii
    and drops degenerate/non-shrinking side-anomaly rows.
    """
    sp = sp_match.sort_values(["phase_index", "start_t"]).reset_index(drop=True).copy()
    # Drop completely empty rows (0 -> 0)
    sp = sp[~((sp["from_radius"] <= 0.0) & (sp["to_radius"] <= 0.0))].reset_index(drop=True)
    if sp.empty:
        return sp

    # Remove overlapping non-monotonic anomaly rows (e.g. phase_index=4: 0 -> 30 while phase 5: 385 -> 214.5)
    keep_mask = np.ones(len(sp), dtype=bool)
    for i in range(len(sp)):
        if sp.loc[i, "from_radius"] <= 0.0 and i + 1 < len(sp):
            nxt = sp.loc[i + 1]
            if nxt["from_radius"] > sp.loc[i, "to_radius"] and sp.loc[i, "end_t"] > nxt["start_t"]:
                keep_mask[i] = False
    sp = sp[keep_mask].reset_index(drop=True)

    # Forward/backward radius repair
    for i in range(len(sp)):
        if sp.loc[i, "from_radius"] <= 0.0:
            if i > 0 and sp.loc[i - 1, "to_radius"] > 0.0:
                sp.loc[i, "from_radius"] = sp.loc[i - 1, "to_radius"]
            elif sp.loc[i, "to_radius"] > 0.0:
                sp.loc[i, "from_radius"] = sp.loc[i, "to_radius"] * 1.5
        if sp.loc[i, "to_radius"] <= 0.0:
            if i + 1 < len(sp) and sp.loc[i + 1, "from_radius"] > 0.0:
                sp.loc[i, "to_radius"] = sp.loc[i + 1, "from_radius"]
            else:
                sp.loc[i, "to_radius"] = sp.loc[i, "from_radius"] * 0.5

    sp = sp[(sp["from_radius"] > 0.0) & (sp["to_radius"] > 0.0)].reset_index(drop=True)
    return sp


def storm_state_at_t(
    sp_clean: pd.DataFrame,
    t: float,
) -> tuple[int, float, float, float, float, float, float]:
    """Return strictly causal storm state at timestamp t (coordinates in cm, radii in cm).

    Returns:
      (storm_phase_idx, active_cx, active_cy, active_r, next_cx, next_cy, next_r)
    """
    n = len(sp_clean)
    if n == 0:
        return (0, 0.0, 0.0, 150000.0, 0.0, 0.0, 150000.0)

    # Before first storm shrink begins: phase 0 waiting / initial circle
    p0 = sp_clean.iloc[0]
    if t < p0["start_t"]:
        # Next safe zone is already visible during pre-shrink countdown
        return (
            int(p0["phase_index"]),
            float(p0["from_x"]),
            float(p0["from_y"]),
            float(p0["from_radius"]),
            float(p0["to_x"]),
            float(p0["to_y"]),
            float(p0["to_radius"]),
        )

    for i in range(n):
        row = sp_clean.iloc[i]
        s_t = float(row["start_t"])
        e_t = float(row["end_t"])
        if s_t <= t <= e_t:
            dur = max(e_t - s_t, 1e-6)
            frac = float(np.clip((t - s_t) / dur, 0.0, 1.0))
            cx = float(row["from_x"]) + frac * (float(row["to_x"]) - float(row["from_x"]))
            cy = float(row["from_y"]) + frac * (float(row["to_y"]) - float(row["from_y"]))
            rad = float(row["from_radius"]) + frac * (float(row["to_radius"]) - float(row["from_radius"]))
            return (
                int(row["phase_index"]),
                cx,
                cy,
                max(rad, 100.0),
                float(row["to_x"]),
                float(row["to_y"]),
                max(float(row["to_radius"]), 100.0),
            )
        # Between phase i end_t and phase i+1 start_t: wait window for phase i+1
        if i + 1 < n:
            nxt = sp_clean.iloc[i + 1]
            if e_t < t < float(nxt["start_t"]):
                return (
                    int(nxt["phase_index"]),
                    float(row["to_x"]),
                    float(row["to_y"]),
                    max(float(row["to_radius"]), 100.0),
                    float(nxt["to_x"]),
                    float(nxt["to_y"]),
                    max(float(nxt["to_radius"]), 100.0),
                )

    # Past final recorded storm phase end_t
    last = sp_clean.iloc[-1]
    return (
        int(last["phase_index"]),
        float(last["to_x"]),
        float(last["to_y"]),
        max(float(last["to_radius"]), 100.0),
        float(last["to_x"]),
        float(last["to_y"]),
        max(float(last["to_radius"]), 100.0),
    )


def detect_owner_landing_and_end(owner_pos: pd.DataFrame) -> tuple[float, float]:
    """Detect initial Battle Bus landing timestamp and last active position timestamp."""
    sky = owner_pos[(owner_pos["is_skydiving"] | owner_pos["is_gliding"]) & (owner_pos["t"] <= 150.0)]
    if not sky.empty:
        first_sky = float(sky["t"].min())
        after = owner_pos[
            (owner_pos["t"] > first_sky)
            & (~owner_pos["is_skydiving"])
            & (~owner_pos["is_gliding"])
        ]
        landing_t = float(after["t"].min()) if not after.empty else float(owner_pos["t"].min())
    else:
        landing_t = float(owner_pos["t"].min())
    o_max_t = float(owner_pos["t"].max())
    return landing_t, o_max_t


def _interp_pos_at_t(pos_t: np.ndarray, pos_x: np.ndarray, pos_y: np.ndarray, t: float) -> tuple[float, float]:
    """Return latest known position (x, y) in cm at timestamp <= t (causal)."""
    idx = int(np.searchsorted(pos_t, t, side="right")) - 1
    if idx < 0:
        idx = 0
    return float(pos_x[idx]), float(pos_y[idx])


def _storm_arrays_for_times(sp_clean: pd.DataFrame, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized causal storm active circle lookup for sorted timestamps.

    Returns (phase_idx, active_cx, active_cy, active_r_cm) arrays.
    """
    m = len(times)
    if sp_clean.empty:
        return (
            np.zeros(m, dtype=int),
            np.zeros(m, dtype=float),
            np.zeros(m, dtype=float),
            np.full(m, 150000.0, dtype=float),
        )
    out_idx = np.empty(m, dtype=int)
    out_cx = np.empty(m, dtype=float)
    out_cy = np.empty(m, dtype=float)
    out_r = np.empty(m, dtype=float)
    for k, tv in enumerate(times):
        s_idx, acx, acy, ar, _, _, _ = storm_state_at_t(sp_clean, float(tv))
        out_idx[k] = s_idx
        out_cx[k] = acx
        out_cy[k] = acy
        out_r[k] = ar
    return out_idx, out_cx, out_cy, out_r


# ---------------------------------------------------------------------------
# Feature Engineering: Design A (Panel) & Design B (Match-Level)
# ---------------------------------------------------------------------------


def build_datasets(tables: MatchTables) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct Design A dynamic checkpoint panel and Design B match-level dataset."""
    pos_by_match = {mid: g for mid, g in tables.positions.groupby("match_id")}
    sp_by_match = {mid: clean_match_storm_phases(g) for mid, g in tables.storm_phases.groupby("match_id")}
    fights_by_match = {mid: g for mid, g in tables.fights.groupby("match_id")}
    dmg_by_match = {mid: g for mid, g in tables.damage_events.groupby("match_id")}
    ht_by_match = {mid: g for mid, g in tables.health_timeline.groupby("match_id")}
    players_by_match = {mid: g for mid, g in tables.players.groupby("match_id")}

    panel_rows: list[dict[str, Any]] = []
    match_rows: list[dict[str, Any]] = []

    for _, m in tables.matches.iterrows():
        mid = m["match_id"]
        owner_uid = m["owner_player_uid"]
        owner_team = int(m["owner_team_index"])
        is_reload = int(m["is_reload"])

        m_pos = pos_by_match[mid]
        owner_pos = m_pos[m_pos["player_uid"] == owner_uid].sort_values("t").reset_index(drop=True)
        landing_t, o_max_t = detect_owner_landing_and_end(owner_pos)

        o_t_arr = owner_pos["t"].to_numpy(dtype=float)
        o_x_arr = owner_pos["x"].to_numpy(dtype=float)
        o_y_arr = owner_pos["y"].to_numpy(dtype=float)

        m_players = players_by_match[mid]
        mates = m_players[
            (m_players["team_index"] == owner_team)
            & (~m_players["is_bot"])
            & (m_players["player_uid"] != owner_uid)
        ].copy()
        mate_uids = mates["player_uid"].tolist()
        mate_death_map = dict(zip(mates["player_uid"], mates["death_time"]))
        mate_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for uid in mate_uids:
            mp = m_pos[m_pos["player_uid"] == uid].sort_values("t")
            if not mp.empty:
                mate_arrays[uid] = (
                    mp["t"].to_numpy(dtype=float),
                    mp["x"].to_numpy(dtype=float),
                    mp["y"].to_numpy(dtype=float),
                )

        sp_clean = sp_by_match.get(mid, pd.DataFrame())
        m_fights = fights_by_match.get(mid, pd.DataFrame())
        hvh_fights = m_fights[m_fights["opponent_is_bot"] == False].copy() if not m_fights.empty else pd.DataFrame()
        m_dmg = dmg_by_match.get(mid, pd.DataFrame())
        m_ht = ht_by_match.get(mid, pd.DataFrame()).sort_values("t").reset_index(drop=True)

        # ---- Precompute owner trajectory spatial ratio for Design B & lag lookups ----
        post_land_pos = owner_pos[(owner_pos["t"] >= landing_t) & (owner_pos["t"] <= o_max_t)].copy().reset_index(drop=True)
        pl_t = post_land_pos["t"].to_numpy(dtype=float)
        pl_x = post_land_pos["x"].to_numpy(dtype=float)
        pl_y = post_land_pos["y"].to_numpy(dtype=float)

        _, acx_arr, acy_arr, ar_arr = _storm_arrays_for_times(sp_clean, pl_t)
        zone_ratios = np.hypot(pl_x - acx_arr, pl_y - acy_arr) / ar_arr

        spreads = np.full(len(post_land_pos), np.nan, dtype=float)
        for uid in mate_uids:
            if uid not in mate_arrays:
                continue
            mt, mx, my = mate_arrays[uid]
            dt = mate_death_map.get(uid)
            dt_val = float(dt) if pd.notna(dt) else float("inf")
            m_idx = np.searchsorted(mt, pl_t, side="right") - 1
            valid = (pl_t < dt_val) & (m_idx >= 0)
            if np.any(valid):
                dists = np.hypot(pl_x[valid] - mx[m_idx[valid]], pl_y[valid] - my[m_idx[valid]]) / 100.0
                spreads[valid] = np.fmin(spreads[valid], dists)

        post_land_pos["zone_dist_ratio"] = zone_ratios
        post_land_pos["team_spread_m"] = spreads

        # ---- Design A Checkpoints: t_ckpt = landing_t + 30, +60, ..., <= o_max_t - 10 ----
        t_start = landing_t + 30.0
        t_end_cutoff = o_max_t - 10.0
        if t_end_cutoff >= t_start:
            ckpts = np.arange(t_start, t_end_cutoff + 1e-6, 30.0)
        else:
            ckpts = np.array([min(t_start, o_max_t - 5.0)])

        for ckpt_idx, t_ckpt in enumerate(ckpts):
            t_ckpt = float(t_ckpt)
            ox, oy = _interp_pos_at_t(o_t_arr, o_x_arr, o_y_arr, t_ckpt)
            ox_lag, oy_lag = _interp_pos_at_t(o_t_arr, o_x_arr, o_y_arr, t_ckpt - 30.0)

            s_idx, acx, acy, ar, ncx, ncy, nr = storm_state_at_t(sp_clean, t_ckpt)
            dist_act_cm = math.hypot(ox - acx, oy - acy)
            zone_dist_ratio = dist_act_cm / ar
            dist_to_zone_edge_m = (ar - dist_act_cm) / 100.0
            dist_next_cm = math.hypot(ox - ncx, oy - ncy)
            is_outside_next_zone = int(dist_next_cm > nr)

            _, acx_lag, acy_lag, ar_lag, _, _, _ = storm_state_at_t(sp_clean, t_ckpt - 30.0)
            zdr_lag = math.hypot(ox_lag - acx_lag, oy_lag - acy_lag) / ar_lag
            closing_toward_zone_30s = zdr_lag - zone_dist_ratio

            pos_to_t = post_land_pos[post_land_pos["t"] <= t_ckpt]
            in_storm_share_to_t = float(pos_to_t["is_in_storm"].mean()) if not pos_to_t.empty else 0.0

            win_30 = owner_pos[(owner_pos["t"] > t_ckpt - 30.0) & (owner_pos["t"] <= t_ckpt)]
            if win_30.empty:
                win_30 = owner_pos[owner_pos["t"] <= t_ckpt].tail(1)
            speed_30s_ms = float(win_30["speed_ms"].mean())
            crouch_target_share_30s = float((win_30["is_crouched"] | win_30["is_targeting"]).mean())
            sprint_share_30s = float(win_30["is_sprinting"].mean())

            # Team active & spread
            n_mates_total = max(len(mate_uids), 1)
            active_dists = []
            n_active_mates = 0
            for uid in mate_uids:
                dt = mate_death_map.get(uid)
                if pd.notna(dt) and float(dt) <= t_ckpt:
                    continue
                n_active_mates += 1
                if uid in mate_arrays:
                    mt, mx, my = mate_arrays[uid]
                    if mt[0] <= t_ckpt:
                        mx_t, my_t = _interp_pos_at_t(mt, mx, my, t_ckpt)
                        active_dists.append(math.hypot(ox - mx_t, oy - my_t) / 100.0)
            teammates_active_share = float(n_active_mates / n_mates_total)
            team_spread_raw_m = float(np.min(active_dists)) if active_dists else np.nan

            # Health timeline (causal <= t_ckpt), clamped >= 0 to avoid negative DBNO overkill artifacts
            ht_to_t = m_ht[m_ht["t"] <= t_ckpt]
            total_hp_t = max(float(ht_to_t.iloc[-1]["total_hp"]), 0.0) if not ht_to_t.empty else 100.0

            # Damage events (causal <= t_ckpt; use symmetric d.amount populated 100% of rows)
            elapsed_min = max((t_ckpt - landing_t) / 60.0, 0.5)
            if not m_dmg.empty:
                d_to_t = m_dmg[m_dmg["t"] <= t_ckpt]
                d_atk = d_to_t[d_to_t["atk_is_owner_team"]]
                d_vic = d_to_t[d_to_t["vic_is_owner_team"]]
                hvh_dmg_dealt = float(d_atk[d_atk["victim_is_bot"] == False]["amount"].sum())
                bot_dmg_dealt = float(d_atk[d_atk["victim_is_bot"] == True]["amount"].sum())
                tot_dmg_dealt = hvh_dmg_dealt + bot_dmg_dealt
                dmg_taken = float(d_vic["amount"].sum())
            else:
                hvh_dmg_dealt = 0.0
                bot_dmg_dealt = 0.0
                tot_dmg_dealt = 0.0
                dmg_taken = 0.0

            human_dmg_dealt_rate_to_t = hvh_dmg_dealt / elapsed_min
            dmg_taken_rate_to_t = dmg_taken / elapsed_min
            net_dmg_rate_to_t = human_dmg_dealt_rate_to_t - dmg_taken_rate_to_t
            bot_dmg_share_to_t = (bot_dmg_dealt / tot_dmg_dealt) if tot_dmg_dealt > 0.0 else 0.0

            # Fights (causal <= t_ckpt)
            if not hvh_fights.empty:
                f_started = hvh_fights[hvh_fights["start_t"] <= t_ckpt]
                n_f_started = len(f_started)
                if n_f_started > 0:
                    first_hits = (
                        f_started["first_hit_dealt_t"].notna()
                        & (f_started["first_hit_dealt_t"] <= t_ckpt)
                        & ((f_started["first_hit_dealt_t"] - f_started["start_t"]).abs() <= 0.05)
                    )
                    first_hit_share_to_t = float(first_hits.mean())
                else:
                    first_hit_share_to_t = 0.5

                f_ended = hvh_fights[(hvh_fights["end_t"] <= t_ckpt) & (hvh_fights["outcome"].isin(["Won", "Lost"]))]
                n_f_ended = len(f_ended)
                fight_win_rate_to_t = float((f_ended["outcome"] == "Won").mean()) if n_f_ended > 0 else 0.5
            else:
                n_f_started = 0
                n_f_ended = 0
                first_hit_share_to_t = 0.5
                fight_win_rate_to_t = 0.5

            panel_rows.append({
                "match_id": mid,
                "ckpt_idx": int(ckpt_idx),
                "t_ckpt": t_ckpt,
                "t_min": t_ckpt / 60.0,
                "t_post_land_s": t_ckpt - landing_t,
                "landing_t": landing_t,
                "o_max_t": o_max_t,
                # Targets & metadata
                "owner_placement": int(m["owner_placement"]),
                "n_teams": int(m["n_teams"]),
                "squad_size": int(m["squad_size"]),
                "placement_pct": float(m["placement_pct"]),
                "is_win": int(m["is_win"]),
                "fortnite_version": m["fortnite_version"],
                "is_oos_era": int(m["is_oos_era"]),
                # Structural controls
                "storm_phase_idx": int(s_idx),
                "is_reload": is_reload,
                "log_n_teams": float(m["log_n_teams"]),
                "bot_share_lobby": float(m["bot_share_lobby"]),
                # Spatial / Zone
                "zone_dist_ratio": zone_dist_ratio,
                "dist_to_zone_edge_m": dist_to_zone_edge_m,
                "is_outside_next_zone": is_outside_next_zone,
                "closing_toward_zone_30s": closing_toward_zone_30s,
                "in_storm_share_to_t": in_storm_share_to_t,
                # Team & Mobility
                "team_spread_raw_m": team_spread_raw_m,
                "teammates_active_share": teammates_active_share,
                "speed_30s_ms": speed_30s_ms,
                "crouch_target_share_30s": crouch_target_share_30s,
                "sprint_share_30s": sprint_share_30s,
                # Combat & Health
                "total_hp_t": total_hp_t,
                "human_dmg_dealt_rate_to_t": human_dmg_dealt_rate_to_t,
                "dmg_taken_rate_to_t": dmg_taken_rate_to_t,
                "net_dmg_rate_to_t": net_dmg_rate_to_t,
                "first_hit_share_to_t": first_hit_share_to_t,
                "fight_win_rate_to_t": fight_win_rate_to_t,
                "bot_dmg_share_to_t": bot_dmg_share_to_t,
                "n_hvh_fights_started_to_t": int(n_f_started),
                "n_hvh_fights_ended_to_t": int(n_f_ended),
            })

        # ---- Design B: Match-Level Duration-Free Rates & Early-Game Features ----
        early_win_s = 90.0 if is_reload == 1 else 180.0
        early_end_t = min(landing_t + early_win_s, o_max_t)
        early_pos = post_land_pos[post_land_pos["t"] <= early_end_t]
        early_min = max((early_end_t - landing_t) / 60.0, 0.25)
        full_min = max((o_max_t - landing_t) / 60.0, 0.5)

        early_zone_dist_ratio = float(early_pos["zone_dist_ratio"].mean()) if not early_pos.empty else float(post_land_pos["zone_dist_ratio"].mean())
        early_spreads = early_pos["team_spread_m"].dropna()
        all_spreads = post_land_pos["team_spread_m"].dropna()
        team_spread_median_m = float(all_spreads.median()) if not all_spreads.empty else np.nan
        early_team_spread_m = float(early_spreads.median()) if not early_spreads.empty else team_spread_median_m

        zone_center_share = float((post_land_pos["zone_dist_ratio"] < 0.5).mean())
        zone_edge_share = float(((post_land_pos["zone_dist_ratio"] >= 0.6) & (post_land_pos["zone_dist_ratio"] <= 1.0)).mean())
        in_storm_share = float(post_land_pos["is_in_storm"].mean())
        crouch_target_share = float((post_land_pos["is_crouched"] | post_land_pos["is_targeting"]).mean())

        if not m_dmg.empty:
            d_early = m_dmg[(m_dmg["t"] <= early_end_t) & (m_dmg["atk_is_owner_team"]) & (m_dmg["victim_is_bot"] == False)]
            early_human_dmg_rate = float(d_early["amount"].sum()) / early_min

            d_full = m_dmg[m_dmg["t"] <= o_max_t]
            d_atk = d_full[d_full["atk_is_owner_team"]]
            d_hvh = d_atk[d_atk["victim_is_bot"] == False]
            d_bot = d_atk[d_atk["victim_is_bot"] == True]
            d_vic = d_full[d_full["vic_is_owner_team"]]

            hvh_sum = float(d_hvh["amount"].sum())
            bot_sum = float(d_bot["amount"].sum())
            tot_sum = hvh_sum + bot_sum

            human_dmg_rate = hvh_sum / full_min
            dmg_taken_rate = float(d_vic["amount"].sum()) / full_min
            crit_hit_share = float(d_hvh["is_critical"].mean()) if len(d_hvh) > 0 else 0.0
            bot_dmg_share = (bot_sum / tot_sum) if tot_sum > 0.0 else 0.0
        else:
            early_human_dmg_rate = 0.0
            human_dmg_rate = 0.0
            dmg_taken_rate = 0.0
            crit_hit_share = 0.0
            bot_dmg_share = 0.0

        if not hvh_fights.empty:
            fh = (
                hvh_fights["first_hit_dealt_t"].notna()
                & ((hvh_fights["first_hit_dealt_t"] - hvh_fights["start_t"]).abs() <= 0.05)
            )
            team_first_hit_share = float(fh.mean())
        else:
            team_first_hit_share = 0.5

        match_rows.append({
            "match_id": mid,
            "playlist": m["playlist"],
            "fortnite_version": m["fortnite_version"],
            "era_label": m["era_label"],
            "is_oos_era": int(m["is_oos_era"]),
            "squad_size": int(m["squad_size"]),
            "n_teams": int(m["n_teams"]),
            "owner_placement": int(m["owner_placement"]),
            "placement_pct": float(m["placement_pct"]),
            "is_win": int(m["is_win"]),
            "landing_t": landing_t,
            "o_max_t": o_max_t,
            # Design B duration-free predictors
            "early_zone_dist_ratio": early_zone_dist_ratio,
            "early_team_spread_m": early_team_spread_m,
            "early_human_dmg_rate": early_human_dmg_rate,
            "team_spread_median_m": team_spread_median_m,
            "zone_center_share": zone_center_share,
            "zone_edge_share": zone_edge_share,
            "in_storm_share": in_storm_share,
            "team_first_hit_share": team_first_hit_share,
            "human_dmg_rate": human_dmg_rate,
            "dmg_taken_rate": dmg_taken_rate,
            "crit_hit_share": crit_hit_share,
            "bot_dmg_share": bot_dmg_share,
            "crouch_target_share": crouch_target_share,
            "is_reload": is_reload,
            "bot_share_lobby": float(m["bot_share_lobby"]),
        })

    panel_df = pd.DataFrame(panel_rows)
    match_df = pd.DataFrame(match_rows)

    # Cleanly impute rare missing team_spread (when all teammates died before t_ckpt)
    spread_global_med = float(panel_df["team_spread_raw_m"].median())
    panel_df["team_spread_m"] = panel_df["team_spread_raw_m"].fillna(spread_global_med)

    if match_df["team_spread_median_m"].isna().any():
        m_med = float(match_df["team_spread_median_m"].median())
        match_df["team_spread_median_m"] = match_df["team_spread_median_m"].fillna(m_med)
    if match_df["early_team_spread_m"].isna().any():
        match_df["early_team_spread_m"] = match_df["early_team_spread_m"].fillna(match_df["team_spread_median_m"])

    return panel_df, match_df


# ---------------------------------------------------------------------------
# Econometric Helpers
# ---------------------------------------------------------------------------


def compute_vif_table(df: pd.DataFrame, features: list[str]) -> list[dict[str, Any]]:
    """Compute Variance Inflation Factors on standardized design matrix with intercept."""
    X = df[features].astype(float).copy()
    X_std = (X - X.mean()) / X.std(ddof=0).replace(0.0, 1.0)
    X_mat = sm.add_constant(X_std, has_constant="add").values
    rows = []
    for i, col in enumerate(features):
        vif_val = float(variance_inflation_factor(X_mat, i + 1))
        rows.append({"feature": col, "vif": vif_val})
    return sorted(rows, key=lambda r: r["vif"], reverse=True)


def _extract_sm_table(res: Any, features: list[str], odds_ratio: bool = False) -> list[dict[str, Any]]:
    """Format statsmodels regression result table into serializable records."""
    names = ["const"] + features
    params = res.params
    bse = res.bse
    tvals = res.tvalues
    pvals = res.pvalues
    ci = res.conf_int()
    rows = []
    for idx, name in enumerate(names):
        coef = float(params.iloc[idx] if hasattr(params, "iloc") else params[idx])
        se = float(bse.iloc[idx] if hasattr(bse, "iloc") else bse[idx])
        stat = float(tvals.iloc[idx] if hasattr(tvals, "iloc") else tvals[idx])
        pval = float(pvals.iloc[idx] if hasattr(pvals, "iloc") else pvals[idx])
        ci_lo = float(ci.iloc[idx, 0] if hasattr(ci, "iloc") else ci[idx, 0])
        ci_hi = float(ci.iloc[idx, 1] if hasattr(ci, "iloc") else ci[idx, 1])
        rec: dict[str, Any] = {
            "term": name,
            "coef": coef,
            "se": se,
            "stat": stat,
            "p_value": pval,
            "ci_low": ci_lo,
            "ci_high": ci_hi,
        }
        if odds_ratio:
            rec["odds_ratio"] = float(np.exp(np.clip(coef, -20.0, 20.0)))
            rec["or_ci_low"] = float(np.exp(np.clip(ci_lo, -20.0, 20.0)))
            rec["or_ci_high"] = float(np.exp(np.clip(ci_hi, -20.0, 20.0)))
        rows.append(rec)
    return rows


def run_design_a_econometrics(panel_df: pd.DataFrame) -> dict[str, Any]:
    """Run Design A panel regressions with match_id-clustered robust SEs."""
    # Note: omit net_dmg_rate_to_t (= human_dmg_dealt_rate_to_t - dmg_taken_rate_to_t)
    # and dist_to_zone_edge_m (= R*(1 - zone_dist_ratio)) in the baseline linear spec
    # to avoid exact/near collinearity; inspect VIFs explicitly!
    features_econ = [
        "t_min",
        "storm_phase_idx",
        "is_reload",
        "log_n_teams",
        "bot_share_lobby",
        "zone_dist_ratio",
        "is_outside_next_zone",
        "closing_toward_zone_30s",
        "in_storm_share_to_t",
        "team_spread_m",
        "teammates_active_share",
        "speed_30s_ms",
        "crouch_target_share_30s",
        "sprint_share_30s",
        "total_hp_t",
        "human_dmg_dealt_rate_to_t",
        "dmg_taken_rate_to_t",
        "first_hit_share_to_t",
        "fight_win_rate_to_t",
        "bot_dmg_share_to_t",
    ]

    groups = panel_df["match_id"]
    X = sm.add_constant(panel_df[features_econ].astype(float), has_constant="add")
    y_pct = panel_df["placement_pct"].astype(float)
    y_win = panel_df["is_win"].astype(int)

    # 1. OLS (placement_pct) clustered by match_id
    ols_res = sm.OLS(y_pct, X).fit(cov_type="cluster", cov_kwds={"groups": groups})

    # Standardized betas for OLS
    y_sd = float(y_pct.std(ddof=0))
    std_betas = []
    for col in features_econ:
        x_sd = float(panel_df[col].std(ddof=0))
        b = float(ols_res.params[col])
        std_betas.append({
            "feature": col,
            "std_beta": b * (x_sd / y_sd) if y_sd > 0 else 0.0,
            "p_value": float(ols_res.pvalues[col]),
        })
    std_betas.sort(key=lambda r: abs(r["std_beta"]), reverse=True)

    # 2. Fractional Logit (GLM Binomial with logit link) clustered by match_id
    frac_res = sm.GLM(y_pct, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": groups}
    )
    # Fractional Logit AME: mean(p * (1 - p)) * beta
    p_hat_frac = frac_res.predict(X).to_numpy()
    scale_frac = float(np.mean(p_hat_frac * (1.0 - p_hat_frac)))
    frac_ame = [
        {
            "feature": col,
            "ame": float(frac_res.params[col]) * scale_frac,
            "se_approx": float(frac_res.bse[col]) * scale_frac,
            "p_value": float(frac_res.pvalues[col]),
        }
        for col in features_econ
    ]

    # 3. Standard BR Raw Placement OLS robustness check (is_reload == 0)
    std_mask = panel_df["is_reload"] == 0
    std_df = panel_df[std_mask].copy()
    features_std_br = [c for c in features_econ if c != "is_reload"]
    X_std_br = sm.add_constant(std_df[features_std_br].astype(float), has_constant="add")
    y_raw = std_df["owner_placement"].astype(float)
    raw_ols_res = sm.OLS(y_raw, X_std_br).fit(
        cov_type="cluster", cov_kwds={"groups": std_df["match_id"]}
    )

    # 4. Logistic Regression (is_win) clustered by match_id
    logit_res = sm.Logit(y_win, X).fit(
        disp=False, maxiter=200, cov_type="cluster", cov_kwds={"groups": groups}
    )
    mfx = logit_res.get_margeff(at="overall", method="dydx")
    mfx_df = mfx.summary_frame()
    logit_ame = []
    for i, col in enumerate(features_econ):
        logit_ame.append({
            "feature": col,
            "ame": float(mfx_df.iloc[i]["dy/dx"]),
            "se": float(mfx_df.iloc[i]["Std. Err."]),
            "z": float(mfx_df.iloc[i]["z"]),
            "p_value": float(mfx_df.iloc[i]["Pr(>|z|)"]),
        })
    logit_ame.sort(key=lambda r: abs(r["ame"]), reverse=True)

    # Overall Wald test (joint significance of all non-constant predictors)
    r_mat = np.zeros((len(features_econ), len(features_econ) + 1))
    for i in range(len(features_econ)):
        r_mat[i, i + 1] = 1.0
    wald_all = logit_res.wald_test(r_mat, scalar=True)

    # VIF table
    vif_table = compute_vif_table(panel_df, features_econ)

    return {
        "n_obs": int(len(panel_df)),
        "n_matches": int(panel_df["match_id"].nunique()),
        "features": features_econ,
        "ols_placement_pct": {
            "r2": float(ols_res.rsquared),
            "adj_r2": float(ols_res.rsquared_adj),
            "rmse": float(np.sqrt(ols_res.mse_resid)),
            "f_stat": float(ols_res.fvalue) if ols_res.fvalue is not None else None,
            "f_pvalue": float(ols_res.f_pvalue) if ols_res.f_pvalue is not None else None,
            "coefficients": _extract_sm_table(ols_res, features_econ),
            "standardized_betas": std_betas,
        },
        "fractional_logit_placement_pct": {
            "pseudo_r2_deviance": float(1.0 - frac_res.deviance / frac_res.null_deviance),
            "llf": float(frac_res.llf),
            "aic": float(frac_res.aic),
            "coefficients": _extract_sm_table(frac_res, features_econ),
            "ame": frac_ame,
        },
        "standard_br_raw_placement_ols": {
            "n_obs": int(len(std_df)),
            "n_matches": int(std_df["match_id"].nunique()),
            "r2": float(raw_ols_res.rsquared),
            "adj_r2": float(raw_ols_res.rsquared_adj),
            "rmse": float(np.sqrt(raw_ols_res.mse_resid)),
            "coefficients": _extract_sm_table(raw_ols_res, features_std_br),
        },
        "logit_is_win": {
            "mcfadden_pseudo_r2": float(logit_res.prsquared),
            "llf": float(logit_res.llf),
            "llnull": float(logit_res.llnull),
            "aic": float(logit_res.aic),
            "wald_chi2": float(wald_all.statistic),
            "wald_p_value": float(wald_all.pvalue),
            "coefficients": _extract_sm_table(logit_res, features_econ, odds_ratio=True),
            "ame": logit_ame,
        },
        "vif": vif_table,
    }


# ---------------------------------------------------------------------------
# Design A ML Suite: GroupKFold + Temporal OOT + SHAP + PDP
# ---------------------------------------------------------------------------


ML_FEATURES_A = [
    "t_min",
    "storm_phase_idx",
    "is_reload",
    "log_n_teams",
    "bot_share_lobby",
    "zone_dist_ratio",
    "dist_to_zone_edge_m",
    "is_outside_next_zone",
    "closing_toward_zone_30s",
    "in_storm_share_to_t",
    "team_spread_m",
    "teammates_active_share",
    "speed_30s_ms",
    "crouch_target_share_30s",
    "sprint_share_30s",
    "total_hp_t",
    "human_dmg_dealt_rate_to_t",
    "dmg_taken_rate_to_t",
    "net_dmg_rate_to_t",
    "first_hit_share_to_t",
    "fight_win_rate_to_t",
    "bot_dmg_share_to_t",
]

ACTIONABLE_LEVERS = [
    "zone_dist_ratio",
    "team_spread_m",
    "first_hit_share_to_t",
    "in_storm_share_to_t",
    "total_hp_t",
    "bot_dmg_share_to_t",
]

TACTICAL_COACH_FEATURES = [
    "zone_dist_ratio",
    "is_outside_next_zone",
    "in_storm_share_to_t",
    "closing_toward_zone_30s",
    "team_spread_m",
    "teammates_active_share",
    "total_hp_t",
    "human_dmg_dealt_rate_to_t",
    "dmg_taken_rate_to_t",
    "first_hit_share_to_t",
    "fight_win_rate_to_t",
    "bot_dmg_share_to_t",
    "sprint_share_30s",
    "crouch_target_share_30s",
]


def _make_lgb_reg() -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=120,
        learning_rate=0.03,
        num_leaves=6,
        max_depth=3,
        min_child_samples=40,
        subsample=0.75,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=0.5,
        reg_lambda=5.0,
        random_state=RANDOM_STATE,
        verbosity=-1,
    )


def _make_lgb_clf() -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=120,
        learning_rate=0.03,
        num_leaves=6,
        max_depth=3,
        min_child_samples=40,
        subsample=0.75,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=0.5,
        reg_lambda=5.0,
        random_state=RANDOM_STATE,
        verbosity=-1,
    )


def _make_xgb_reg() -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        n_estimators=120,
        learning_rate=0.03,
        max_depth=3,
        min_child_weight=25,
        subsample=0.75,
        colsample_bytree=0.7,
        reg_alpha=0.5,
        reg_lambda=5.0,
        random_state=RANDOM_STATE,
        n_jobs=4,
        verbosity=0,
    )


def _make_xgb_clf() -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=120,
        learning_rate=0.03,
        max_depth=3,
        min_child_weight=25,
        subsample=0.75,
        colsample_bytree=0.7,
        reg_alpha=0.5,
        reg_lambda=5.0,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=4,
        verbosity=0,
    )


def _eval_reg(y_true: np.ndarray, y_pred: np.ndarray, sample_weight: np.ndarray | None = None) -> dict[str, float]:
    y_clip = np.clip(y_pred, 0.0, 1.0)
    res = {
        "r2": float(r2_score(y_true, y_clip)),
        "rmse": float(root_mean_squared_error(y_true, y_clip)),
        "mae": float(mean_absolute_error(y_true, y_clip)),
    }
    if sample_weight is not None:
        res["match_weighted_r2"] = float(r2_score(y_true, y_clip, sample_weight=sample_weight))
        res["match_weighted_rmse"] = float(root_mean_squared_error(y_true, y_clip, sample_weight=sample_weight))
    return res


def _eval_clf(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    p_clip = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    return {
        "roc_auc": float(roc_auc_score(y_true, p_clip)),
        "pr_auc": float(average_precision_score(y_true, p_clip)),
        "brier_score": float(brier_score_loss(y_true, p_clip)),
        "log_loss": float(log_loss(y_true, p_clip)),
    }


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _extract_shap_matrix(model: Any, X_eval: pd.DataFrame) -> np.ndarray:
    """Compute 2D SHAP array (n_samples, n_features) safely across shap versions."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vals = shap.TreeExplainer(model).shap_values(X_eval)
    if isinstance(vals, list):
        vals = vals[-1]
    arr = np.asarray(vals, dtype=float)
    if arr.ndim == 3:
        arr = arr[:, :, -1]
    return arr


def _run_cv_suite(
    X: pd.DataFrame,
    y_reg: np.ndarray,
    y_clf: np.ndarray,
    groups: np.ndarray,
    w_match: np.ndarray,
    splitter: Any,
    collect_oof_details: bool = False,
) -> dict[str, Any]:
    """Run grouped CV with match-equal inverse-length weights for LGB, XGB, and Linear."""
    from sklearn.linear_model import Ridge

    n = len(X)
    oof_lgb_reg = np.zeros(n)
    oof_xgb_reg = np.zeros(n)
    oof_lin_reg = np.zeros(n)
    oof_lgb_clf = np.zeros(n)
    oof_xgb_clf = np.zeros(n)
    oof_lin_clf = np.zeros(n)
    oof_folds = np.full(n, -1, dtype=int)
    fold_match_aucs = {"lightgbm": [], "xgboost": [], "linear_l2": []}

    feat_idx_map = {col: i for i, col in enumerate(X.columns)}
    coach_indices = [feat_idx_map[c] for c in TACTICAL_COACH_FEATURES]
    n_coach = len(TACTICAL_COACH_FEATURES)

    shap_reg_oof = np.zeros((n, n_coach), dtype=float) if collect_oof_details else None
    shap_clf_oof = np.zeros((n, n_coach), dtype=float) if collect_oof_details else None
    lin_reg_oof = np.zeros((n, n_coach), dtype=float) if collect_oof_details else None
    lin_clf_oof = np.zeros((n, n_coach), dtype=float) if collect_oof_details else None

    for fold_id, (tr_idx, va_idx) in enumerate(splitter.split(X, y_clf, groups=groups)):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        w_tr = w_match[tr_idx]
        oof_folds[va_idx] = fold_id

        m_lgb_r = _make_lgb_reg().fit(X_tr, y_reg[tr_idx], sample_weight=w_tr)
        oof_lgb_reg[va_idx] = m_lgb_r.predict(X_va)

        m_xgb_r = _make_xgb_reg().fit(X_tr, y_reg[tr_idx], sample_weight=w_tr)
        oof_xgb_reg[va_idx] = m_xgb_r.predict(X_va)

        m_lgb_c = _make_lgb_clf().fit(X_tr, y_clf[tr_idx], sample_weight=w_tr)
        oof_lgb_clf[va_idx] = m_lgb_c.predict_proba(X_va)[:, 1]

        m_xgb_c = _make_xgb_clf().fit(X_tr, y_clf[tr_idx], sample_weight=w_tr)
        oof_xgb_clf[va_idx] = m_xgb_c.predict_proba(X_va)[:, 1]

        sc = StandardScaler().fit(X_tr)
        X_tr_s = sc.transform(X_tr)
        X_va_s = sc.transform(X_va)
        m_lin_r = Ridge(alpha=50.0).fit(X_tr_s, y_reg[tr_idx], sample_weight=w_tr)
        oof_lin_reg[va_idx] = m_lin_r.predict(X_va_s)
        m_lin_c = LogisticRegression(C=0.05, max_iter=500).fit(X_tr_s, y_clf[tr_idx], sample_weight=w_tr)
        oof_lin_clf[va_idx] = m_lin_c.predict_proba(X_va_s)[:, 1]

        if collect_oof_details:
            sr_va = _extract_shap_matrix(m_lgb_r, X_va)
            sc_va = _extract_shap_matrix(m_lgb_c, X_va)
            shap_reg_oof[va_idx, :] = sr_va[:, coach_indices]
            shap_clf_oof[va_idx, :] = sc_va[:, coach_indices]
            lin_reg_oof[va_idx, :] = X_va_s[:, coach_indices] * m_lin_r.coef_[coach_indices]
            lin_clf_oof[va_idx, :] = X_va_s[:, coach_indices] * m_lin_c.coef_[0, coach_indices]

        va_m = pd.DataFrame({
            "match_id": groups[va_idx],
            "y": y_clf[va_idx],
            "lgb": oof_lgb_clf[va_idx],
            "xgb": oof_xgb_clf[va_idx],
            "lin": oof_lin_clf[va_idx],
        }).groupby("match_id", as_index=False).mean()
        if va_m["y"].nunique() == 2:
            fold_match_aucs["lightgbm"].append(float(roc_auc_score(va_m["y"], va_m["lgb"])))
            fold_match_aucs["xgboost"].append(float(roc_auc_score(va_m["y"], va_m["xgb"])))
            fold_match_aucs["linear_l2"].append(float(roc_auc_score(va_m["y"], va_m["lin"])))

    oof_blend_reg = np.clip(0.75 * np.clip(oof_lgb_reg, 0.0, 1.0) + 0.25 * np.clip(oof_lin_reg, 0.0, 1.0), 0.0, 1.0)
    oof_blend_clf = np.clip(0.65 * np.clip(oof_lin_clf, 1e-6, 1.0 - 1e-6) + 0.35 * np.clip(oof_lgb_clf, 1e-6, 1.0 - 1e-6), 1e-6, 1.0 - 1e-6)

    oof_df = pd.DataFrame({
        "match_id": groups,
        "y_reg": y_reg,
        "y_clf": y_clf,
        "lgb_reg": np.clip(oof_lgb_reg, 0.0, 1.0),
        "xgb_reg": np.clip(oof_xgb_reg, 0.0, 1.0),
        "lin_reg": np.clip(oof_lin_reg, 0.0, 1.0),
        "blend_reg": oof_blend_reg,
        "lgb_clf": np.clip(oof_lgb_clf, 1e-6, 1.0 - 1e-6),
        "xgb_clf": np.clip(oof_xgb_clf, 1e-6, 1.0 - 1e-6),
        "lin_clf": np.clip(oof_lin_clf, 1e-6, 1.0 - 1e-6),
        "blend_clf": oof_blend_clf,
    })
    m_oof = oof_df.groupby("match_id", as_index=False).mean()

    res = {
        "checkpoint": {
            "lightgbm_reg": _eval_reg(y_reg, oof_lgb_reg, w_match),
            "xgboost_reg": _eval_reg(y_reg, oof_xgb_reg, w_match),
            "ridge_reg": _eval_reg(y_reg, oof_lin_reg, w_match),
            "blend_reg": _eval_reg(y_reg, oof_blend_reg, w_match),
            "lightgbm_clf": _eval_clf(y_clf, oof_lgb_clf),
            "xgboost_clf": _eval_clf(y_clf, oof_xgb_clf),
            "linear_l2_clf": _eval_clf(y_clf, oof_lin_clf),
            "blend_clf": _eval_clf(y_clf, oof_blend_clf),
        },
        "match_aggregated": {
            "n_matches": int(len(m_oof)),
            "lightgbm_reg": _eval_reg(m_oof["y_reg"].to_numpy(), m_oof["lgb_reg"].to_numpy()),
            "xgboost_reg": _eval_reg(m_oof["y_reg"].to_numpy(), m_oof["xgb_reg"].to_numpy()),
            "ridge_reg": _eval_reg(m_oof["y_reg"].to_numpy(), m_oof["lin_reg"].to_numpy()),
            "blend_reg": _eval_reg(m_oof["y_reg"].to_numpy(), m_oof["blend_reg"].to_numpy()),
            "lightgbm_clf": _eval_clf(m_oof["y_clf"].to_numpy(), m_oof["lgb_clf"].to_numpy()),
            "xgboost_clf": _eval_clf(m_oof["y_clf"].to_numpy(), m_oof["xgb_clf"].to_numpy()),
            "linear_l2_clf": _eval_clf(m_oof["y_clf"].to_numpy(), m_oof["lin_clf"].to_numpy()),
            "blend_clf": _eval_clf(m_oof["y_clf"].to_numpy(), m_oof["blend_clf"].to_numpy()),
            "mean_fold_match_auc": {
                k: float(np.mean(v)) if v else None for k, v in fold_match_aucs.items()
            },
        },
    }
    if collect_oof_details:
        res["_oof_arrays"] = {
            "cv_fold": oof_folds,
            "oof_lgb_place_pct": np.clip(oof_lgb_reg, 0.0, 1.0),
            "oof_ridge_place_pct": np.clip(oof_lin_reg, 0.0, 1.0),
            "oof_exp_place_pct": oof_blend_reg,
            "oof_lin_win_prob": np.clip(oof_lin_clf, 1e-6, 1.0 - 1e-6),
            "oof_lgb_win_prob": np.clip(oof_lgb_clf, 1e-6, 1.0 - 1e-6),
            "oof_win_prob": oof_blend_clf,
            "shap_reg_oof": shap_reg_oof,
            "shap_clf_oof": shap_clf_oof,
            "lin_reg_oof": lin_reg_oof,
            "lin_clf_oof": lin_clf_oof,
        }
    return res


def build_checkpoint_predictions_df(panel_df: pd.DataFrame, oof_arrays: dict[str, Any]) -> pd.DataFrame:
    """Assemble per-checkpoint OOF predictions, deltas, and SHAP/linear coach drivers."""
    base_cols = [
        "match_id", "ckpt_idx", "t_ckpt", "t_min", "t_post_land_s", "landing_t", "o_max_t",
        "n_teams", "squad_size", "is_reload", "owner_placement", "placement_pct", "is_win",
        "storm_phase_idx", "dist_to_zone_edge_m", "speed_30s_ms", "net_dmg_rate_to_t",
        "n_hvh_fights_started_to_t", "n_hvh_fights_ended_to_t",
    ] + TACTICAL_COACH_FEATURES

    pred_df = panel_df[base_cols].copy().reset_index(drop=True)
    pred_df["cv_fold"] = oof_arrays["cv_fold"]
    pred_df["oof_lgb_place_pct"] = oof_arrays["oof_lgb_place_pct"]
    pred_df["oof_ridge_place_pct"] = oof_arrays["oof_ridge_place_pct"]
    pred_df["oof_exp_place_pct"] = oof_arrays["oof_exp_place_pct"]
    pred_df["oof_exp_place_rank"] = 1.0 + pred_df["oof_exp_place_pct"] * np.maximum(
        pred_df["n_teams"].astype(float) - 1.0, 1.0
    )
    pred_df["oof_lin_win_prob"] = oof_arrays["oof_lin_win_prob"]
    pred_df["oof_lgb_win_prob"] = oof_arrays["oof_lgb_win_prob"]
    pred_df["oof_win_prob"] = oof_arrays["oof_win_prob"]

    shap_reg = oof_arrays["shap_reg_oof"]
    shap_clf = oof_arrays["shap_clf_oof"]
    lin_reg = oof_arrays["lin_reg_oof"]
    lin_clf = oof_arrays["lin_clf_oof"]

    for j, feat in enumerate(TACTICAL_COACH_FEATURES):
        pred_df[f"shap_place_{feat}"] = shap_reg[:, j]
        pred_df[f"shap_win_{feat}"] = shap_clf[:, j]
        pred_df[f"lin_place_{feat}"] = lin_reg[:, j]
        pred_df[f"lin_win_{feat}"] = lin_clf[:, j]
        pred_df[f"driver_place_pct_{feat}"] = 0.75 * shap_reg[:, j] + 0.25 * lin_reg[:, j]
        pred_df[f"driver_win_logodds_{feat}"] = 0.35 * shap_clf[:, j] + 0.65 * lin_clf[:, j]

    # Sort deterministically within match to compute step-to-step deltas cleanly
    pred_df = pred_df.sort_values(["match_id", "t_ckpt"]).reset_index(drop=True)
    pred_df["delta_win_pp"] = (
        pred_df.groupby("match_id")["oof_win_prob"].diff().fillna(0.0) * 100.0
    )
    pred_df["delta_place_rank"] = (
        pred_df.groupby("match_id")["oof_exp_place_rank"].diff().fillna(0.0)
    )

    return pred_df


def run_design_a_ml(panel_df: pd.DataFrame) -> tuple[dict[str, Any], lgb.LGBMRegressor, lgb.LGBMClassifier, pd.DataFrame]:
    """Run GroupKFold, StratifiedGroupKFold & Temporal OOT evaluations + SHAP + PDP."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import StratifiedGroupKFold

    X = panel_df[ML_FEATURES_A].astype(float)
    y_reg = panel_df["placement_pct"].to_numpy(dtype=float)
    y_clf = panel_df["is_win"].to_numpy(dtype=int)
    groups = panel_df["match_id"].to_numpy()
    w_match = (1.0 / panel_df.groupby("match_id")["t_ckpt"].transform("count")).to_numpy(dtype=float)

    gkf_res = _run_cv_suite(X, y_reg, y_clf, groups, w_match, GroupKFold(n_splits=5))
    sgkf_res = _run_cv_suite(
        X, y_reg, y_clf, groups, w_match,
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        collect_oof_details=True,
    )
    oof_arrays = sgkf_res.pop("_oof_arrays")
    ckpt_preds_df = build_checkpoint_predictions_df(panel_df, oof_arrays)

    # Temporal Out-of-Time split: Release-39.x -> Release-40.x/41.x
    tr_era = (panel_df["is_oos_era"] == 0).to_numpy()
    te_era = (panel_df["is_oos_era"] == 1).to_numpy()
    X_tr_era, X_te_era = X[tr_era], X[te_era]
    w_tr_era = w_match[tr_era]

    lgb_r_era = _make_lgb_reg().fit(X_tr_era, y_reg[tr_era], sample_weight=w_tr_era)
    xgb_r_era = _make_xgb_reg().fit(X_tr_era, y_reg[tr_era], sample_weight=w_tr_era)
    lgb_c_era = _make_lgb_clf().fit(X_tr_era, y_clf[tr_era], sample_weight=w_tr_era)
    xgb_c_era = _make_xgb_clf().fit(X_tr_era, y_clf[tr_era], sample_weight=w_tr_era)

    sc_era = StandardScaler().fit(X_tr_era)
    lin_r_era = Ridge(alpha=50.0).fit(sc_era.transform(X_tr_era), y_reg[tr_era], sample_weight=w_tr_era)
    lin_c_era = LogisticRegression(C=0.05, max_iter=500).fit(sc_era.transform(X_tr_era), y_clf[tr_era], sample_weight=w_tr_era)

    p_lgb_r_era = np.clip(lgb_r_era.predict(X_te_era), 0.0, 1.0)
    p_xgb_r_era = np.clip(xgb_r_era.predict(X_te_era), 0.0, 1.0)
    p_lin_r_era = np.clip(lin_r_era.predict(sc_era.transform(X_te_era)), 0.0, 1.0)
    p_lgb_c_era = np.clip(lgb_c_era.predict_proba(X_te_era)[:, 1], 1e-6, 1.0 - 1e-6)
    p_xgb_c_era = np.clip(xgb_c_era.predict_proba(X_te_era)[:, 1], 1e-6, 1.0 - 1e-6)
    p_lin_c_era = np.clip(lin_c_era.predict_proba(sc_era.transform(X_te_era))[:, 1], 1e-6, 1.0 - 1e-6)

    te_era_df = pd.DataFrame({
        "match_id": groups[te_era],
        "y_reg": y_reg[te_era],
        "y_clf": y_clf[te_era],
        "lgb_reg": p_lgb_r_era,
        "xgb_reg": p_xgb_r_era,
        "lin_reg": p_lin_r_era,
        "lgb_clf": p_lgb_c_era,
        "xgb_clf": p_xgb_c_era,
        "lin_clf": p_lin_c_era,
    }).groupby("match_id", as_index=False).mean()

    # Full-cohort match-weighted LightGBM models for SHAP & Partial Dependence Curves
    full_lgb_reg = _make_lgb_reg().fit(X, y_reg, sample_weight=w_match)
    full_lgb_clf = _make_lgb_clf().fit(X, y_clf, sample_weight=w_match)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exp_reg = shap.TreeExplainer(full_lgb_reg)
        shap_reg_vals = exp_reg.shap_values(X)
        if isinstance(shap_reg_vals, list):
            shap_reg_vals = shap_reg_vals[-1]

        exp_clf = shap.TreeExplainer(full_lgb_clf)
        shap_clf_vals = exp_clf.shap_values(X)
        if isinstance(shap_clf_vals, list):
            shap_clf_vals = shap_clf_vals[-1]

    shap_importance = []
    for idx, col in enumerate(ML_FEATURES_A):
        x_col = X[col].to_numpy()
        sr_col = shap_reg_vals[:, idx]
        sc_col = shap_clf_vals[:, idx]
        shap_importance.append({
            "feature": col,
            "mean_abs_shap_placement": float(np.mean(np.abs(sr_col))),
            "mean_abs_shap_win_logodds": float(np.mean(np.abs(sc_col))),
            "direction_corr_placement": _safe_corr(x_col, sr_col),
            "direction_corr_win": _safe_corr(x_col, sc_col),
        })
    shap_importance.sort(key=lambda r: r["mean_abs_shap_placement"], reverse=True)

    # Partial Dependence / Optimal Strategy Curves on Actionable Levers
    pdp_curves: dict[str, list[dict[str, float]]] = {}
    for feat in ACTIONABLE_LEVERS:
        vals = X[feat].to_numpy()
        q_grid = np.linspace(0.05, 0.95, 19)
        grid_vals = np.unique(np.quantile(vals, q_grid))
        curve_pts = []
        X_tmp = X.copy()
        for gv in grid_vals:
            X_tmp[feat] = gv
            pred_pct = float(np.average(np.clip(full_lgb_reg.predict(X_tmp), 0.0, 1.0), weights=w_match))
            pred_win = float(np.average(full_lgb_clf.predict_proba(X_tmp)[:, 1], weights=w_match))
            curve_pts.append({
                "grid_value": float(gv),
                "pred_placement_pct": pred_pct,
                "pred_equiv_rank_50": 1.0 + pred_pct * 49.0,
                "pred_win_prob": pred_win,
            })
        pdp_curves[feat] = curve_pts

    ml_summary = {
        "features": ML_FEATURES_A,
        "group_kfold_5_checkpoint": gkf_res["checkpoint"],
        "group_kfold_5_match_aggregated": gkf_res["match_aggregated"],
        "stratified_group_kfold_5": sgkf_res,
        "temporal_oot": {
            "train_era": "Release-39.x",
            "test_era": "Release-40.x/41.x",
            "train_checkpoints": int(tr_era.sum()),
            "test_checkpoints": int(te_era.sum()),
            "train_matches": int(panel_df.loc[tr_era, "match_id"].nunique()),
            "test_matches": int(panel_df.loc[te_era, "match_id"].nunique()),
            "checkpoint_level": {
                "lightgbm_reg": _eval_reg(y_reg[te_era], p_lgb_r_era, w_match[te_era]),
                "xgboost_reg": _eval_reg(y_reg[te_era], p_xgb_r_era, w_match[te_era]),
                "ridge_reg": _eval_reg(y_reg[te_era], p_lin_r_era, w_match[te_era]),
                "lightgbm_clf": _eval_clf(y_clf[te_era], p_lgb_c_era),
                "xgboost_clf": _eval_clf(y_clf[te_era], p_xgb_c_era),
                "linear_l2_clf": _eval_clf(y_clf[te_era], p_lin_c_era),
            },
            "match_aggregated": {
                "lightgbm_reg": _eval_reg(te_era_df["y_reg"].to_numpy(), te_era_df["lgb_reg"].to_numpy()),
                "xgboost_reg": _eval_reg(te_era_df["y_reg"].to_numpy(), te_era_df["xgb_reg"].to_numpy()),
                "ridge_reg": _eval_reg(te_era_df["y_reg"].to_numpy(), te_era_df["lin_reg"].to_numpy()),
                "lightgbm_clf": _eval_clf(te_era_df["y_clf"].to_numpy(), te_era_df["lgb_clf"].to_numpy()),
                "xgboost_clf": _eval_clf(te_era_df["y_clf"].to_numpy(), te_era_df["xgb_clf"].to_numpy()),
                "linear_l2_clf": _eval_clf(te_era_df["y_clf"].to_numpy(), te_era_df["lin_clf"].to_numpy()),
            },
        },
        "shap_global_importance": shap_importance,
        "pdp_optimal_strategy_curves": pdp_curves,
    }
    return ml_summary, full_lgb_reg, full_lgb_clf, ckpt_preds_df


# ---------------------------------------------------------------------------
# Design B: Match-Level Econometrics & Regularized Logit CV
# ---------------------------------------------------------------------------


DESIGN_B_FEATURES = [
    "early_zone_dist_ratio",
    "early_team_spread_m",
    "early_human_dmg_rate",
    "team_spread_median_m",
    "zone_center_share",
    "zone_edge_share",
    "in_storm_share",
    "team_first_hit_share",
    "human_dmg_rate",
    "dmg_taken_rate",
    "crit_hit_share",
    "bot_dmg_share",
    "crouch_target_share",
    "is_reload",
    "bot_share_lobby",
]


def _hosmer_lemeshow_calibration(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> dict[str, Any]:
    """Compute Hosmer-Lemeshow goodness-of-fit statistic and calibration bins."""
    df = pd.DataFrame({"y": y_true, "p": np.clip(y_prob, 1e-6, 1.0 - 1e-6)})
    df["bin"] = pd.qcut(df["p"], q=n_bins, labels=False, duplicates="drop")
    grouped = df.groupby("bin", as_index=False).agg(
        n=("y", "count"),
        obs_events=("y", "sum"),
        exp_events=("p", "sum"),
        mean_pred=("p", "mean"),
        mean_obs=("y", "mean"),
    )
    hl_stat = 0.0
    for _, r in grouped.iterrows():
        n_g = float(r["n"])
        o_g = float(r["obs_events"])
        e_g = float(r["exp_events"])
        if e_g > 0 and (n_g - e_g) > 0:
            hl_stat += ((o_g - e_g) ** 2) / (e_g * (1.0 - e_g / n_g))
    dof = max(len(grouped) - 2, 1)
    hl_pval = float(1.0 - stats.chi2.cdf(hl_stat, df=dof))
    ece = float(np.sum(grouped["n"] * np.abs(grouped["mean_obs"] - grouped["mean_pred"])) / len(df))
    return {
        "n_bins": int(len(grouped)),
        "hl_chi2": float(hl_stat),
        "hl_dof": int(dof),
        "hl_p_value": hl_pval,
        "ece": ece,
        "bins": grouped.to_dict(orient="records"),
    }


def _run_design_b_subset(df: pd.DataFrame, features: list[str], label: str) -> dict[str, Any]:
    """Run Design B OLS (HC3, VIF, BP, RESET) and Logit/Penalized Logit CV on subset."""
    X = sm.add_constant(df[features].astype(float), has_constant="add")
    y_pct = df["placement_pct"].astype(float)
    y_win = df["is_win"].astype(int)

    # 1. OLS with HC3 robust SEs
    ols_hc3 = sm.OLS(y_pct, X).fit(cov_type="HC3")

    y_sd = float(y_pct.std(ddof=0))
    std_betas = []
    for col in features:
        x_sd = float(df[col].std(ddof=0))
        b = float(ols_hc3.params[col])
        std_betas.append({
            "feature": col,
            "std_beta": b * (x_sd / y_sd) if y_sd > 0 else 0.0,
            "p_value": float(ols_hc3.pvalues[col]),
        })
    std_betas.sort(key=lambda r: abs(r["std_beta"]), reverse=True)

    # Diagnostics: VIF, Breusch-Pagan, Ramsey RESET
    vif_table = compute_vif_table(df, features)
    bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(ols_hc3.resid, X)
    reset_res = linear_reset(ols_hc3, power=3, use_f=True)

    # 2. Standard Logit (attempt unpenalized MLE; record convergence/separation gracefully)
    std_logit_info: dict[str, Any]
    try:
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always")
            logit_res = sm.Logit(y_win, X).fit(disp=False, maxiter=300)
            warn_msgs = [str(w.message) for w in w_list]
        mfx = logit_res.get_margeff(at="overall", method="dydx").summary_frame()
        std_logit_info = {
            "converged": bool(logit_res.mle_retvals.get("converged", True)),
            "warnings": warn_msgs,
            "mcfadden_pseudo_r2": float(logit_res.prsquared),
            "aic": float(logit_res.aic),
            "in_sample_auc": float(roc_auc_score(y_win, logit_res.predict(X))),
            "coefficients": _extract_sm_table(logit_res, features, odds_ratio=True),
            "ame": [
                {
                    "feature": col,
                    "ame": float(mfx.iloc[i]["dy/dx"]),
                    "se": float(mfx.iloc[i]["Std. Err."]),
                    "p_value": float(mfx.iloc[i]["Pr(>|z|)"]),
                }
                for i, col in enumerate(features)
            ],
        }
    except Exception as exc:
        std_logit_info = {"converged": False, "error": str(exc)}

    # 3. Penalized (L2) Logistic Regression with 5-Fold Stratified CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    X_raw = df[features].astype(float)

    pipe_l2 = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegressionCV(
            Cs=np.logspace(-3, 2, 20),
            cv=4,
            penalty="l2",
            scoring="neg_log_loss",
            max_iter=1000,
            random_state=RANDOM_STATE,
        )),
    ])
    oof_probs_l2 = cross_val_predict(pipe_l2, X_raw, y_win, cv=skf, method="predict_proba")[:, 1]

    # Also evaluate unregularized / weakly regularized sklearn Logit in 5-fold CV for comparison
    pipe_std = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=100.0, penalty="l2", max_iter=1000, random_state=RANDOM_STATE)),
    ])
    oof_probs_std = cross_val_predict(pipe_std, X_raw, y_win, cv=skf, method="predict_proba")[:, 1]

    # Fit full L2 model to report standardized coefficients & chosen C
    pipe_l2.fit(X_raw, y_win)
    chosen_c = float(pipe_l2.named_steps["clf"].C_[0])
    l2_coefs = [
        {
            "feature": col,
            "std_log_odds_coef": float(pipe_l2.named_steps["clf"].coef_[0][i]),
            "std_odds_ratio": float(np.exp(pipe_l2.named_steps["clf"].coef_[0][i])),
        }
        for i, col in enumerate(features)
    ]
    l2_coefs.sort(key=lambda r: abs(r["std_log_odds_coef"]), reverse=True)

    hl_cal_l2 = _hosmer_lemeshow_calibration(y_win.to_numpy(), oof_probs_l2, n_bins=5)
    fpr_l2, tpr_l2, _ = roc_curve(y_win.to_numpy(), oof_probs_l2)

    return {
        "subset": label,
        "n_matches": int(len(df)),
        "n_wins": int(y_win.sum()),
        "features": features,
        "ols_hc3": {
            "r2": float(ols_hc3.rsquared),
            "adj_r2": float(ols_hc3.rsquared_adj),
            "rmse": float(np.sqrt(ols_hc3.mse_resid)),
            "f_stat": float(ols_hc3.fvalue) if ols_hc3.fvalue is not None else None,
            "f_pvalue": float(ols_hc3.f_pvalue) if ols_hc3.f_pvalue is not None else None,
            "coefficients": _extract_sm_table(ols_hc3, features),
            "standardized_betas": std_betas,
            "diagnostics": {
                "vif": vif_table,
                "breusch_pagan_lm_stat": float(bp_lm),
                "breusch_pagan_lm_p": float(bp_lm_p),
                "breusch_pagan_f_stat": float(bp_f),
                "breusch_pagan_f_p": float(bp_f_p),
                "ramsey_reset_f_stat": float(reset_res.fvalue),
                "ramsey_reset_p": float(reset_res.pvalue),
            },
        },
        "standard_logit": std_logit_info,
        "penalized_logit_5fold_cv": {
            "chosen_C_full": chosen_c,
            "cv_metrics_l2": _eval_clf(y_win.to_numpy(), oof_probs_l2),
            "cv_metrics_weak_reg": _eval_clf(y_win.to_numpy(), oof_probs_std),
            "roc_curve_l2_oof": {
                "fpr": [float(v) for v in fpr_l2],
                "tpr": [float(v) for v in tpr_l2],
            },
            "calibration_l2_oof": hl_cal_l2,
            "standardized_coefficients": l2_coefs,
        },
    }


def run_design_b(match_df: pd.DataFrame) -> dict[str, Any]:
    """Run Design B full cohort (N=94) and Non-Reload robustness check (N=74)."""
    full_res = _run_design_b_subset(match_df, DESIGN_B_FEATURES, "Full Zero Build BR Cohort (N=94)")
    non_reload_df = match_df[match_df["is_reload"] == 0].copy().reset_index(drop=True)
    non_reload_feats = [f for f in DESIGN_B_FEATURES if f != "is_reload"]
    nr_res = _run_design_b_subset(non_reload_df, non_reload_feats, "Non-Reload Zero Build BR (N=74)")
    return {
        "full_cohort": full_res,
        "non_reload_robustness": nr_res,
    }


# ---------------------------------------------------------------------------
# Counterfactual Strategy Simulation & Phase Profiles
# ---------------------------------------------------------------------------


def run_counterfactual_and_phase_analysis(
    panel_df: pd.DataFrame,
    match_df: pd.DataFrame,
    full_lgb_reg: lgb.LGBMRegressor,
    full_lgb_clf: lgb.LGBMClassifier,
    pdp_curves: dict[str, list[dict[str, float]]],
) -> dict[str, Any]:
    """Quantify counterfactual lever shifts (Panel ML + Match-Level) and early/mid/endgame profiles."""
    X = panel_df[ML_FEATURES_A].astype(float)
    w_match = (1.0 / panel_df.groupby("match_id")["t_ckpt"].transform("count")).to_numpy(dtype=float)

    # 1. Design A Panel ML Counterfactuals (match-weighted marginal averages)
    lever_directions = {
        "zone_dist_ratio": ("q75_to_q25", "Closer to safe zone center"),
        "team_spread_m": ("q75_to_q25", "Tighter squad cohesion"),
        "first_hit_share_to_t": ("q25_to_q75", "Higher first-hit initiation"),
        "in_storm_share_to_t": ("q75_to_q10", "Minimal storm exposure"),
        "total_hp_t": ("q25_to_q75", "Maintaining full shields/HP"),
        "bot_dmg_share_to_t": ("q75_to_q25", "Lower bot-damage dilution"),
    }

    counterfactuals = []
    for feat, (mode, label) in lever_directions.items():
        vals = X[feat].to_numpy()
        p10, p25, _, p75 = np.quantile(vals, [0.10, 0.25, 0.50, 0.75])
        if mode == "q75_to_q25":
            subopt_val, opt_val = float(p75), float(p25)
        elif mode == "q25_to_q75":
            subopt_val, opt_val = float(p25), float(p75)
        else:
            subopt_val, opt_val = float(p75), float(p10)

        curve = pdp_curves[feat]
        best_pt = max(curve, key=lambda c: c["pred_win_prob"])

        X_sub = X.copy()
        X_sub[feat] = subopt_val
        X_opt = X.copy()
        X_opt[feat] = opt_val

        pct_sub = float(np.average(np.clip(full_lgb_reg.predict(X_sub), 0.0, 1.0), weights=w_match))
        pct_opt = float(np.average(np.clip(full_lgb_reg.predict(X_opt), 0.0, 1.0), weights=w_match))
        win_sub = float(np.average(full_lgb_clf.predict_proba(X_sub)[:, 1], weights=w_match))
        win_opt = float(np.average(full_lgb_clf.predict_proba(X_opt)[:, 1], weights=w_match))

        delta_pct_pts = (pct_opt - pct_sub) * 100.0
        delta_ranks_50 = (pct_opt - pct_sub) * 49.0
        delta_win_pp = (win_opt - win_sub) * 100.0

        counterfactuals.append({
            "lever": feat,
            "strategy_description": label,
            "suboptimal_value": subopt_val,
            "optimal_band_value": opt_val,
            "pdp_win_optimal_value": float(best_pt["grid_value"]),
            "subopt_pred_placement_pct": pct_sub,
            "opt_pred_placement_pct": pct_opt,
            "delta_placement_pct_pts": delta_pct_pts,
            "delta_equiv_50team_ranks": delta_ranks_50,
            "subopt_pred_win_prob": win_sub,
            "opt_pred_win_prob": win_opt,
            "delta_win_prob_pp": delta_win_pp,
        })

    # 2. Design B Match-Level Strategic Counterfactuals (from HC3 OLS & L2 Logit on N=94)
    X_b = match_df[DESIGN_B_FEATURES].astype(float)
    y_b_pct = match_df["placement_pct"].astype(float)
    y_b_win = match_df["is_win"].astype(int)
    ols_b = sm.OLS(y_b_pct, sm.add_constant(X_b, has_constant="add")).fit(cov_type="HC3")
    pipe_b = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegressionCV(
            Cs=np.logspace(-3, 2, 20), cv=4, penalty="l2",
            scoring="neg_log_loss", max_iter=1000, random_state=RANDOM_STATE,
        )),
    ]).fit(X_b, y_b_win)

    match_levers = {
        "team_first_hit_share": ("q25_to_q75", "First-hit initiation share in HvH fights"),
        "dmg_taken_rate": ("q75_to_q25", "Reducing incoming damage taken / min"),
        "team_spread_median_m": ("q75_to_q25", "Tighter median squad distance (cohesion)"),
        "zone_edge_share": ("q25_to_q75", "Edge/pinwheel zone positioning (0.6 <= d/R <= 1.0)"),
        "human_dmg_rate": ("q25_to_q75", "Higher Human->Human damage output / min"),
        "crit_hit_share": ("q25_to_q75", "Higher headshot / critical hit precision"),
        "bot_dmg_share": ("q75_to_q25", "Focusing combat away from bot-damage dilution"),
    }
    match_counterfactuals = []
    for feat, (mode, label) in match_levers.items():
        vals = X_b[feat].to_numpy()
        p25, p75 = np.quantile(vals, [0.25, 0.75])
        subopt_val, opt_val = (float(p75), float(p25)) if mode == "q75_to_q25" else (float(p25), float(p75))

        Xb_sub = X_b.copy()
        Xb_sub[feat] = subopt_val
        Xb_opt = X_b.copy()
        Xb_opt[feat] = opt_val

        pct_sub = float(np.mean(np.clip(ols_b.predict(sm.add_constant(Xb_sub, has_constant="add")), 0.0, 1.0)))
        pct_opt = float(np.mean(np.clip(ols_b.predict(sm.add_constant(Xb_opt, has_constant="add")), 0.0, 1.0)))
        win_sub = float(np.mean(pipe_b.predict_proba(Xb_sub)[:, 1]))
        win_opt = float(np.mean(pipe_b.predict_proba(Xb_opt)[:, 1]))

        match_counterfactuals.append({
            "lever": feat,
            "strategy_description": label,
            "suboptimal_value": subopt_val,
            "optimal_band_value": opt_val,
            "subopt_pred_placement_pct": pct_sub,
            "opt_pred_placement_pct": pct_opt,
            "delta_placement_pct_pts": (pct_opt - pct_sub) * 100.0,
            "delta_equiv_50team_ranks": (pct_opt - pct_sub) * 49.0,
            "subopt_pred_win_prob": win_sub,
            "opt_pred_win_prob": win_opt,
            "delta_win_prob_pp": (win_opt - win_sub) * 100.0,
        })

    # Empirical Early / Mid / Endgame profiles: Winning (#1) vs Non-Winning (>1)
    # Use relative match phase so Reload (short) and Standard BR (long) map cleanly:
    #   Early: t_post_land_s <= (90 if is_reload else 180)
    #   Endgame: (storm_phase_idx >= 3) OR (is_reload==1 & t_post_land_s > 180) OR (is_reload==0 & t_post_land_s > 600)
    #   Mid: Everything in between
    is_r = panel_df["is_reload"] == 1
    tpl = panel_df["t_post_land_s"]
    early_mask = np.where(is_r, tpl <= 90.0, tpl <= 180.0)
    end_mask = (~early_mask) & (
        (panel_df["storm_phase_idx"] >= 3)
        | np.where(is_r, tpl > 180.0, tpl > 600.0)
    )
    phase_labels = np.where(early_mask, "Early", np.where(end_mask, "Endgame", "Midgame"))

    p_tmp = panel_df.copy()
    p_tmp["game_phase"] = phase_labels

    profile_metrics = [
        "zone_dist_ratio",
        "dist_to_zone_edge_m",
        "is_outside_next_zone",
        "in_storm_share_to_t",
        "team_spread_m",
        "teammates_active_share",
        "speed_30s_ms",
        "total_hp_t",
        "human_dmg_dealt_rate_to_t",
        "dmg_taken_rate_to_t",
        "first_hit_share_to_t",
        "fight_win_rate_to_t",
        "bot_dmg_share_to_t",
    ]

    phase_profiles: dict[str, list[dict[str, Any]]] = {}
    for phase in ["Early", "Midgame", "Endgame"]:
        sub = p_tmp[p_tmp["game_phase"] == phase]
        win_sub_df = sub[sub["is_win"] == 1]
        los_sub_df = sub[sub["is_win"] == 0]
        rows = []
        for col in profile_metrics:
            w_vals = win_sub_df[col].dropna().to_numpy()
            l_vals = los_sub_df[col].dropna().to_numpy()
            if len(w_vals) >= 3 and len(l_vals) >= 3:
                _, pval = stats.mannwhitneyu(w_vals, l_vals, alternative="two-sided")
            else:
                pval = np.nan
            rows.append({
                "metric": col,
                "n_win_ckpts": int(len(w_vals)),
                "n_nonwin_ckpts": int(len(l_vals)),
                "win_mean": float(np.mean(w_vals)) if len(w_vals) else None,
                "win_median": float(np.median(w_vals)) if len(w_vals) else None,
                "nonwin_mean": float(np.mean(l_vals)) if len(l_vals) else None,
                "nonwin_median": float(np.median(l_vals)) if len(l_vals) else None,
                "mann_whitney_p": float(pval) if not np.isnan(pval) else None,
            })
        phase_profiles[phase] = rows

    return {
        "counterfactual_simulations": counterfactuals,
        "match_level_counterfactuals": match_counterfactuals,
        "phase_profiles_win_vs_nonwin": phase_profiles,
    }


# ---------------------------------------------------------------------------
# Main Pipeline Execution
# ---------------------------------------------------------------------------


def run_pipeline(db_path: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = load_cohort_tables(db_path)
    panel_df, match_df = build_datasets(tables)

    # Save Parquet outputs
    panel_path = out_dir / "panel_checkpoints.parquet"
    match_path = out_dir / "match_features.parquet"
    panel_df.to_parquet(panel_path, index=False, compression="zstd")
    match_df.to_parquet(match_path, index=False, compression="zstd")

    # Run Design A & B modeling suites
    design_a_econ = run_design_a_econometrics(panel_df)
    design_a_ml, full_lgb_reg, full_lgb_clf, ckpt_preds_df = run_design_a_ml(panel_df)
    ckpt_preds_path = out_dir / "checkpoint_predictions.parquet"
    ckpt_preds_df.to_parquet(ckpt_preds_path, index=False, compression="zstd")
    design_b = run_design_b(match_df)
    strategy = run_counterfactual_and_phase_analysis(
        panel_df,
        match_df,
        full_lgb_reg,
        full_lgb_clf,
        design_a_ml["pdp_optimal_strategy_curves"],
    )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_db": str(db_path),
        "cohort_summary": {
            "n_matches": int(len(match_df)),
            "n_non_reload": int((match_df["is_reload"] == 0).sum()),
            "n_reload": int((match_df["is_reload"] == 1).sum()),
            "n_wins": int(match_df["is_win"].sum()),
            "win_rate": float(match_df["is_win"].mean()),
            "n_panel_checkpoints": int(len(panel_df)),
            "mean_checkpoints_per_match": float(len(panel_df) / len(match_df)),
            "era_counts": match_df["era_label"].value_counts().to_dict(),
            "squad_size_counts": match_df["squad_size"].value_counts().to_dict(),
        },
        "design_a_econometrics": design_a_econ,
        "design_a_ml": design_a_ml,
        "design_b": design_b,
        "strategy_and_counterfactuals": strategy,
    }

    summary_path = out_dir / "modeling_summary.json"
    summary_path.write_text(
        json.dumps(_to_serializable(summary), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fortnite Zero Build BR Placement & Win Modeling Pipeline")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Path to fortnite.duckdb")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for models")
    args = parser.parse_args()

    summary = run_pipeline(args.db, args.out_dir)
    c = summary["cohort_summary"]
    da_e = summary["design_a_econometrics"]
    da_ml = summary["design_a_ml"]
    db_full = summary["design_b"]["full_cohort"]

    print(f"Cohort: {c['n_matches']} matches ({c['n_non_reload']} Non-Reload, {c['n_reload']} Reload), "
          f"Wins={c['n_wins']}/{c['n_matches']} ({c['win_rate']:.1%}), "
          f"Panel checkpoints={c['n_panel_checkpoints']}")
    print(f"Design A OLS R2={da_e['ols_placement_pct']['r2']:.4f}, "
          f"Logit Pseudo-R2={da_e['logit_is_win']['mcfadden_pseudo_r2']:.4f}, "
          f"Max VIF={max(r['vif'] for r in da_e['vif']):.2f}")
    gkf_c = da_ml["group_kfold_5_checkpoint"]
    gkf_m = da_ml["group_kfold_5_match_aggregated"]
    oot_m = da_ml["temporal_oot"]["match_aggregated"]
    print(f"Design A GroupKFold Ckpt: LGB R2={gkf_c['lightgbm_reg']['r2']:.3f} RMSE={gkf_c['lightgbm_reg']['rmse']:.3f} | "
          f"LGB AUC={gkf_c['lightgbm_clf']['roc_auc']:.3f} Brier={gkf_c['lightgbm_clf']['brier_score']:.3f}")
    print(f"Design A GroupKFold Match-Agg: LGB R2={gkf_m['lightgbm_reg']['r2']:.3f} | LGB AUC={gkf_m['lightgbm_clf']['roc_auc']:.3f}")
    print(f"Design A Temporal OOT Match-Agg: LGB AUC={oot_m['lightgbm_clf']['roc_auc']:.3f} | XGB AUC={oot_m['xgboost_clf']['roc_auc']:.3f}")
    print(f"Design B (N=94) OLS R2={db_full['ols_hc3']['r2']:.3f}, "
          f"L2 Logit 5-Fold AUC={db_full['penalized_logit_5fold_cv']['cv_metrics_l2']['roc_auc']:.3f}, "
          f"Brier={db_full['penalized_logit_5fold_cv']['cv_metrics_l2']['brier_score']:.3f}")


if __name__ == "__main__":
    main()
