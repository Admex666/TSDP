#!/usr/bin/env python3
"""Batch replay ETL: invoke FortniteReplayExporter in isolated subprocesses,
enforce PyArrow schemas across all 13 tables, write ZSTD Parquet files,
and materialize data/fortnite.duckdb.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DEMOS_DIR = Path(r"C:\Users\Adam\AppData\Local\FortniteGame\Saved\Demos")
DEFAULT_OUT_DIR = REPO_ROOT / "data"
DEFAULT_EXPORTER_EXE = (
    REPO_ROOT
    / "src"
    / "dotnet"
    / "FortniteReplayExporter"
    / "bin"
    / "Release"
    / "net10.0"
    / "FortniteReplayExporter.exe"
)

# ---------------------------------------------------------------------------
# Canonical PyArrow Schemas (strictly matching knowledge/facts/data_schema.md)
# ---------------------------------------------------------------------------

SCHEMAS: dict[str, pa.Schema] = {
    "matches": pa.schema([
        ("match_id", pa.string()),
        ("file_name", pa.string()),
        ("file_size_bytes", pa.int64()),
        ("recorded_at_utc", pa.string()),
        ("match_started_utc", pa.string()),
        ("fortnite_version", pa.string()),
        ("playlist", pa.string()),
        ("is_zero_build", pa.bool_()),
        ("team_size", pa.int32()),
        ("is_tournament", pa.bool_()),
        ("tournament_code", pa.string()),
        ("tournament_round", pa.string()),
        ("map_name", pa.string()),
        ("is_server_replay", pa.bool_()),
        ("game_session_id", pa.string()),
        ("length_ms", pa.int64()),
        ("length_sec", pa.float64()),
        ("match_start_time", pa.float64()),
        ("match_end_time", pa.float64()),
        ("max_players", pa.int32()),
        ("total_teams_data", pa.int32()),
        ("total_players_data", pa.int32()),
        ("human_count", pa.int32()),
        ("bot_count", pa.int32()),
        ("winning_team", pa.int32()),
        ("winning_player_ids_json", pa.string()),
        ("active_modifiers_json", pa.string()),
        ("owner_player_uid", pa.string()),
        ("owner_name", pa.string()),
        ("owner_team_index", pa.int32()),
        ("owner_placement", pa.int32()),
        ("owner_kills", pa.int32()),
        ("owner_team_kills", pa.int32()),
        ("owner_epic_accuracy", pa.float64()),
        ("owner_epic_dmg_to_players", pa.int64()),
        ("owner_epic_dmg_taken", pa.int64()),
        ("owner_epic_dmg_to_structures", pa.int64()),
        ("owner_epic_assists", pa.int32()),
        ("owner_epic_revives", pa.int32()),
        ("owner_epic_materials_gathered", pa.int64()),
        ("owner_epic_materials_used", pa.int64()),
        ("owner_epic_total_traveled", pa.int64()),
        ("storm_phase_count", pa.int32()),
        ("fight_count", pa.int32()),
        ("position_sample_count", pa.int32()),
        ("parse_time_ms", pa.float64()),
    ]),
    "players": pa.schema([
        ("match_id", pa.string()),
        ("player_uid", pa.string()),
        ("actor_id", pa.int32()),
        ("channel", pa.int32()),
        ("epic_id", pa.string()),
        ("bot_id", pa.string()),
        ("name", pa.string()),
        ("is_bot", pa.bool_()),
        ("is_replay_owner", pa.bool_()),
        ("team_index", pa.int32()),
        ("placement", pa.int32()),
        ("kills", pa.int32()),
        ("team_kills", pa.int32()),
        ("knocks", pa.int32()),
        ("eliminations", pa.int32()),
        ("eliminations_before_death", pa.int32()),
        ("unique_eliminations", pa.int32()),
        ("assists", pa.int32()),
        ("deaths", pa.int32()),
        ("is_eliminated", pa.bool_()),
        ("death_time", pa.float64()),
        ("time_alive", pa.float64()),
        ("death_cause", pa.int32()),
        ("death_circumstance", pa.int32()),
        ("death_x", pa.float64()),
        ("death_y", pa.float64()),
        ("death_z", pa.float64()),
        ("death_tags_json", pa.string()),
        ("platform", pa.string()),
        ("level", pa.int32()),
        ("is_party_leader", pa.bool_()),
        ("has_thanked_bus_driver", pa.bool_()),
        ("disconnected", pa.bool_()),
        ("reboot_counter", pa.int32()),
        ("max_health", pa.float64()),
        ("max_shield", pa.float64()),
        ("final_health", pa.float64()),
        ("final_shield", pa.float64()),
        ("min_health", pa.float64()),
        ("health_lost", pa.float64()),
        ("health_healed", pa.float64()),
        ("shield_healed", pa.float64()),
        ("damage_dealt", pa.float64()),
        ("projectile_damage_dealt", pa.float64()),
        ("damage_dealt_without_overkill", pa.float64()),
        ("overkill_damage", pa.float64()),
        ("damage_dealt_to_structures", pa.float64()),
        ("damage_dealt_to_downed", pa.float64()),
        ("damage_taken", pa.float64()),
        ("projectile_damage_taken", pa.float64()),
        ("hits_dealt", pa.int32()),
        ("critical_hits", pa.int32()),
        ("shield_hits", pa.int32()),
        ("fatal_hits", pa.int32()),
        ("hits_taken", pa.int32()),
        ("shots_fired", pa.int32()),
        ("accuracy_hits", pa.int32()),
        ("accuracy", pa.float64()),
        ("epic_accuracy", pa.float64()),
        ("fights_won", pa.int32()),
        ("fights_lost", pa.int32()),
        ("avg_time_to_knock", pa.float64()),
        ("fastest_time_to_knock", pa.float64()),
        ("avg_time_to_kill", pa.float64()),
        ("fastest_time_to_kill", pa.float64()),
        ("distance_traveled_parser_m", pa.float64()),
        ("distance_traveled_2d_m", pa.float64()),
        ("position_samples", pa.int32()),
        ("time_in_air", pa.float64()),
        ("time_in_storm", pa.float64()),
        ("storm_damage_taken", pa.float64()),
        ("fall_damage_taken", pa.float64()),
        ("died_to_fall_damage", pa.bool_()),
        ("revived_others", pa.int32()),
        ("got_revived", pa.int32()),
        ("rebooted_others", pa.int32()),
        ("got_rebooted", pa.int32()),
        ("builds_count", pa.int32()),
        ("materials_used", pa.int32()),
        ("materials_gathered", pa.int32()),
        ("edits_count", pa.int32()),
        ("builds_edited", pa.int32()),
        ("builds_edited_ok", pa.int32()),
        ("edit_accuracy", pa.float64()),
        ("avg_edit_time", pa.float64()),
    ]),
    "positions": pa.schema([
        ("match_id", pa.string()),
        ("player_uid", pa.string()),
        ("is_bot", pa.bool_()),
        ("is_replay_owner", pa.bool_()),
        ("team_index", pa.int32()),
        ("t", pa.float64()),
        ("x", pa.float64()),
        ("y", pa.float64()),
        ("z", pa.float64()),
        ("vx", pa.float64()),
        ("vy", pa.float64()),
        ("vz", pa.float64()),
        ("pitch", pa.float64()),
        ("yaw", pa.float64()),
        ("speed_ms", pa.float64()),
        ("flags_raw", pa.int32()),
        ("flags_str", pa.string()),
        ("is_skydiving", pa.bool_()),
        ("is_gliding", pa.bool_()),
        ("is_sprinting", pa.bool_()),
        ("is_crouched", pa.bool_()),
        ("is_targeting", pa.bool_()),
        ("is_jumping", pa.bool_()),
        ("is_in_storm", pa.bool_()),
        ("is_downed", pa.bool_()),
        ("is_slope_sliding", pa.bool_()),
    ]),
    "storm_phases": pa.schema([
        ("match_id", pa.string()),
        ("phase_index", pa.int32()),
        ("start_t", pa.float64()),
        ("end_t", pa.float64()),
        ("duration_s", pa.float64()),
        ("from_x", pa.float64()),
        ("from_y", pa.float64()),
        ("from_z", pa.float64()),
        ("from_radius", pa.float64()),
        ("to_x", pa.float64()),
        ("to_y", pa.float64()),
        ("to_z", pa.float64()),
        ("to_radius", pa.float64()),
    ]),
    "fights": pa.schema([
        ("match_id", pa.string()),
        ("player_uid", pa.string()),
        ("player_name", pa.string()),
        ("player_is_bot", pa.bool_()),
        ("opponent_uid", pa.string()),
        ("opponent_name", pa.string()),
        ("opponent_is_bot", pa.bool_()),
        ("start_t", pa.float64()),
        ("end_t", pa.float64()),
        ("duration_s", pa.float64()),
        ("is_endgame", pa.bool_()),
        ("first_hit_dealt_t", pa.float64()),
        ("damage_dealt", pa.float64()),
        ("damage_taken", pa.float64()),
        ("hits_dealt", pa.int32()),
        ("hits_taken", pa.int32()),
        ("knocked_opponent", pa.bool_()),
        ("eliminated_opponent", pa.bool_()),
        ("was_knocked", pa.bool_()),
        ("was_eliminated", pa.bool_()),
        ("outcome", pa.string()),
        ("time_to_knock", pa.float64()),
        ("time_to_kill", pa.float64()),
    ]),
    "damage_events": pa.schema([
        ("match_id", pa.string()),
        ("t", pa.float64()),
        ("attacker_uid", pa.string()),
        ("attacker_name", pa.string()),
        ("attacker_is_bot", pa.bool_()),
        ("victim_uid", pa.string()),
        ("victim_name", pa.string()),
        ("victim_is_bot", pa.bool_()),
        ("amount", pa.float64()),
        ("overkill", pa.float64()),
        ("amount_without_overkill", pa.float64()),
        ("is_critical", pa.bool_()),
        ("is_shield", pa.bool_()),
        ("is_fatal", pa.bool_()),
        ("weapon_class", pa.string()),
        ("weapon_item", pa.string()),
        ("weapon_rarity", pa.string()),
        ("is_projectile_hit", pa.bool_()),
        ("seconds_since_weapon_change", pa.float64()),
        ("victim_was_downed", pa.bool_()),
        ("is_during_knock_protection", pa.bool_()),
        ("seconds_since_victim_knocked", pa.float64()),
        ("is_team_damage", pa.bool_()),
        ("is_self_damage", pa.bool_()),
        ("is_pre_match", pa.bool_()),
    ]),
    "weapon_stats": pa.schema([
        ("match_id", pa.string()),
        ("player_uid", pa.string()),
        ("is_bot", pa.bool_()),
        ("weapon_class", pa.string()),
        ("weapon_item", pa.string()),
        ("weapon_rarity", pa.string()),
        ("shots_fired", pa.int32()),
        ("hits", pa.int32()),
        ("accuracy", pa.float64()),
    ]),
    "killfeed": pa.schema([
        ("match_id", pa.string()),
        ("t", pa.float64()),
        ("victim_uid", pa.string()),
        ("victim_name", pa.string()),
        ("victim_is_bot", pa.bool_()),
        ("killer_uid", pa.string()),
        ("killer_name", pa.string()),
        ("killer_is_bot", pa.bool_()),
        ("distance_m", pa.float64()),
        ("death_cause", pa.int32()),
        ("death_circumstance", pa.int32()),
        ("is_downed", pa.bool_()),
        ("is_revived", pa.bool_()),
        ("x", pa.float64()),
        ("y", pa.float64()),
        ("z", pa.float64()),
        ("death_tags_json", pa.string()),
    ]),
    "health_timeline": pa.schema([
        ("match_id", pa.string()),
        ("player_uid", pa.string()),
        ("t", pa.float64()),
        ("health", pa.float64()),
        ("shield", pa.float64()),
        ("total_hp", pa.float64()),
    ]),
    "builds": pa.schema([
        ("match_id", pa.string()),
        ("player_uid", pa.string()),
        ("t", pa.float64()),
        ("material", pa.string()),
        ("piece", pa.string()),
        ("x", pa.float64()),
        ("y", pa.float64()),
        ("z", pa.float64()),
    ]),
    "edits": pa.schema([
        ("match_id", pa.string()),
        ("player_uid", pa.string()),
        ("t", pa.float64()),
        ("duration_s", pa.float64()),
        ("successful", pa.bool_()),
    ]),
    "map_objects": pa.schema([
        ("match_id", pa.string()),
        ("t", pa.float64()),
        ("actor_guid", pa.int64()),
        ("archetype", pa.string()),
        ("category", pa.string()),
        ("x", pa.float64()),
        ("y", pa.float64()),
        ("z", pa.float64()),
        ("yaw", pa.float64()),
    ]),
    "ingest_manifest": pa.schema([
        ("match_id", pa.string()),
        ("file_name", pa.string()),
        ("file_path", pa.string()),
        ("file_size_bytes", pa.int64()),
        ("file_mtime_utc", pa.string()),
        ("status", pa.string()),
        ("parse_time_ms", pa.float64()),
        ("error_message", pa.string()),
        ("exported_at_utc", pa.string()),
    ]),
}


@dataclass(frozen=True)
class ReplayTaskResult:
    match_id: str
    replay_path: Path
    cache_json_path: Path
    file_size_bytes: int
    file_mtime_utc: str
    status: str
    parse_time_ms: float | None
    error_message: str | None
    exported_at_utc: str
    from_cache: bool


def _finite(val: Any, default: float | None = None) -> float | None:
    """Return finite float or default if None/NaN/Inf."""
    if val is None:
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _finite0(val: Any) -> float:
    return _finite(val, 0.0) or 0.0


def _int_or_none(val: Any) -> int | None:
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _categorize_map_object(archetype: str) -> str:
    low = archetype.lower()
    if "aircraft" in low or "bus" in low:
        return "Aircraft"
    if "valet" in low or "vehicle" in low:
        return "Vehicle"
    if "supply" in low or "caval" in low or "airdrop" in low:
        return "SupplyDrop"
    if "vending" in low:
        return "VendingMachine"
    if "chest" in low:
        return "Chest"
    if "reboot" in low or "van" in low:
        return "RebootVan"
    if "llama" in low:
        return "Llama"
    if "boss" in low or "vault" in low or "bunker" in low:
        return "BossVault"
    return "Other"


def _base_player_uid(actor: dict[str, Any]) -> str:
    epic_id = actor.get("EpicId")
    if epic_id:
        return str(epic_id)
    bot_id = actor.get("BotId")
    if bot_id:
        return f"bot_{bot_id}"
    return f"actor_{actor.get('Id')}_ch_{actor.get('Channel')}"


def _actor_richness_key(actor: dict[str, Any]) -> tuple[Any, ...]:
    return (
        1 if actor.get("IsReplayOwner") else 0,
        len(actor.get("Movement") or []),
        _finite0(actor.get("DamageDealt")) + _finite0(actor.get("DamageTaken")),
        _int_or_none(actor.get("Eliminations")) or 0,
        1 if actor.get("Placement") is not None else 0,
        1 if actor.get("Name") else 0,
    )


def _is_phantom_actor(actor: dict[str, Any]) -> bool:
    return (
        not actor.get("IsReplayOwner")
        and len(actor.get("Movement") or []) == 0
        and _finite0(actor.get("DamageDealt")) == 0.0
        and _finite0(actor.get("DamageTaken")) == 0.0
        and (_int_or_none(actor.get("ShotsFired")) or 0) == 0
        and (_int_or_none(actor.get("Eliminations")) or 0) == 0
        and (_int_or_none(actor.get("Deaths")) or 0) == 0
        and len(actor.get("Builds") or []) == 0
        and len(actor.get("Edits") or []) == 0
        and actor.get("Placement") is None
    )


def _deduplicate_actors(
    raw_actors: list[dict[str, Any]],
) -> tuple[list[tuple[str, dict[str, Any]]], dict[int, str], dict[int, str]]:
    """Assign guaranteed-unique player_uid per actor and build lookup maps."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for actor in raw_actors:
        grouped[_base_player_uid(actor)].append(actor)

    resolved: list[tuple[str, dict[str, Any]]] = []
    by_actor_id: dict[int, str] = {}
    by_channel: dict[int, str] = {}

    for base_uid, group in grouped.items():
        if len(group) == 1:
            items = [(base_uid, group[0])]
        else:
            sorted_group = sorted(group, key=_actor_richness_key, reverse=True)
            items = [(base_uid, sorted_group[0])]
            for idx, extra in enumerate(sorted_group[1:], start=1):
                if _is_phantom_actor(extra):
                    continue
                items.append((f"{base_uid}_ch{extra.get('Channel')}_{idx}", extra))

        for uid, actor in items:
            resolved.append((uid, actor))
            aid = _int_or_none(actor.get("Id"))
            if aid is not None and aid not in by_actor_id:
                by_actor_id[aid] = uid
            ch = _int_or_none(actor.get("Channel"))
            if ch is not None and ch not in by_channel:
                by_channel[ch] = uid

    return resolved, by_actor_id, by_channel


def _resolve_ref_uid(
    ref: dict[str, Any] | None,
    by_actor_id: dict[int, str],
    by_channel: dict[int, str],
) -> str | None:
    if not ref:
        return None
    aid = _int_or_none(ref.get("Id"))
    if aid is not None and aid in by_actor_id:
        return by_actor_id[aid]
    ch = _int_or_none(ref.get("Channel"))
    if ch is not None and ch in by_channel:
        return by_channel[ch]
    return _base_player_uid(ref)


def _load_previous_manifest(manifest_path: Path) -> dict[str, dict[str, Any]]:
    if not manifest_path.is_file():
        return {}
    try:
        table = pq.read_table(manifest_path)
        return {row["match_id"]: row for row in table.to_pylist()}
    except Exception:
        return {}


def _run_one_replay(
    replay_path: Path,
    cache_json_path: Path,
    exporter_exe: Path,
    timeout_sec: int,
    prev_entry: dict[str, Any] | None,
    force: bool,
    run_ts_utc: str,
) -> ReplayTaskResult:
    match_id = replay_path.stem
    stat = replay_path.stat()
    file_size = stat.st_size
    mtime_utc = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()

    if (
        not force
        and prev_entry is not None
        and prev_entry.get("status") == "ok"
        and prev_entry.get("file_size_bytes") == file_size
        and prev_entry.get("file_mtime_utc") == mtime_utc
        and cache_json_path.is_file()
        and cache_json_path.stat().st_size > 0
    ):
        return ReplayTaskResult(
            match_id=match_id,
            replay_path=replay_path,
            cache_json_path=cache_json_path,
            file_size_bytes=file_size,
            file_mtime_utc=mtime_utc,
            status="ok",
            parse_time_ms=_finite(prev_entry.get("parse_time_ms")),
            error_message=None,
            exported_at_utc=str(prev_entry.get("exported_at_utc") or run_ts_utc),
            from_cache=True,
        )

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [str(exporter_exe), str(replay_path), str(cache_json_path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            encoding="utf-8",
            errors="replace",
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"Exit code {proc.returncode}").strip()
            return ReplayTaskResult(
                match_id=match_id,
                replay_path=replay_path,
                cache_json_path=cache_json_path,
                file_size_bytes=file_size,
                file_mtime_utc=mtime_utc,
                status="error",
                parse_time_ms=elapsed_ms,
                error_message=err[:1000],
                exported_at_utc=run_ts_utc,
                from_cache=False,
            )

        with cache_json_path.open("r", encoding="utf-8") as fh:
            meta_check = json.load(fh)
        parse_ms = _finite((meta_check.get("ParseInfo") or {}).get("ParseTimeMs"), elapsed_ms)

        return ReplayTaskResult(
            match_id=match_id,
            replay_path=replay_path,
            cache_json_path=cache_json_path,
            file_size_bytes=file_size,
            file_mtime_utc=mtime_utc,
            status="ok",
            parse_time_ms=parse_ms,
            error_message=None,
            exported_at_utc=run_ts_utc,
            from_cache=False,
        )
    except subprocess.TimeoutExpired:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        tmp_path = Path(str(cache_json_path) + ".tmp")
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return ReplayTaskResult(
            match_id=match_id,
            replay_path=replay_path,
            cache_json_path=cache_json_path,
            file_size_bytes=file_size,
            file_mtime_utc=mtime_utc,
            status="timeout",
            parse_time_ms=elapsed_ms,
            error_message=f"Exporter subprocess timed out after {timeout_sec}s",
            exported_at_utc=run_ts_utc,
            from_cache=False,
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return ReplayTaskResult(
            match_id=match_id,
            replay_path=replay_path,
            cache_json_path=cache_json_path,
            file_size_bytes=file_size,
            file_mtime_utc=mtime_utc,
            status="error",
            parse_time_ms=elapsed_ms,
            error_message=f"{type(exc).__name__}: {exc}"[:1000],
            exported_at_utc=run_ts_utc,
            from_cache=False,
        )


def _ingest_match_json(
    task: ReplayTaskResult,
    tables: dict[str, list[dict[str, Any]]],
) -> None:
    """Transform one match JSON into rows appended directly into table buffers."""
    with task.cache_json_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    match_id = task.match_id
    meta = raw.get("Metadata") or {}
    match = raw.get("Match") or {}
    parse_info = raw.get("ParseInfo") or {}
    epic_stats = match.get("EpicStats") or {}
    raw_humans = raw.get("Players") or []
    raw_bots = raw.get("Bots") or []

    resolved_actors, by_actor_id, by_channel = _deduplicate_actors(raw_humans + raw_bots)
    actor_uid_set = {uid for uid, _ in resolved_actors}

    owner_uid: str | None = None
    owner_actor: dict[str, Any] | None = None
    for uid, actor in resolved_actors:
        if actor.get("IsReplayOwner"):
            owner_uid = uid
            owner_actor = actor
            break
    if owner_uid is None and raw.get("ReplayOwner"):
        owner_ref = raw["ReplayOwner"]
        owner_uid = _resolve_ref_uid(owner_ref, by_actor_id, by_channel)
        owner_actor = owner_ref

    total_pos_samples = 0
    human_fights_count = 0

    for uid, p in resolved_actors:
        is_bot = bool(p.get("IsBot"))
        is_owner = bool(p.get("IsReplayOwner"))
        team_index = _int_or_none(p.get("TeamIndex"))
        pdata = p.get("Data") or {}

        # 1. Positions + 2D distance calculation
        movement_list = p.get("Movement") or []
        pos_rows_for_actor: list[dict[str, Any]] = []
        for m in movement_list:
            loc = m.get("Location") or {}
            vel = m.get("Velocity") or {}
            flags_raw = _int_or_none(m.get("FlagsRaw")) or 0
            pos_rows_for_actor.append({
                "match_id": match_id,
                "player_uid": uid,
                "is_bot": is_bot,
                "is_replay_owner": is_owner,
                "team_index": team_index,
                "t": _finite0(m.get("T")),
                "x": _finite0(loc.get("X")),
                "y": _finite0(loc.get("Y")),
                "z": _finite0(loc.get("Z")),
                "vx": _finite0(vel.get("X")),
                "vy": _finite0(vel.get("Y")),
                "vz": _finite0(vel.get("Z")),
                "pitch": _finite0(m.get("Pitch")),
                "yaw": _finite0(m.get("Yaw")),
                "speed_ms": _finite0(m.get("Speed")),
                "flags_raw": flags_raw,
                "flags_str": m.get("Flags") or "",
                "is_skydiving": bool(flags_raw & (32 | 128 | 256)),
                "is_gliding": bool(flags_raw & (64 | 512)),
                "is_sprinting": bool(flags_raw & 4),
                "is_crouched": bool(flags_raw & 1),
                "is_targeting": bool(flags_raw & 8),
                "is_jumping": bool(flags_raw & 2),
                "is_in_storm": bool(flags_raw & 32768),
                "is_downed": bool(flags_raw & 4096),
                "is_slope_sliding": bool(flags_raw & 16),
            })

        pos_rows_for_actor.sort(key=lambda r: r["t"])
        dist_2d_m = 0.0
        for prev_r, cur_r in zip(pos_rows_for_actor, pos_rows_for_actor[1:]):
            dist_2d_m += math.hypot(cur_r["x"] - prev_r["x"], cur_r["y"] - prev_r["y"]) / 100.0
        tables["positions"].extend(pos_rows_for_actor)
        total_pos_samples += len(pos_rows_for_actor)

        # 2. Builds & Edits
        builds = p.get("Builds") or []
        for b in builds:
            bloc = b.get("Location") or {}
            tables["builds"].append({
                "match_id": match_id,
                "player_uid": uid,
                "t": _finite0(b.get("T")),
                "material": str(b.get("Material") or ""),
                "piece": str(b.get("Piece") or ""),
                "x": _finite0(bloc.get("X")),
                "y": _finite0(bloc.get("Y")),
                "z": _finite0(bloc.get("Z")),
            })

        edits = p.get("Edits") or []
        for e in edits:
            tables["edits"].append({
                "match_id": match_id,
                "player_uid": uid,
                "t": _finite0(e.get("T")),
                "duration_s": _finite(e.get("Duration")),
                "successful": bool(e.get("Successful")),
            })

        # 3. Health timeline
        for hs in p.get("HealthTimeline") or []:
            hp = _finite0(hs.get("Health"))
            sh = _finite0(hs.get("Shield"))
            tables["health_timeline"].append({
                "match_id": match_id,
                "player_uid": uid,
                "t": _finite0(hs.get("T")),
                "health": hp,
                "shield": sh,
                "total_hp": hp + sh,
            })

        # 4. Fights
        for f in p.get("Fights") or []:
            opp = f.get("Opponent")
            opp_uid = _resolve_ref_uid(opp, by_actor_id, by_channel)
            tables["fights"].append({
                "match_id": match_id,
                "player_uid": uid,
                "player_name": p.get("Name") or "",
                "player_is_bot": is_bot,
                "opponent_uid": opp_uid,
                "opponent_name": (opp or {}).get("Name") if opp else None,
                "opponent_is_bot": bool((opp or {}).get("IsBot")) if opp else None,
                "start_t": _finite0(f.get("Start")),
                "end_t": _finite0(f.get("End")),
                "duration_s": _finite0(f.get("Duration")),
                "is_endgame": bool(f.get("IsEndgame")),
                "first_hit_dealt_t": _finite(f.get("FirstHitDealt")),
                "damage_dealt": _finite0(f.get("DamageDealt")),
                "damage_taken": _finite0(f.get("DamageTaken")),
                "hits_dealt": _int_or_none(f.get("HitsDealt")) or 0,
                "hits_taken": _int_or_none(f.get("HitsTaken")) or 0,
                "knocked_opponent": bool(f.get("KnockedOpponent")),
                "eliminated_opponent": bool(f.get("EliminatedOpponent")),
                "was_knocked": bool(f.get("WasKnocked")),
                "was_eliminated": bool(f.get("WasEliminated")),
                "outcome": str(f.get("Outcome") or "Open"),
                "time_to_knock": _finite(f.get("TimeToKnock")),
                "time_to_kill": _finite(f.get("TimeToKill")),
            })
            if not is_bot:
                human_fights_count += 1

        # 5. Damage events (post-bus + pre-match)
        for is_pre_match, events in (
            (False, p.get("DamageDealtEvents") or []),
            (True, p.get("PreMatchDamageDealtEvents") or []),
        ):
            for h in events:
                att = h.get("Attacker")
                vic = h.get("Victim")
                att_uid = _resolve_ref_uid(att, by_actor_id, by_channel) or uid
                vic_uid = _resolve_ref_uid(vic, by_actor_id, by_channel)
                tables["damage_events"].append({
                    "match_id": match_id,
                    "t": _finite0(h.get("T")),
                    "attacker_uid": att_uid,
                    "attacker_name": (att or {}).get("Name") or p.get("Name") or "",
                    "attacker_is_bot": bool((att or {}).get("IsBot")) if att else is_bot,
                    "victim_uid": vic_uid,
                    "victim_name": (vic or {}).get("Name") if vic else None,
                    "victim_is_bot": bool((vic or {}).get("IsBot")) if vic else None,
                    "amount": _finite0(h.get("Amount")),
                    "overkill": _finite(h.get("Overkill")),
                    "amount_without_overkill": _finite(h.get("AmountWithoutOverkill")),
                    "is_critical": bool(h.get("IsCritical")),
                    "is_shield": bool(h.get("IsShield")),
                    "is_fatal": bool(h.get("IsFatal")),
                    "weapon_class": h.get("Weapon"),
                    "weapon_item": h.get("WeaponItem"),
                    "weapon_rarity": h.get("WeaponRarity"),
                    "is_projectile_hit": bool(h.get("IsProjectileHit")),
                    "seconds_since_weapon_change": _finite(h.get("SecondsSinceWeaponChange")),
                    "victim_was_downed": bool(h.get("VictimWasDowned")),
                    "is_during_knock_protection": bool(h.get("IsDuringKnockProtection")),
                    "seconds_since_victim_knocked": _finite(h.get("SecondsSinceVictimKnocked")),
                    "is_team_damage": bool(h.get("IsTeamDamage")),
                    "is_self_damage": bool(h.get("IsSelfDamage")),
                    "is_pre_match": is_pre_match,
                })

        # 6. Weapon stats (grain: match_id, player_uid, weapon_class, weapon_item, weapon_rarity)
        weapon_agg: dict[tuple[str | None, str | None, str | None], list[int]] = {}
        for ws in p.get("WeaponShots") or []:
            w_cls = ws.get("Weapon")
            w_shots = _int_or_none(ws.get("ShotsFired")) or 0
            w_hits = _int_or_none(ws.get("Hits")) or 0
            items = ws.get("Items") or []
            if items:
                sum_item_shots = 0
                sum_item_hits = 0
                for item in items:
                    i_shots = _int_or_none(item.get("ShotsFired")) or 0
                    i_hits = _int_or_none(item.get("Hits")) or 0
                    sum_item_shots += i_shots
                    sum_item_hits += i_hits
                    key = (w_cls, item.get("Item"), item.get("Rarity"))
                    acc = weapon_agg.setdefault(key, [0, 0])
                    acc[0] += i_shots
                    acc[1] += i_hits
                rem_shots = w_shots - sum_item_shots
                rem_hits = w_hits - sum_item_hits
                if rem_shots > 0 or rem_hits > 0:
                    key = (w_cls, None, None)
                    acc = weapon_agg.setdefault(key, [0, 0])
                    acc[0] += max(0, rem_shots)
                    acc[1] += max(0, rem_hits)
            else:
                key = (w_cls, None, None)
                acc = weapon_agg.setdefault(key, [0, 0])
                acc[0] += w_shots
                acc[1] += w_hits

        for (w_cls, w_item, w_rarity), (s_cnt, h_cnt) in weapon_agg.items():
            tables["weapon_stats"].append({
                "match_id": match_id,
                "player_uid": uid,
                "is_bot": is_bot,
                "weapon_class": w_cls,
                "weapon_item": w_item,
                "weapon_rarity": w_rarity,
                "shots_fired": s_cnt,
                "hits": h_cnt,
                "accuracy": round(h_cnt / s_cnt, 6) if s_cnt > 0 else None,
            })

        # 7. Player summary row
        dl = pdata.get("DeathLocation")
        mat_used = p.get("MaterialsUsed") or {}
        tables["players"].append({
            "match_id": match_id,
            "player_uid": uid,
            "actor_id": _int_or_none(p.get("Id")),
            "channel": _int_or_none(p.get("Channel")) or 0,
            "epic_id": p.get("EpicId"),
            "bot_id": p.get("BotId"),
            "name": p.get("Name") or "",
            "is_bot": is_bot,
            "is_replay_owner": is_owner,
            "team_index": team_index,
            "placement": _int_or_none(p.get("Placement")),
            "kills": _int_or_none(p.get("Kills")),
            "team_kills": _int_or_none(p.get("TeamKills")),
            "knocks": _int_or_none(p.get("Knocks")) or 0,
            "eliminations": _int_or_none(p.get("Eliminations")) or 0,
            "eliminations_before_death": _int_or_none(p.get("EliminationsBeforeDeath")) or 0,
            "unique_eliminations": _int_or_none(p.get("UniqueEliminations")) or 0,
            "assists": _int_or_none(p.get("Assists")) or 0,
            "deaths": _int_or_none(p.get("Deaths")) or 0,
            "is_eliminated": bool(p.get("IsEliminated")),
            "death_time": _finite(p.get("DeathTime")),
            "time_alive": _finite0(p.get("TimeAlive")),
            "death_cause": _int_or_none(pdata.get("DeathCause")),
            "death_circumstance": _int_or_none(pdata.get("DeathCircumstance")),
            "death_x": _finite(dl.get("X")) if dl else None,
            "death_y": _finite(dl.get("Y")) if dl else None,
            "death_z": _finite(dl.get("Z")) if dl else None,
            "death_tags_json": json.dumps(pdata.get("DeathTags") or []),
            "platform": pdata.get("Platform"),
            "level": _int_or_none(pdata.get("Level")),
            "is_party_leader": pdata.get("IsPartyLeader"),
            "has_thanked_bus_driver": pdata.get("HasThankedBusDriver"),
            "disconnected": pdata.get("Disconnected"),
            "reboot_counter": _int_or_none(pdata.get("RebootCounter")),
            "max_health": _finite0(p.get("MaxHealth")),
            "max_shield": _finite0(p.get("MaxShield")),
            "final_health": _finite(p.get("FinalHealth")),
            "final_shield": _finite(p.get("FinalShield")),
            "min_health": _finite(p.get("MinHealth")),
            "health_lost": _finite0(p.get("HealthLost")),
            "health_healed": _finite0(p.get("HealthHealed")),
            "shield_healed": _finite0(p.get("ShieldHealed")),
            "damage_dealt": _finite0(p.get("DamageDealt")),
            "projectile_damage_dealt": _finite0(p.get("ProjectileDamageDealt")),
            "damage_dealt_without_overkill": _finite(p.get("DamageDealtWithoutOverkill")),
            "overkill_damage": _finite(p.get("OverkillDamage")),
            "damage_dealt_to_structures": _finite0(p.get("DamageDealtToStructures")),
            "damage_dealt_to_downed": _finite0(p.get("DamageDealtToDowned")),
            "damage_taken": _finite0(p.get("DamageTaken")),
            "projectile_damage_taken": _finite0(p.get("ProjectileDamageTaken")),
            "hits_dealt": _int_or_none(p.get("Hits")) or 0,
            "critical_hits": _int_or_none(p.get("CriticalHits")) or 0,
            "shield_hits": _int_or_none(p.get("ShieldHits")) or 0,
            "fatal_hits": _int_or_none(p.get("FatalHits")) or 0,
            "hits_taken": _int_or_none(p.get("HitsTaken")) or 0,
            "shots_fired": _int_or_none(p.get("ShotsFired")) or 0,
            "accuracy_hits": _int_or_none(p.get("AccuracyHits")) or 0,
            "accuracy": _finite(p.get("Accuracy")),
            "epic_accuracy": _finite(p.get("EpicAccuracy")),
            "fights_won": _int_or_none(p.get("FightsWon")) or 0,
            "fights_lost": _int_or_none(p.get("FightsLost")) or 0,
            "avg_time_to_knock": _finite(p.get("AverageTimeToKnock")),
            "fastest_time_to_knock": _finite(p.get("FastestTimeToKnock")),
            "avg_time_to_kill": _finite(p.get("AverageTimeToKill")),
            "fastest_time_to_kill": _finite(p.get("FastestTimeToKill")),
            "distance_traveled_parser_m": _finite0(p.get("DistanceTraveled")),
            "distance_traveled_2d_m": round(dist_2d_m, 3),
            "position_samples": len(pos_rows_for_actor),
            "time_in_air": _finite0(p.get("TimeInAir")),
            "time_in_storm": _finite0(p.get("TimeInStorm")),
            "storm_damage_taken": _finite0(p.get("StormDamageTaken")),
            "fall_damage_taken": _finite0(p.get("FallDamageTaken")),
            "died_to_fall_damage": bool(p.get("DiedToFallDamage")),
            "revived_others": _int_or_none(p.get("RevivedOthers")) or 0,
            "got_revived": _int_or_none(p.get("GotRevived")) or 0,
            "rebooted_others": _int_or_none(p.get("RebootedOthers")) or 0,
            "got_rebooted": _int_or_none(p.get("GotRebooted")) or 0,
            "builds_count": len(builds),
            "materials_used": _int_or_none(mat_used.get("Total")) or 0,
            "materials_gathered": _int_or_none(p.get("MaterialsGathered")),
            "edits_count": len(edits),
            "builds_edited": _int_or_none(p.get("BuildsEdited")) or 0,
            "builds_edited_ok": _int_or_none(p.get("BuildsEditedSuccessfully")) or 0,
            "edit_accuracy": _finite(p.get("EditAccuracy")),
            "avg_edit_time": _finite(p.get("AverageEditTime")),
        })

    # 8. Storm phases (PK: match_id, phase_index)
    seen_phases: set[int] = set()
    storm_phase_count = 0
    for sp in match.get("StormPhases") or []:
        p_idx = _int_or_none(sp.get("Index"))
        if p_idx is None or p_idx in seen_phases:
            p_idx = (max(seen_phases) + 1) if seen_phases else 0
        seen_phases.add(p_idx)
        start_t = _finite0(sp.get("StartT"))
        end_t = _finite0(sp.get("EndT"))
        fc = sp.get("FromCenter") or {}
        tc = sp.get("ToCenter") or {}
        tables["storm_phases"].append({
            "match_id": match_id,
            "phase_index": p_idx,
            "start_t": start_t,
            "end_t": end_t,
            "duration_s": max(0.0, end_t - start_t),
            "from_x": _finite0(fc.get("X")),
            "from_y": _finite0(fc.get("Y")),
            "from_z": _finite0(fc.get("Z")),
            "from_radius": _finite0(sp.get("FromRadius")),
            "to_x": _finite0(tc.get("X")),
            "to_y": _finite0(tc.get("Y")),
            "to_z": _finite0(tc.get("Z")),
            "to_radius": _finite0(sp.get("ToRadius")),
        })
        storm_phase_count += 1

    # 9. Killfeed
    actor_by_uid = {uid: p for uid, p in resolved_actors}
    for kf in match.get("KillFeed") or []:
        v_id = _int_or_none(kf.get("PlayerId"))
        k_id = _int_or_none(kf.get("FinisherOrDowner"))
        v_uid = by_actor_id.get(v_id) if v_id is not None else None
        k_uid = by_actor_id.get(k_id) if k_id is not None else None
        if v_uid is None and v_id is not None:
            v_uid = f"actor_{v_id}"
        if k_uid is None and k_id is not None:
            k_uid = f"actor_{k_id}"

        v_actor = actor_by_uid.get(v_uid) if v_uid in actor_uid_set else None
        k_actor = actor_by_uid.get(k_uid) if k_uid in actor_uid_set else None
        v_name = (v_actor.get("Name") if v_actor else None) or kf.get("PlayerName")
        k_name = (k_actor.get("Name") if k_actor else None) or kf.get("FinisherOrDownerName")

        raw_dist = _finite(kf.get("Distance"))
        dist_m = round(raw_dist / 100.0, 3) if raw_dist is not None else None
        dl = kf.get("DeathLocation")
        t_val = _finite(kf.get("ReplicatedWorldTimeSecondsDouble"))
        if t_val is None:
            t_val = _finite0(kf.get("ReplicatedWorldTimeSeconds"))

        tables["killfeed"].append({
            "match_id": match_id,
            "t": t_val,
            "victim_uid": v_uid,
            "victim_name": v_name,
            "victim_is_bot": bool(kf.get("PlayerIsBot")),
            "killer_uid": k_uid,
            "killer_name": k_name,
            "killer_is_bot": bool(kf.get("FinisherOrDownerIsBot")),
            "distance_m": dist_m,
            "death_cause": _int_or_none(kf.get("DeathCause")),
            "death_circumstance": _int_or_none(kf.get("DeathCircumstance")),
            "is_downed": bool(kf.get("IsDowned")),
            "is_revived": bool(kf.get("IsRevived")),
            "x": _finite(dl.get("X")) if dl else None,
            "y": _finite(dl.get("Y")) if dl else None,
            "z": _finite(dl.get("Z")) if dl else None,
            "death_tags_json": json.dumps(kf.get("DeathTags") or []),
        })

    # 10. Map objects
    for co in raw.get("ChannelsOpened") or []:
        arch = str(co.get("Archetype") or "")
        loc = co.get("Location") or {}
        tables["map_objects"].append({
            "match_id": match_id,
            "t": _finite0(co.get("T")),
            "actor_guid": _int_or_none(co.get("ActorGuid")),
            "archetype": arch,
            "category": _categorize_map_object(arch),
            "x": _finite0(loc.get("X")),
            "y": _finite0(loc.get("Y")),
            "z": _finite0(loc.get("Z")),
            "yaw": _finite0(co.get("Yaw")),
        })

    # 11. Match summary row
    playlist = meta.get("Playlist")
    modifiers = match.get("ActiveGameplayModifiers") or []
    playlist_low = (playlist or "").lower()
    is_zero_build = (
        "nobuild" in playlist_low
        or "zerobuild" in playlist_low
        or "zero_build" in playlist_low
        or any("nobuild" in str(m).lower() or "zerobuild" in str(m).lower() for m in modifiers)
    )
    length_ms = _int_or_none(meta.get("LengthMs")) or 0
    t_round = meta.get("TournamentRound")

    tables["matches"].append({
        "match_id": match_id,
        "file_name": task.replay_path.name,
        "file_size_bytes": task.file_size_bytes,
        "recorded_at_utc": meta.get("RecordedAt"),
        "match_started_utc": meta.get("MatchStartedUtc"),
        "fortnite_version": meta.get("FortniteVersion"),
        "playlist": playlist,
        "is_zero_build": is_zero_build,
        "team_size": _int_or_none(match.get("TeamSize")),
        "is_tournament": bool(meta.get("IsTournament")),
        "tournament_code": meta.get("TournamentCodeName"),
        "tournament_round": str(t_round) if t_round is not None else None,
        "map_name": meta.get("Map"),
        "is_server_replay": bool(meta.get("IsServerReplay")),
        "game_session_id": meta.get("GameSessionId"),
        "length_ms": length_ms,
        "length_sec": round(length_ms / 1000.0, 3),
        "match_start_time": _finite(match.get("MatchStartTime")),
        "match_end_time": _finite(match.get("MatchEndTime")),
        "max_players": _int_or_none(match.get("MaxPlayers")),
        "total_teams_data": _int_or_none(match.get("TotalTeamsData")) or 0,
        "total_players_data": _int_or_none(match.get("TotalPlayersData")) or 0,
        "human_count": len(raw_humans),
        "bot_count": len(raw_bots),
        "winning_team": _int_or_none(match.get("WinningTeam")),
        "winning_player_ids_json": json.dumps(match.get("WinningPlayerIds") or []),
        "active_modifiers_json": json.dumps(modifiers),
        "owner_player_uid": owner_uid,
        "owner_name": owner_actor.get("Name") if owner_actor else None,
        "owner_team_index": _int_or_none(owner_actor.get("TeamIndex")) if owner_actor else None,
        "owner_placement": _int_or_none(owner_actor.get("Placement")) if owner_actor else None,
        "owner_kills": _int_or_none(owner_actor.get("Kills")) if owner_actor else None,
        "owner_team_kills": _int_or_none(owner_actor.get("TeamKills")) if owner_actor else None,
        "owner_epic_accuracy": _finite(epic_stats.get("Accuracy")) if epic_stats else None,
        "owner_epic_dmg_to_players": _int_or_none(epic_stats.get("DamageToPlayers")) if epic_stats else None,
        "owner_epic_dmg_taken": _int_or_none(epic_stats.get("DamageTaken")) if epic_stats else None,
        "owner_epic_dmg_to_structures": _int_or_none(epic_stats.get("DamageToStructures")) if epic_stats else None,
        "owner_epic_assists": _int_or_none(epic_stats.get("Assists")) if epic_stats else None,
        "owner_epic_revives": _int_or_none(epic_stats.get("Revives")) if epic_stats else None,
        "owner_epic_materials_gathered": _int_or_none(epic_stats.get("MaterialsGathered")) if epic_stats else None,
        "owner_epic_materials_used": _int_or_none(epic_stats.get("MaterialsUsed")) if epic_stats else None,
        "owner_epic_total_traveled": _int_or_none(epic_stats.get("TotalTraveled")) if epic_stats else None,
        "storm_phase_count": storm_phase_count,
        "fight_count": human_fights_count,
        "position_sample_count": total_pos_samples,
        "parse_time_ms": _finite(parse_info.get("ParseTimeMs"), task.parse_time_ms),
    })


def _write_parquet_tables(
    tables: dict[str, list[dict[str, Any]]],
    parquet_dir: Path,
) -> dict[str, tuple[int, int]]:
    parquet_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, tuple[int, int]] = {}
    for table_name, schema in SCHEMAS.items():
        rows = tables[table_name]
        arrow_table = pa.Table.from_pylist(rows, schema=schema)
        out_path = parquet_dir / f"{table_name}.parquet"
        tmp_path = parquet_dir / f"{table_name}.parquet.tmp"
        pq.write_table(arrow_table, tmp_path, compression="zstd")
        os.replace(tmp_path, out_path)
        stats[table_name] = (arrow_table.num_rows, out_path.stat().st_size)
    return stats


def _materialize_duckdb(parquet_dir: Path, duckdb_path: Path) -> None:
    tmp_db = duckdb_path.with_suffix(".duckdb.tmp")
    if tmp_db.exists():
        tmp_db.unlink()
    con = duckdb.connect(str(tmp_db))
    try:
        for table_name in SCHEMAS:
            pq_path = (parquet_dir / f"{table_name}.parquet").resolve().as_posix()
            con.execute(
                f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM read_parquet('{pq_path}')"
            )
    finally:
        con.close()
    os.replace(tmp_db, duckdb_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch-export Fortnite .replay files to typed Parquet tables and DuckDB."
    )
    parser.add_argument(
        "--demos-dir",
        type=Path,
        default=DEFAULT_DEMOS_DIR,
        help="Directory containing source .replay files (read-only).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output root directory (creates cache_json/, parquet/, fortnite.duckdb).",
    )
    parser.add_argument(
        "--exporter-exe",
        type=Path,
        default=DEFAULT_EXPORTER_EXE,
        help="Path to compiled FortniteReplayExporter.exe.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of concurrent isolated exporter subprocesses.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Per-replay subprocess timeout in seconds.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore incremental manifest cache and re-parse all replays.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    demos_dir: Path = args.demos_dir
    out_dir: Path = args.out_dir
    exporter_exe: Path = args.exporter_exe

    if not demos_dir.is_dir():
        print(f"ERROR: demos directory not found: {demos_dir}", file=sys.stderr)
        return 2
    if not exporter_exe.is_file():
        print(f"ERROR: exporter binary not found: {exporter_exe}", file=sys.stderr)
        return 2

    cache_json_dir = out_dir / "cache_json"
    parquet_dir = out_dir / "parquet"
    duckdb_path = out_dir / "fortnite.duckdb"
    cache_json_dir.mkdir(parents=True, exist_ok=True)
    parquet_dir.mkdir(parents=True, exist_ok=True)

    replay_files = sorted(demos_dir.glob("*.replay"), key=lambda p: p.name)
    print(f"Discovered {len(replay_files)} .replay files in {demos_dir}")

    prev_manifest = _load_previous_manifest(parquet_dir / "ingest_manifest.parquet")
    run_ts_utc = datetime.now(timezone.utc).isoformat()

    results: list[ReplayTaskResult] = []
    t_batch_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        future_map = {
            pool.submit(
                _run_one_replay,
                rp,
                cache_json_dir / f"{rp.stem}.json",
                exporter_exe,
                args.timeout,
                prev_manifest.get(rp.stem),
                args.force,
                run_ts_utc,
            ): rp
            for rp in replay_files
        }
        completed = 0
        for fut in as_completed(future_map):
            res = fut.result()
            results.append(res)
            completed += 1
            if res.status != "ok":
                print(
                    f"[{completed}/{len(replay_files)}] {res.status.upper()}: "
                    f"{res.replay_path.name} ({res.error_message})"
                )
            elif completed % 20 == 0 or completed == len(replay_files):
                print(f"[{completed}/{len(replay_files)}] processed...")

    results.sort(key=lambda r: r.replay_path.name)

    tables: dict[str, list[dict[str, Any]]] = {name: [] for name in SCHEMAS}
    for res in results:
        tables["ingest_manifest"].append({
            "match_id": res.match_id,
            "file_name": res.replay_path.name,
            "file_path": str(res.replay_path),
            "file_size_bytes": res.file_size_bytes,
            "file_mtime_utc": res.file_mtime_utc,
            "status": res.status,
            "parse_time_ms": res.parse_time_ms,
            "error_message": res.error_message,
            "exported_at_utc": res.exported_at_utc,
        })
        if res.status == "ok":
            match_buf: dict[str, list[dict[str, Any]]] = {
                name: [] for name in SCHEMAS if name != "ingest_manifest"
            }
            try:
                _ingest_match_json(res, match_buf)
                for name, rows in match_buf.items():
                    tables[name].extend(rows)
            except Exception as exc:
                res_err = f"ETL transform error: {type(exc).__name__}: {exc}"[:1000]
                tables["ingest_manifest"][-1]["status"] = "error"
                tables["ingest_manifest"][-1]["error_message"] = res_err
                print(f"ETL ERROR on {res.replay_path.name}: {res_err}")

    pq_stats = _write_parquet_tables(tables, parquet_dir)
    _materialize_duckdb(parquet_dir, duckdb_path)
    total_elapsed = time.perf_counter() - t_batch_start

    status_counts = Counter(row["status"] for row in tables["ingest_manifest"])
    cached_count = sum(1 for r in results if r.from_cache)
    print("\n=== Batch Export Summary ===")
    print(
        f"Total={len(results)} | ok={status_counts['ok']} (cached={cached_count}) | "
        f"timeout={status_counts['timeout']} | error={status_counts['error']} | "
        f"elapsed={total_elapsed:.1f}s"
    )
    print("\nTable Row Counts & Parquet Sizes:")
    for name, (nrows, nbytes) in pq_stats.items():
        print(f"  {name:18s}: {nrows:>9,d} rows | {nbytes / 1024.0:>9.1f} KB")
    print(f"  {'fortnite.duckdb':18s}: {duckdb_path.stat().st_size / (1024.0 * 1024.0):>9.2f} MB")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
