#!/usr/bin/env python3
"""Modular Fortnite Replay Data Coverage & Quality Audit Module.

Provides reusable DuckDB + pandas query functions for both CLI reporting and
direct import by Quarto reports (e.g., ``reports/data_audit_report.qmd``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

DEFAULT_DB = Path(r"E:\Data\TSDP\scripts\fortnite\data\fortnite.duckdb")
DEFAULT_PARQUET_DIR = Path(r"E:\Data\TSDP\scripts\fortnite\data\parquet")

COHORT_SQL = """
CASE
    WHEN playlist IS NULL THEN 'Creative/UEFN'
    WHEN playlist = 'Playlist_NoBuildBR_Duo' THEN 'ZeroBuild_Standard_Duo'
    WHEN playlist = 'Playlist_NoBuildBR_Trio' THEN 'ZeroBuild_Standard_Trio'
    WHEN playlist LIKE 'Playlist_ForbiddenFruit%Duo%' THEN 'ZeroBuild_Reload_Duo'
    WHEN playlist LIKE 'Playlist_ForbiddenFruit%Squad%' THEN 'ZeroBuild_Reload_Squad'
    WHEN playlist LIKE 'Playlist_Habanero%Duo%' THEN 'ZeroBuild_Ranked_Duo'
    WHEN playlist LIKE 'Playlist_Figment%Squad%' THEN 'ZeroBuild_OG_Squad'
    WHEN playlist LIKE 'Playlist_SourSpawn%Duo%' THEN 'ZeroBuild_SourSpawn_Duo'
    ELSE 'Other'
END
"""

PLAYLIST_FAMILY_SQL = """
CASE
    WHEN playlist IS NULL THEN 'Creative/UEFN'
    WHEN playlist LIKE 'Playlist_NoBuildBR_%' THEN 'Standard BR'
    WHEN playlist LIKE 'Playlist_ForbiddenFruit%' THEN 'Reload (ForbiddenFruit)'
    WHEN playlist LIKE 'Playlist_Habanero%' THEN 'Ranked (Habanero)'
    WHEN playlist LIKE 'Playlist_Figment%' THEN 'OG (Figment)'
    WHEN playlist LIKE 'Playlist_SourSpawn%' THEN 'SourSpawn'
    ELSE 'Other'
END
"""

ROLE_SQL = """
CASE
    WHEN p.is_replay_owner THEN 'Owner'
    WHEN NOT p.is_bot AND p.team_index = m.owner_team_index THEN 'Teammate'
    WHEN NOT p.is_bot THEN 'Enemy Human'
    ELSE 'Bot'
END
"""


def connect_db(db_path: Path | str = DEFAULT_DB, read_only: bool = True) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection to the Fortnite analytical database."""
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"DuckDB not found: {path}")
    return duckdb.connect(str(path), read_only=read_only)


def get_ingest_summary(
    con: duckdb.DuckDBPyConnection,
    parquet_dir: Path | str | None = DEFAULT_PARQUET_DIR,
) -> dict[str, Any]:
    """Return ingest_manifest status counts, non-ok entries, and table row parity."""
    status_counts = con.execute("""
        SELECT status,
               COUNT(*)::BIGINT AS files,
               ROUND(100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER (), 0), 2) AS pct_files,
               ROUND(SUM(file_size_bytes) / 1048576.0, 2) AS total_mb,
               ROUND(AVG(parse_time_ms), 1) AS avg_parse_ms,
               ROUND(MIN(parse_time_ms), 1) AS min_parse_ms,
               ROUND(MAX(parse_time_ms), 1) AS max_parse_ms
        FROM ingest_manifest
        GROUP BY status
        ORDER BY files DESC, status
    """).df()

    non_ok_files = con.execute("""
        SELECT match_id,
               file_name,
               status,
               ROUND(file_size_bytes / 1048576.0, 2) AS size_mb,
               ROUND(parse_time_ms, 1) AS parse_time_ms,
               error_message
        FROM ingest_manifest
        WHERE status != 'ok'
        ORDER BY status, file_name
    """).df()

    pq_dir = Path(parquet_dir) if parquet_dir is not None else None
    tables = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
    parity_rows = []
    for tbl in tables:
        db_cnt = int(con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
        pq_cnt: int | None = None
        parity = "PARQUET_NOT_CHECKED"
        if pq_dir is not None:
            pq_path = pq_dir / f"{tbl}.parquet"
            if pq_path.exists():
                pq_cnt = int(
                    con.execute(
                        f"SELECT COUNT(*) FROM read_parquet('{pq_path.as_posix()}')"
                    ).fetchone()[0]
                )
                parity = "OK" if db_cnt == pq_cnt else "MISMATCH"
            else:
                parity = "MISSING_PARQUET"
        parity_rows.append(
            {
                "table": tbl,
                "duckdb_rows": db_cnt,
                "parquet_rows": pq_cnt,
                "parity": parity,
            }
        )
    table_counts = pd.DataFrame(parity_rows).sort_values("duckdb_rows", ascending=False).reset_index(drop=True)

    status_map = dict(zip(status_counts["status"], status_counts["files"]))
    return {
        "status_counts": status_counts,
        "non_ok_files": non_ok_files,
        "table_counts": table_counts,
        "totals": {
            "total_files": int(status_counts["files"].sum()) if not status_counts.empty else 0,
            "ok_files": int(status_map.get("ok", 0)),
            "timeout_files": int(status_map.get("timeout", 0)),
            "error_files": int(status_map.get("error", 0)),
        },
    }


def get_match_cohorts(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Classify the 98 ok matches into cohorts with length, lobby, placement, storm, and version stats."""
    matches_df = con.execute(f"""
        SELECT match_id,
               {COHORT_SQL} AS cohort,
               {PLAYLIST_FAMILY_SQL} AS playlist_family,
               playlist,
               CASE
                   WHEN playlist IS NULL THEN 'Creative/UEFN'
                   WHEN playlist LIKE '%Squad%' THEN 'Squad'
                   WHEN playlist LIKE '%Trio%' THEN 'Trio'
                   WHEN playlist LIKE '%Duo%' THEN 'Duo'
                   ELSE 'Other'
               END AS squad_format,
               (playlist IS NOT NULL) AS is_br,
               is_zero_build,
               team_size,
               map_name,
               fortnite_version,
               ROUND(length_sec, 2) AS length_sec,
               (length_sec < 120.0) AS is_stub_lt120s,
               match_start_time,
               human_count,
               bot_count,
               (human_count + bot_count) AS total_players,
               owner_placement,
               CASE
                   WHEN owner_placement IS NULL THEN 'NULL'
                   WHEN owner_placement = 1 THEN '1 (Win)'
                   WHEN owner_placement BETWEEN 2 AND 5 THEN '2-5 (Top 5)'
                   WHEN owner_placement BETWEEN 6 AND 15 THEN '6-15'
                   ELSE '16+'
               END AS owner_placement_bucket,
               owner_kills,
               storm_phase_count,
               fight_count,
               position_sample_count,
               recorded_at_utc
        FROM matches
        ORDER BY is_br DESC, cohort, match_id
    """).df()

    cohort_summary = con.execute(f"""
        SELECT {COHORT_SQL} AS cohort,
               (playlist IS NOT NULL) AS is_br,
               COUNT(*)::BIGINT AS matches,
               ROUND(100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER (), 0), 1) AS pct_matches,
               SUM(CASE WHEN length_sec < 120.0 THEN 1 ELSE 0 END)::BIGINT AS stubs_lt_120s,
               ROUND(MIN(length_sec), 1) AS min_length_sec,
               ROUND(QUANTILE_CONT(length_sec, 0.50), 1) AS median_length_sec,
               ROUND(MAX(length_sec), 1) AS max_length_sec,
               MIN(human_count)::BIGINT AS min_humans,
               ROUND(QUANTILE_CONT(human_count, 0.50), 1) AS median_humans,
               ROUND(AVG(human_count), 1) AS mean_humans,
               MAX(human_count)::BIGINT AS max_humans,
               MIN(bot_count)::BIGINT AS min_bots,
               ROUND(QUANTILE_CONT(bot_count, 0.50), 1) AS median_bots,
               ROUND(AVG(bot_count), 1) AS mean_bots,
               MAX(bot_count)::BIGINT AS max_bots,
               ROUND(100.0 * SUM(bot_count) / NULLIF(SUM(human_count + bot_count), 0), 1) AS bot_share_pct,
               MIN(storm_phase_count)::BIGINT AS min_storm_phases,
               ROUND(QUANTILE_CONT(storm_phase_count, 0.50), 1) AS median_storm_phases,
               MAX(storm_phase_count)::BIGINT AS max_storm_phases
        FROM matches
        GROUP BY 1, 2
        ORDER BY is_br DESC, matches DESC, cohort
    """).df()

    br_length_summary = con.execute("""
        SELECT 'all_96_br' AS scope,
               COUNT(*)::BIGINT AS matches,
               SUM(CASE WHEN length_sec < 120.0 THEN 1 ELSE 0 END)::BIGINT AS stubs_lt_120s,
               ROUND(MIN(length_sec), 2) AS min_length_sec,
               ROUND(QUANTILE_CONT(length_sec, 0.05), 2) AS p05_length_sec,
               ROUND(QUANTILE_CONT(length_sec, 0.25), 2) AS p25_length_sec,
               ROUND(QUANTILE_CONT(length_sec, 0.50), 2) AS median_length_sec,
               ROUND(AVG(length_sec), 2) AS mean_length_sec,
               ROUND(QUANTILE_CONT(length_sec, 0.75), 2) AS p75_length_sec,
               ROUND(QUANTILE_CONT(length_sec, 0.90), 2) AS p90_length_sec,
               ROUND(MAX(length_sec), 2) AS max_length_sec
        FROM matches
        WHERE playlist IS NOT NULL
        UNION ALL
        SELECT 'non_stub_br_ge120s' AS scope,
               COUNT(*)::BIGINT AS matches,
               0::BIGINT AS stubs_lt_120s,
               ROUND(MIN(length_sec), 2) AS min_length_sec,
               ROUND(QUANTILE_CONT(length_sec, 0.05), 2) AS p05_length_sec,
               ROUND(QUANTILE_CONT(length_sec, 0.25), 2) AS p25_length_sec,
               ROUND(QUANTILE_CONT(length_sec, 0.50), 2) AS median_length_sec,
               ROUND(AVG(length_sec), 2) AS mean_length_sec,
               ROUND(QUANTILE_CONT(length_sec, 0.75), 2) AS p75_length_sec,
               ROUND(QUANTILE_CONT(length_sec, 0.90), 2) AS p90_length_sec,
               ROUND(MAX(length_sec), 2) AS max_length_sec
        FROM matches
        WHERE playlist IS NOT NULL AND length_sec >= 120.0
    """).df()

    stub_matches = matches_df[
        matches_df["is_br"] & (matches_df["is_stub_lt120s"] | matches_df["owner_placement"].isna())
    ].copy().reset_index(drop=True)

    placement_raw = con.execute("""
        SELECT CASE
                   WHEN owner_placement IS NULL THEN 'NULL'
                   WHEN owner_placement = 1 THEN '1 (Win)'
                   WHEN owner_placement BETWEEN 2 AND 5 THEN '2-5 (Top 5)'
                   WHEN owner_placement BETWEEN 6 AND 15 THEN '6-15'
                   ELSE '16+'
               END AS placement_bucket,
               COUNT(*)::BIGINT AS matches,
               ROUND(100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER (), 0), 1) AS pct_matches,
               ROUND(AVG(length_sec), 1) AS avg_length_sec,
               ROUND(QUANTILE_CONT(length_sec, 0.50), 1) AS median_length_sec
        FROM matches
        WHERE playlist IS NOT NULL
        GROUP BY 1
    """).df()
    bucket_order = ["1 (Win)", "2-5 (Top 5)", "6-15", "16+", "NULL"]
    placement_buckets = (
        placement_raw.set_index("placement_bucket")
        .reindex(bucket_order)
        .fillna({"matches": 0, "pct_matches": 0.0})
        .reset_index()
    )
    placement_buckets["matches"] = placement_buckets["matches"].astype("int64")

    storm_phase_counts = con.execute("""
        SELECT storm_phase_count,
               COUNT(*)::BIGINT AS matches,
               ROUND(100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER (), 0), 1) AS pct_matches,
               SUM(CASE WHEN length_sec < 120.0 THEN 1 ELSE 0 END)::BIGINT AS stubs_lt_120s
        FROM matches
        WHERE playlist IS NOT NULL
        GROUP BY 1
        ORDER BY storm_phase_count
    """).df()

    fortnite_versions = con.execute("""
        SELECT fortnite_version,
               COUNT(*)::BIGINT AS matches_all_ok,
               SUM(CASE WHEN playlist IS NOT NULL THEN 1 ELSE 0 END)::BIGINT AS matches_br,
               ROUND(100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER (), 0), 1) AS pct_all_ok
        FROM matches
        GROUP BY 1
        ORDER BY matches_all_ok DESC, fortnite_version
    """).df()

    return {
        "matches_df": matches_df,
        "cohort_summary": cohort_summary,
        "br_length_summary": br_length_summary,
        "stub_matches": stub_matches,
        "placement_buckets": placement_buckets,
        "storm_phase_counts": storm_phase_counts,
        "fortnite_versions": fortnite_versions,
    }


def get_repeat_players(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Compute distinct human epic_ids, match frequency buckets, and top 15 repeat humans across 96 BR."""
    overview = con.execute("""
        SELECT p.is_bot,
               COUNT(*)::BIGINT AS player_match_rows,
               COUNT(DISTINCT p.epic_id)::BIGINT AS distinct_epic_ids,
               SUM(CASE WHEN p.epic_id IS NULL THEN 1 ELSE 0 END)::BIGINT AS null_epic_ids,
               COUNT(DISTINCT p.player_uid)::BIGINT AS distinct_player_uids
        FROM players p
        JOIN matches m USING (match_id)
        WHERE m.playlist IS NOT NULL
        GROUP BY p.is_bot
        ORDER BY p.is_bot
    """).df()

    human_freq_raw = con.execute("""
        WITH ep AS (
            SELECT p.epic_id, COUNT(DISTINCT p.match_id) AS matches_played
            FROM players p
            JOIN matches m USING (match_id)
            WHERE m.playlist IS NOT NULL
              AND NOT p.is_bot
              AND p.epic_id IS NOT NULL
            GROUP BY p.epic_id
        )
        SELECT CASE
                   WHEN matches_played = 1 THEN '1'
                   WHEN matches_played = 2 THEN '2'
                   WHEN matches_played BETWEEN 3 AND 5 THEN '3-5'
                   ELSE '6+'
               END AS matches_bucket,
               COUNT(*)::BIGINT AS distinct_humans,
               ROUND(100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER (), 0), 2) AS pct_humans,
               SUM(matches_played)::BIGINT AS player_match_rows,
               ROUND(100.0 * SUM(matches_played) / NULLIF(SUM(SUM(matches_played)) OVER (), 0), 2) AS pct_rows
        FROM ep
        GROUP BY 1
    """).df()
    freq_order = ["1", "2", "3-5", "6+"]
    human_frequency_dist = (
        human_freq_raw.set_index("matches_bucket")
        .reindex(freq_order)
        .fillna({"distinct_humans": 0, "pct_humans": 0.0, "player_match_rows": 0, "pct_rows": 0.0})
        .reset_index()
    )
    human_frequency_dist["distinct_humans"] = human_frequency_dist["distinct_humans"].astype("int64")
    human_frequency_dist["player_match_rows"] = human_frequency_dist["player_match_rows"].astype("int64")

    bot_freq_raw = con.execute("""
        WITH ep AS (
            SELECT p.epic_id, COUNT(DISTINCT p.match_id) AS matches_played
            FROM players p
            JOIN matches m USING (match_id)
            WHERE m.playlist IS NOT NULL
              AND p.is_bot
              AND p.epic_id IS NOT NULL
            GROUP BY p.epic_id
        )
        SELECT CASE
                   WHEN matches_played = 1 THEN '1'
                   WHEN matches_played = 2 THEN '2'
                   WHEN matches_played BETWEEN 3 AND 5 THEN '3-5'
                   ELSE '6+'
               END AS matches_bucket,
               COUNT(*)::BIGINT AS distinct_bots,
               ROUND(100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER (), 0), 2) AS pct_bots,
               SUM(matches_played)::BIGINT AS player_match_rows
        FROM ep
        GROUP BY 1
    """).df()
    bot_frequency_dist = (
        bot_freq_raw.set_index("matches_bucket")
        .reindex(freq_order)
        .fillna({"distinct_bots": 0, "pct_bots": 0.0, "player_match_rows": 0})
        .reset_index()
    )
    bot_frequency_dist["distinct_bots"] = bot_frequency_dist["distinct_bots"].astype("int64")
    bot_frequency_dist["player_match_rows"] = bot_frequency_dist["player_match_rows"].astype("int64")

    top_15_humans = con.execute("""
        SELECT STRING_AGG(DISTINCT p.name, ' / ' ORDER BY p.name) AS name,
               p.epic_id,
               COUNT(DISTINCT p.match_id)::BIGINT AS matches_played,
               ROUND(AVG(p.placement), 2) AS avg_placement,
               SUM(COALESCE(p.kills, 0))::BIGINT AS total_kills,
               SUM(CASE WHEN p.is_replay_owner OR p.team_index = m.owner_team_index THEN 1 ELSE 0 END)::BIGINT AS owner_or_teammate_matches,
               SUM(CASE WHEN p.is_replay_owner THEN 1 ELSE 0 END)::BIGINT AS owner_matches,
               SUM(CASE WHEN NOT p.is_replay_owner AND p.team_index = m.owner_team_index THEN 1 ELSE 0 END)::BIGINT AS teammate_matches,
               SUM(CASE WHEN p.team_index IS DISTINCT FROM m.owner_team_index THEN 1 ELSE 0 END)::BIGINT AS opponent_matches
        FROM players p
        JOIN matches m USING (match_id)
        WHERE m.playlist IS NOT NULL
          AND NOT p.is_bot
          AND p.epic_id IS NOT NULL
        GROUP BY p.epic_id
        ORDER BY matches_played DESC, owner_or_teammate_matches DESC, total_kills DESC, p.epic_id
        LIMIT 15
    """).df()

    human_row = overview[overview["is_bot"] == False]  # noqa: E712
    distinct_humans = int(human_row["distinct_epic_ids"].iloc[0]) if not human_row.empty else 0

    return {
        "distinct_human_epic_ids": distinct_humans,
        "overview": overview,
        "human_frequency_dist": human_frequency_dist,
        "bot_frequency_dist": bot_frequency_dist,
        "top_15_humans": top_15_humans,
    }


def _relevancy_query_for_scope(con: duckdb.DuckDBPyConnection, scope_name: str, min_length_sec: float | None) -> pd.DataFrame:
    """Compute position sample coverage, coverage ratios, and continuity breaks by role for a match scope."""
    length_filter = f"AND m.length_sec >= {float(min_length_sec)}" if min_length_sec is not None else ""
    sql = f"""
        WITH scoped_matches AS (
            SELECT match_id, owner_team_index, length_sec
            FROM matches m
            WHERE m.playlist IS NOT NULL {length_filter}
        ),
        pos_agg AS (
            SELECT pos.match_id,
                   pos.player_uid,
                   COUNT(*)::BIGINT AS pos_cnt,
                   MIN(pos.t) AS min_t,
                   MAX(pos.t) AS max_t
            FROM positions pos
            JOIN scoped_matches m USING (match_id)
            GROUP BY 1, 2
        ),
        player_cov AS (
            SELECT {ROLE_SQL} AS role,
                   p.match_id,
                   p.player_uid,
                   p.is_bot,
                   p.position_samples,
                   COALESCE(pa.pos_cnt, 0) AS pos_cnt,
                   (pa.max_t - pa.min_t) AS span_t,
                   COALESCE(p.time_alive, m.length_sec) AS denom_t,
                   CASE
                       WHEN pa.pos_cnt > 0 AND COALESCE(p.time_alive, m.length_sec) > 0
                           THEN (pa.max_t - pa.min_t) / COALESCE(p.time_alive, m.length_sec)
                       ELSE NULL
                   END AS cov_ratio_with_pos,
                   CASE
                       WHEN COALESCE(p.time_alive, m.length_sec) > 0
                           THEN COALESCE(pa.max_t - pa.min_t, 0.0) / COALESCE(p.time_alive, m.length_sec)
                       ELSE NULL
                   END AS cov_ratio_all
            FROM players p
            JOIN scoped_matches m USING (match_id)
            LEFT JOIN pos_agg pa USING (match_id, player_uid)
        ),
        ordered_pos AS (
            SELECT {ROLE_SQL} AS role,
                   pos.match_id,
                   pos.player_uid,
                   pos.t,
                   pos.t - LAG(pos.t) OVER (PARTITION BY pos.match_id, pos.player_uid ORDER BY pos.t) AS dt
            FROM positions pos
            JOIN scoped_matches m USING (match_id)
            JOIN players p USING (match_id, player_uid)
        ),
        seg_tagged AS (
            SELECT role,
                   match_id,
                   player_uid,
                   t,
                   dt,
                   SUM(CASE WHEN dt IS NULL OR dt > 5.0 THEN 1 ELSE 0 END)
                       OVER (PARTITION BY match_id, player_uid ORDER BY t ROWS UNBOUNDED PRECEDING) AS seg_id
            FROM ordered_pos
        ),
        segs AS (
            SELECT role,
                   match_id,
                   player_uid,
                   seg_id,
                   COUNT(*)::BIGINT AS seg_samples,
                   MAX(t) - MIN(t) AS seg_dur_s
            FROM seg_tagged
            GROUP BY 1, 2, 3, 4
        ),
        player_longest_seg AS (
            SELECT role,
                   match_id,
                   player_uid,
                   MAX(seg_dur_s) AS longest_seg_dur_s,
                   COUNT(*)::BIGINT AS num_segments
            FROM segs
            GROUP BY 1, 2, 3
        ),
        step_stats AS (
            SELECT role,
                   COUNT(*) FILTER (WHERE dt IS NOT NULL)::BIGINT AS total_steps,
                   SUM(CASE WHEN dt > 5.0 THEN 1 ELSE 0 END)::BIGINT AS breaks_gt_5s
            FROM ordered_pos
            GROUP BY 1
        ),
        player_break_flags AS (
            SELECT role,
                   match_id,
                   player_uid,
                   MAX(CASE WHEN dt > 5.0 THEN 1 ELSE 0 END) AS has_break
            FROM ordered_pos
            GROUP BY 1, 2, 3
        ),
        role_cov AS (
            SELECT role,
                   COUNT(*)::BIGINT AS total_players,
                   SUM(CASE WHEN pos_cnt >= 1 THEN 1 ELSE 0 END)::BIGINT AS players_ge_1_pos,
                   ROUND(100.0 * SUM(CASE WHEN pos_cnt >= 1 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 1) AS pct_ge_1_pos,
                   ROUND(100.0 * SUM(CASE WHEN pos_cnt >= 30 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 1) AS pct_ge_30_pos,
                   ROUND(100.0 * SUM(CASE WHEN pos_cnt >= 120 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 1) AS pct_ge_120_pos,
                   ROUND(100.0 * SUM(CASE WHEN pos_cnt >= 300 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 1) AS pct_ge_300_pos,
                   ROUND(QUANTILE_CONT(pos_cnt, 0.50), 1) AS median_pos_samples_all,
                   ROUND(QUANTILE_CONT(pos_cnt, 0.50) FILTER (WHERE pos_cnt >= 1), 1) AS median_pos_samples_with_pos,
                   ROUND(QUANTILE_CONT(cov_ratio_all, 0.50), 3) AS median_cov_ratio_all,
                   ROUND(QUANTILE_CONT(cov_ratio_with_pos, 0.50), 3) AS median_cov_ratio_with_pos
            FROM player_cov
            GROUP BY 1
        ),
        role_seg AS (
            SELECT pls.role,
                   SUM(pls.num_segments)::BIGINT AS total_segments,
                   ROUND(QUANTILE_CONT(pls.longest_seg_dur_s, 0.50), 1) AS median_longest_seg_s,
                   ROUND(QUANTILE_CONT(pls.longest_seg_dur_s, 0.90), 1) AS p90_longest_seg_s,
                   ROUND(MAX(pls.longest_seg_dur_s), 1) AS max_longest_seg_s
            FROM player_longest_seg pls
            GROUP BY 1
        ),
        role_all_segs AS (
            SELECT role,
                   ROUND(QUANTILE_CONT(seg_dur_s, 0.50), 1) AS median_any_seg_s,
                   ROUND(QUANTILE_CONT(seg_dur_s, 0.90), 1) AS p90_any_seg_s
            FROM segs
            GROUP BY 1
        ),
        role_breaks_players AS (
            SELECT role,
                   SUM(has_break)::BIGINT AS players_with_break
            FROM player_break_flags
            GROUP BY 1
        )
        SELECT '{scope_name}' AS scope,
               rc.role,
               rc.total_players,
               rc.players_ge_1_pos,
               rc.pct_ge_1_pos,
               rc.pct_ge_30_pos,
               rc.pct_ge_120_pos,
               rc.pct_ge_300_pos,
               rc.median_pos_samples_all,
               rc.median_pos_samples_with_pos,
               rc.median_cov_ratio_all,
               rc.median_cov_ratio_with_pos,
               COALESCE(st.total_steps, 0)::BIGINT AS total_steps,
               COALESCE(st.breaks_gt_5s, 0)::BIGINT AS breaks_gt_5s,
               ROUND(100.0 * COALESCE(st.breaks_gt_5s, 0) / NULLIF(st.total_steps, 0), 2) AS break_rate_pct,
               COALESCE(rbp.players_with_break, 0)::BIGINT AS players_with_break,
               ROUND(100.0 * COALESCE(rbp.players_with_break, 0) / NULLIF(rc.players_ge_1_pos, 0), 1) AS pct_pos_players_with_break,
               COALESCE(rs.total_segments, 0)::BIGINT AS total_segments,
               rs.median_longest_seg_s,
               rs.p90_longest_seg_s,
               rs.max_longest_seg_s,
               ras.median_any_seg_s,
               ras.p90_any_seg_s
        FROM role_cov rc
        LEFT JOIN step_stats st USING (role)
        LEFT JOIN role_seg rs USING (role)
        LEFT JOIN role_all_segs ras USING (role)
        LEFT JOIN role_breaks_players rbp USING (role)
    """
    df = con.execute(sql).df()
    role_order = {"Owner": 0, "Teammate": 1, "Enemy Human": 2, "Bot": 3}
    df["_sort"] = df["role"].map(role_order).fillna(99)
    return df.sort_values("_sort").drop(columns="_sort").reset_index(drop=True)


def _human_vs_bot_relevancy_for_scope(con: duckdb.DuckDBPyConnection, scope_name: str, min_length_sec: float | None) -> pd.DataFrame:
    """Aggregate relevancy coverage across Human vs Bot for a match scope."""
    length_filter = f"AND m.length_sec >= {float(min_length_sec)}" if min_length_sec is not None else ""
    sql = f"""
        WITH scoped_matches AS (
            SELECT match_id, length_sec
            FROM matches m
            WHERE m.playlist IS NOT NULL {length_filter}
        ),
        pos_agg AS (
            SELECT pos.match_id, pos.player_uid, COUNT(*)::BIGINT AS pos_cnt, MIN(pos.t) AS min_t, MAX(pos.t) AS max_t
            FROM positions pos JOIN scoped_matches m USING (match_id)
            GROUP BY 1, 2
        ),
        player_cov AS (
            SELECT CASE WHEN p.is_bot THEN 'Bot' ELSE 'Human' END AS actor_type,
                   COALESCE(pa.pos_cnt, 0) AS pos_cnt,
                   CASE
                       WHEN pa.pos_cnt > 0 AND COALESCE(p.time_alive, m.length_sec) > 0
                           THEN (pa.max_t - pa.min_t) / COALESCE(p.time_alive, m.length_sec)
                       ELSE NULL
                   END AS cov_ratio_with_pos
            FROM players p
            JOIN scoped_matches m USING (match_id)
            LEFT JOIN pos_agg pa USING (match_id, player_uid)
        ),
        ordered_pos AS (
            SELECT CASE WHEN p.is_bot THEN 'Bot' ELSE 'Human' END AS actor_type,
                   pos.match_id, pos.player_uid, pos.t,
                   pos.t - LAG(pos.t) OVER (PARTITION BY pos.match_id, pos.player_uid ORDER BY pos.t) AS dt
            FROM positions pos
            JOIN scoped_matches m USING (match_id)
            JOIN players p USING (match_id, player_uid)
        ),
        seg_tagged AS (
            SELECT actor_type, match_id, player_uid, t,
                   SUM(CASE WHEN dt IS NULL OR dt > 5.0 THEN 1 ELSE 0 END)
                       OVER (PARTITION BY match_id, player_uid ORDER BY t ROWS UNBOUNDED PRECEDING) AS seg_id
            FROM ordered_pos
        ),
        player_longest AS (
            SELECT actor_type, match_id, player_uid, MAX(seg_dur) AS longest_seg_s
            FROM (
                SELECT actor_type, match_id, player_uid, seg_id, MAX(t) - MIN(t) AS seg_dur
                FROM seg_tagged GROUP BY 1, 2, 3, 4
            ) s
            GROUP BY 1, 2, 3
        ),
        steps AS (
            SELECT actor_type,
                   COUNT(*) FILTER (WHERE dt IS NOT NULL)::BIGINT AS total_steps,
                   SUM(CASE WHEN dt > 5.0 THEN 1 ELSE 0 END)::BIGINT AS breaks_gt_5s
            FROM ordered_pos GROUP BY 1
        )
        SELECT '{scope_name}' AS scope,
               pc.actor_type,
               COUNT(*)::BIGINT AS total_players,
               ROUND(100.0 * SUM(CASE WHEN pc.pos_cnt >= 1 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 1) AS pct_ge_1_pos,
               ROUND(100.0 * SUM(CASE WHEN pc.pos_cnt >= 30 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 1) AS pct_ge_30_pos,
               ROUND(100.0 * SUM(CASE WHEN pc.pos_cnt >= 120 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 1) AS pct_ge_120_pos,
               ROUND(100.0 * SUM(CASE WHEN pc.pos_cnt >= 300 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 1) AS pct_ge_300_pos,
               ROUND(QUANTILE_CONT(pc.pos_cnt, 0.50), 1) AS median_pos_samples_all,
               ROUND(QUANTILE_CONT(pc.cov_ratio_with_pos, 0.50), 3) AS median_cov_ratio_with_pos,
               st.breaks_gt_5s,
               ROUND(100.0 * st.breaks_gt_5s / NULLIF(st.total_steps, 0), 2) AS break_rate_pct,
               ROUND(QUANTILE_CONT(pl.longest_seg_s, 0.50), 1) AS median_longest_seg_s,
               ROUND(QUANTILE_CONT(pl.longest_seg_s, 0.90), 1) AS p90_longest_seg_s
        FROM player_cov pc
        LEFT JOIN steps st USING (actor_type)
        LEFT JOIN (
            SELECT actor_type,
                   QUANTILE_CONT(longest_seg_s, 0.50) AS med_ls,
                   QUANTILE_CONT(longest_seg_s, 0.90) AS p90_ls
            FROM player_longest GROUP BY 1
        ) pls_agg ON pc.actor_type = pls_agg.actor_type
        GROUP BY pc.actor_type, st.breaks_gt_5s, st.total_steps, pls_agg.med_ls, pls_agg.p90_ls
    """
    # Cleaner without redundant join on ungrouped player_longest:
    sql_clean = sql.replace(
        "ROUND(QUANTILE_CONT(pl.longest_seg_s, 0.50), 1) AS median_longest_seg_s,\n               ROUND(QUANTILE_CONT(pl.longest_seg_s, 0.90), 1) AS p90_longest_seg_s",
        "ROUND(pls_agg.med_ls, 1) AS median_longest_seg_s,\n               ROUND(pls_agg.p90_ls, 1) AS p90_longest_seg_s",
    )
    df = con.execute(sql_clean).df()
    return df.sort_values("actor_type", ascending=False).reset_index(drop=True)


def get_relevancy_coverage(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Compute trajectory/relevancy coverage and continuity breaks by role across 96 BR and non-stub (>=120s) BR."""
    all_br = _relevancy_query_for_scope(con, "all_96_br", None)
    non_stub = _relevancy_query_for_scope(con, "non_stub_br_ge120s", 120.0)
    by_role = pd.concat([all_br, non_stub], ignore_index=True)

    hb_all = _human_vs_bot_relevancy_for_scope(con, "all_96_br", None)
    hb_non_stub = _human_vs_bot_relevancy_for_scope(con, "non_stub_br_ge120s", 120.0)
    human_vs_bot = pd.concat([hb_all, hb_non_stub], ignore_index=True)

    return {
        "by_role": by_role,
        "by_role_all_br": all_br,
        "by_role_non_stub": non_stub,
        "human_vs_bot": human_vs_bot,
    }


def _censoring_query(con: duckdb.DuckDBPyConnection, scope_name: str, min_length_sec: float | None) -> pd.DataFrame:
    """Compute enemy-human right-censoring rates split by owner outcome group."""
    length_filter = f"AND m.length_sec >= {float(min_length_sec)}" if min_length_sec is not None else ""
    df = con.execute(f"""
        SELECT '{scope_name}' AS scope,
               CASE
                   WHEN m.owner_placement = 1 THEN 'Win (#1)'
                   WHEN m.owner_placement > 1 THEN 'Non-Win (owner_placement > 1)'
                   ELSE 'Unknown owner_placement'
               END AS match_outcome_group,
               COUNT(DISTINCT m.match_id)::BIGINT AS matches,
               COUNT(*)::BIGINT AS enemy_humans,
               SUM(CASE WHEN p.placement IS NULL THEN 1 ELSE 0 END)::BIGINT AS placement_is_null,
               ROUND(100.0 * SUM(CASE WHEN p.placement IS NULL THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 1) AS placement_is_null_pct,
               SUM(CASE WHEN p.death_time IS NULL THEN 1 ELSE 0 END)::BIGINT AS death_time_is_null,
               ROUND(100.0 * SUM(CASE WHEN p.death_time IS NULL THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 1) AS death_time_is_null_pct,
               SUM(CASE WHEN NOT p.is_eliminated THEN 1 ELSE 0 END)::BIGINT AS is_eliminated_false,
               ROUND(100.0 * SUM(CASE WHEN NOT p.is_eliminated THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 1) AS is_eliminated_false_pct,
               SUM(CASE WHEN p.time_alive IS NULL THEN 1 ELSE 0 END)::BIGINT AS time_alive_is_null,
               SUM(CASE WHEN p.placement IS NULL OR p.death_time IS NULL OR NOT p.is_eliminated THEN 1 ELSE 0 END)::BIGINT AS censored_any,
               ROUND(100.0 * SUM(CASE WHEN p.placement IS NULL OR p.death_time IS NULL OR NOT p.is_eliminated THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 1) AS censored_any_pct
        FROM players p
        JOIN matches m USING (match_id)
        WHERE m.playlist IS NOT NULL
          {length_filter}
          AND NOT p.is_bot
          AND p.team_index IS DISTINCT FROM m.owner_team_index
        GROUP BY 2
    """).df()
    order = {"Win (#1)": 0, "Non-Win (owner_placement > 1)": 1, "Unknown owner_placement": 2}
    df["_sort"] = df["match_outcome_group"].map(order).fillna(99)
    return df.sort_values("_sort").drop(columns="_sort").reset_index(drop=True)


def get_censoring_stats(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Quantify right-censoring on enemy humans by match outcome (Win vs Non-Win vs Unknown)."""
    by_outcome_all_br = _censoring_query(con, "all_96_br", None)
    by_outcome_non_stub = _censoring_query(con, "non_stub_br_ge120s", 120.0)

    non_win_crosstab = con.execute("""
        SELECT (p.placement IS NULL) AS placement_is_null,
               (p.death_time IS NULL) AS death_time_is_null,
               p.is_eliminated,
               COUNT(*)::BIGINT AS enemy_humans,
               ROUND(100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER (), 0), 1) AS pct
        FROM players p
        JOIN matches m USING (match_id)
        WHERE m.playlist IS NOT NULL
          AND m.owner_placement > 1
          AND NOT p.is_bot
          AND p.team_index IS DISTINCT FROM m.owner_team_index
        GROUP BY 1, 2, 3
        ORDER BY enemy_humans DESC
    """).df()

    return {
        "by_outcome_all_br": by_outcome_all_br,
        "by_outcome_non_stub": by_outcome_non_stub,
        "non_win_crosstab": non_win_crosstab,
    }


def get_combat_bot_split(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Break down fights, damage_events, killfeed eliminations, and Standard BR vs Reload respawns."""
    fights_split = con.execute("""
        SELECT f.player_is_bot,
               f.opponent_is_bot,
               CASE
                   WHEN NOT f.player_is_bot AND NOT f.opponent_is_bot THEN 'Human vs Human'
                   WHEN NOT f.player_is_bot AND f.opponent_is_bot THEN 'Human vs Bot'
                   WHEN f.player_is_bot AND NOT f.opponent_is_bot THEN 'Bot vs Human'
                   ELSE 'Bot vs Bot'
               END AS pair_type,
               f.outcome,
               COUNT(*)::BIGINT AS fight_rows,
               ROUND(100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER (), 0), 2) AS pct_rows,
               ROUND(AVG(f.duration_s), 2) AS avg_duration_s,
               ROUND(AVG(f.damage_dealt), 1) AS avg_damage_dealt,
               ROUND(AVG(f.damage_taken), 1) AS avg_damage_taken
        FROM fights f
        JOIN matches m USING (match_id)
        WHERE m.playlist IS NOT NULL
        GROUP BY 1, 2, 3, 4
        ORDER BY f.player_is_bot, f.opponent_is_bot, f.outcome
    """).df()

    fights_pair_summary = con.execute("""
        SELECT f.player_is_bot,
               f.opponent_is_bot,
               CASE
                   WHEN NOT f.player_is_bot AND NOT f.opponent_is_bot THEN 'Human vs Human'
                   WHEN NOT f.player_is_bot AND f.opponent_is_bot THEN 'Human vs Bot'
                   WHEN f.player_is_bot AND NOT f.opponent_is_bot THEN 'Bot vs Human'
                   ELSE 'Bot vs Bot'
               END AS pair_type,
               COUNT(*)::BIGINT AS total_rows,
               ROUND(100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER (), 0), 2) AS pct_rows,
               SUM(CASE WHEN f.outcome = 'Won' THEN 1 ELSE 0 END)::BIGINT AS won,
               SUM(CASE WHEN f.outcome = 'Lost' THEN 1 ELSE 0 END)::BIGINT AS lost,
               SUM(CASE WHEN f.outcome = 'Open' THEN 1 ELSE 0 END)::BIGINT AS open_cnt
        FROM fights f
        JOIN matches m USING (match_id)
        WHERE m.playlist IS NOT NULL
        GROUP BY 1, 2, 3
        ORDER BY total_rows DESC
    """).df()

    damage_events_split = con.execute("""
        SELECT d.attacker_is_bot,
               d.victim_is_bot,
               CASE
                   WHEN NOT d.attacker_is_bot AND NOT d.victim_is_bot THEN 'Human -> Human'
                   WHEN NOT d.attacker_is_bot AND d.victim_is_bot THEN 'Human -> Bot'
                   WHEN d.attacker_is_bot AND NOT d.victim_is_bot THEN 'Bot -> Human'
                   ELSE 'Bot -> Bot'
               END AS pair_type,
               COUNT(*)::BIGINT AS hits_count,
               ROUND(100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER (), 0), 2) AS pct_hits,
               ROUND(SUM(d.amount), 1) AS total_damage,
               ROUND(100.0 * SUM(d.amount) / NULLIF(SUM(SUM(d.amount)) OVER (), 0), 2) AS pct_damage,
               COUNT(d.amount_without_overkill)::BIGINT AS amount_no_overkill_non_null,
               ROUND(SUM(d.amount_without_overkill), 1) AS total_damage_no_overkill,
               SUM(CASE WHEN d.is_fatal THEN 1 ELSE 0 END)::BIGINT AS fatal_hits,
               SUM(CASE WHEN d.is_critical THEN 1 ELSE 0 END)::BIGINT AS critical_hits,
               SUM(CASE WHEN d.is_pre_match THEN 1 ELSE 0 END)::BIGINT AS pre_match_hits
        FROM damage_events d
        JOIN matches m USING (match_id)
        WHERE m.playlist IS NOT NULL
        GROUP BY 1, 2, 3
        ORDER BY hits_count DESC
    """).df()

    killfeed_elims_split = con.execute("""
        SELECT k.killer_is_bot,
               k.victim_is_bot,
               COUNT(*)::BIGINT AS elim_count,
               ROUND(100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER (), 0), 2) AS pct_elims,
               ROUND(QUANTILE_CONT(k.distance_m, 0.50), 1) AS median_distance_m
        FROM killfeed k
        JOIN matches m USING (match_id)
        WHERE m.playlist IS NOT NULL
          AND NOT k.is_downed
          AND NOT k.is_revived
        GROUP BY 1, 2
        ORDER BY elim_count DESC
    """).df()

    killfeed_elims_by_role = con.execute("""
        SELECT CASE
                   WHEN k.killer_uid IS NULL THEN 'None/Env (killer_uid NULL)'
                   WHEN k.killer_uid = k.victim_uid THEN 'Self'
                   WHEN k.killer_is_bot THEN 'Bot'
                   ELSE 'Human'
               END AS killer_role,
               CASE WHEN k.victim_is_bot THEN 'Bot' ELSE 'Human' END AS victim_role,
               COUNT(*)::BIGINT AS elim_count,
               ROUND(100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER (), 0), 2) AS pct_elims,
               ROUND(QUANTILE_CONT(k.distance_m, 0.50), 1) AS median_distance_m
        FROM killfeed k
        JOIN matches m USING (match_id)
        WHERE m.playlist IS NOT NULL
          AND NOT k.is_downed
          AND NOT k.is_revived
        GROUP BY 1, 2
        ORDER BY elim_count DESC
    """).df()

    mode_respawn_humans = con.execute(f"""
        SELECT {PLAYLIST_FAMILY_SQL} AS mode_family,
               COUNT(DISTINCT m.match_id)::BIGINT AS matches,
               COUNT(*)::BIGINT AS total_humans,
               MAX(p.deaths)::BIGINT AS max_deaths,
               SUM(CASE WHEN p.reboot_counter > 0 THEN 1 ELSE 0 END)::BIGINT AS humans_reboot_counter_gt0,
               ROUND(100.0 * SUM(CASE WHEN p.reboot_counter > 0 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2) AS pct_reboot_counter_gt0,
               SUM(CASE WHEN p.got_rebooted > 0 THEN 1 ELSE 0 END)::BIGINT AS humans_got_rebooted_gt0,
               ROUND(100.0 * SUM(CASE WHEN p.got_rebooted > 0 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2) AS pct_got_rebooted_gt0,
               SUM(CASE WHEN p.deaths > 1 THEN 1 ELSE 0 END)::BIGINT AS humans_deaths_gt1,
               ROUND(100.0 * SUM(CASE WHEN p.deaths > 1 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2) AS pct_deaths_gt1,
               SUM(CASE WHEN p.reboot_counter > 0 OR p.deaths > 1 THEN 1 ELSE 0 END)::BIGINT AS humans_reboot_or_deaths_gt1,
               ROUND(100.0 * SUM(CASE WHEN p.reboot_counter > 0 OR p.deaths > 1 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2) AS pct_reboot_or_deaths_gt1,
               SUM(p.deaths)::BIGINT AS sum_deaths,
               SUM(p.knocks)::BIGINT AS sum_knocks,
               SUM(p.eliminations)::BIGINT AS sum_elims
        FROM players p
        JOIN matches m USING (match_id)
        WHERE m.playlist IS NOT NULL
          AND NOT p.is_bot
        GROUP BY 1
        ORDER BY matches DESC, mode_family
    """).df()

    standard_vs_reload = mode_respawn_humans[
        mode_respawn_humans["mode_family"].isin(["Standard BR", "Reload (ForbiddenFruit)"])
    ].reset_index(drop=True)

    return {
        "fights_split": fights_split,
        "fights_pair_summary": fights_pair_summary,
        "damage_events_split": damage_events_split,
        "killfeed_elims_split": killfeed_elims_split,
        "killfeed_elims_by_role": killfeed_elims_by_role,
        "standard_vs_reload": standard_vs_reload,
        "mode_respawn_all_br": mode_respawn_humans,
    }


def get_prematch_and_storm_checks(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Check pre-match/bus positions, speed spikes, storm phase coverage, and weapon_stats coverage."""
    prematch_pos = con.execute("""
        SELECT COUNT(*)::BIGINT AS total_br_positions,
               COUNT(*) FILTER (WHERE m.match_start_time IS NOT NULL)::BIGINT AS pos_in_matches_with_mst,
               COUNT(*) FILTER (WHERE m.match_start_time IS NULL)::BIGINT AS pos_in_matches_null_mst,
               COUNT(*) FILTER (WHERE m.match_start_time IS NOT NULL AND pos.t < m.match_start_time)::BIGINT AS pos_before_mst,
               ROUND(100.0 * COUNT(*) FILTER (WHERE m.match_start_time IS NOT NULL AND pos.t < m.match_start_time)
                     / NULLIF(COUNT(*) FILTER (WHERE m.match_start_time IS NOT NULL), 0), 3) AS pct_before_mst_of_mst_matches,
               COUNT(DISTINCT pos.match_id) FILTER (WHERE m.match_start_time IS NOT NULL AND pos.t < m.match_start_time)::BIGINT AS matches_with_pre_mst,
               ROUND(MIN(pos.t) FILTER (WHERE m.match_start_time IS NOT NULL AND pos.t < m.match_start_time), 3) AS min_pre_mst_t,
               ROUND(MAX(m.match_start_time), 2) AS max_mst,
               COUNT(*) FILTER (WHERE pos.flags_str LIKE '%SkydivingFromBus%')::BIGINT AS skydiving_from_bus_rows,
               ROUND(100.0 * COUNT(*) FILTER (WHERE pos.flags_str LIKE '%SkydivingFromBus%') / NULLIF(COUNT(*), 0), 2) AS pct_skydiving_from_bus,
               COUNT(DISTINCT pos.match_id) FILTER (WHERE pos.flags_str LIKE '%SkydivingFromBus%')::BIGINT AS skydiving_from_bus_matches,
               COUNT(*) FILTER (WHERE pos.flags_str LIKE '%SkydivingFromBus%' AND m.match_start_time IS NOT NULL AND pos.t < m.match_start_time)::BIGINT AS skydiving_from_bus_pre_mst,
               COUNT(*) FILTER (WHERE pos.is_skydiving)::BIGINT AS is_skydiving_rows,
               COUNT(*) FILTER (WHERE pos.speed_ms > 50.0)::BIGINT AS speed_ms_gt_50_rows,
               ROUND(100.0 * COUNT(*) FILTER (WHERE pos.speed_ms > 50.0) / NULLIF(COUNT(*), 0), 2) AS pct_speed_ms_gt_50,
               ROUND(MAX(pos.speed_ms), 2) AS max_speed_ms
        FROM positions pos
        JOIN matches m USING (match_id)
        WHERE m.playlist IS NOT NULL
    """).df()

    step_spikes = con.execute("""
        WITH steps AS (
            SELECT pos.match_id,
                   pos.player_uid,
                   pos.t - LAG(pos.t) OVER (PARTITION BY pos.match_id, pos.player_uid ORDER BY pos.t) AS dt,
                   SQRT(
                       POWER(pos.x - LAG(pos.x) OVER (PARTITION BY pos.match_id, pos.player_uid ORDER BY pos.t), 2)
                     + POWER(pos.y - LAG(pos.y) OVER (PARTITION BY pos.match_id, pos.player_uid ORDER BY pos.t), 2)
                   ) / 100.0 AS dist2d_m
            FROM positions pos
            JOIN matches m USING (match_id)
            WHERE m.playlist IS NOT NULL
        )
        SELECT COUNT(*) FILTER (WHERE dt IS NOT NULL)::BIGINT AS total_steps,
               COUNT(*) FILTER (WHERE dt <= 0)::BIGINT AS dt_le_0_steps,
               COUNT(*) FILTER (WHERE dt > 0 AND dist2d_m / dt > 100.0)::BIGINT AS step_2d_gt_100_ms,
               ROUND(100.0 * COUNT(*) FILTER (WHERE dt > 0 AND dist2d_m / dt > 100.0)
                     / NULLIF(COUNT(*) FILTER (WHERE dt IS NOT NULL), 0), 3) AS pct_step_2d_gt_100_ms,
               COUNT(*) FILTER (WHERE dt > 0 AND dt <= 5.0 AND dist2d_m / dt > 100.0)::BIGINT AS step_2d_gt_100_inseg_dt_le_5s,
               COUNT(*) FILTER (WHERE dt > 5.0 AND dist2d_m / dt > 100.0)::BIGINT AS step_2d_gt_100_gap_dt_gt_5s,
               COUNT(*) FILTER (WHERE dt > 0 AND dist2d_m / dt > 500.0)::BIGINT AS step_2d_gt_500_ms,
               ROUND(MAX(CASE WHEN dt > 0 THEN dist2d_m / dt END), 1) AS max_step_2d_ms
        FROM steps
    """).df()

    storm_raw = con.execute("""
        SELECT CASE
                   WHEN storm_phase_count = 0 THEN '0'
                   WHEN storm_phase_count BETWEEN 1 AND 3 THEN '1-3'
                   WHEN storm_phase_count BETWEEN 4 AND 6 THEN '4-6'
                   ELSE '7+'
               END AS storm_phase_bucket,
               COUNT(*)::BIGINT AS matches,
               ROUND(100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER (), 0), 1) AS pct_matches,
               ROUND(MIN(length_sec), 1) AS min_length_sec,
               ROUND(QUANTILE_CONT(length_sec, 0.50), 1) AS median_length_sec,
               ROUND(MAX(length_sec), 1) AS max_length_sec,
               SUM(CASE WHEN length_sec < 120.0 THEN 1 ELSE 0 END)::BIGINT AS stubs_lt_120s
        FROM matches
        WHERE playlist IS NOT NULL
        GROUP BY 1
    """).df()
    sp_order = ["0", "1-3", "4-6", "7+"]
    storm_phase_buckets = (
        storm_raw.set_index("storm_phase_bucket")
        .reindex(sp_order)
        .fillna({"matches": 0, "pct_matches": 0.0, "stubs_lt_120s": 0})
        .reset_index()
    )
    storm_phase_buckets["matches"] = storm_phase_buckets["matches"].astype("int64")
    storm_phase_buckets["stubs_lt_120s"] = storm_phase_buckets["stubs_lt_120s"].astype("int64")

    human_pos_storm_coverage = con.execute("""
        WITH m_bounds AS (
            SELECT match_id,
                   MIN(start_t) AS first_storm_start_t,
                   MAX(end_t) AS last_storm_end_t
            FROM storm_phases
            GROUP BY match_id
        )
        SELECT COUNT(*)::BIGINT AS total_human_positions,
               SUM(CASE WHEN mb.first_storm_start_t IS NULL THEN 1 ELSE 0 END)::BIGINT AS in_0_storm_matches,
               SUM(CASE WHEN pos.t >= mb.first_storm_start_t AND pos.t <= mb.last_storm_end_t THEN 1 ELSE 0 END)::BIGINT AS within_storm_window_count,
               ROUND(100.0 * SUM(CASE WHEN pos.t >= mb.first_storm_start_t AND pos.t <= mb.last_storm_end_t THEN 1 ELSE 0 END)
                     / NULLIF(COUNT(*), 0), 2) AS pct_within_storm_window,
               ROUND(100.0 * SUM(CASE WHEN pos.t >= mb.first_storm_start_t AND pos.t <= mb.last_storm_end_t THEN 1 ELSE 0 END)
                     / NULLIF(SUM(CASE WHEN mb.first_storm_start_t IS NOT NULL THEN 1 ELSE 0 END), 0), 2) AS pct_within_window_of_storm_matches,
               SUM(CASE WHEN pos.t >= mb.first_storm_start_t THEN 1 ELSE 0 END)::BIGINT AS at_or_after_first_storm_count,
               ROUND(100.0 * SUM(CASE WHEN pos.t >= mb.first_storm_start_t THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 2) AS pct_at_or_after_first_storm,
               SUM(CASE WHEN pos.t < mb.first_storm_start_t THEN 1 ELSE 0 END)::BIGINT AS before_first_storm_count,
               SUM(CASE WHEN pos.t > mb.last_storm_end_t THEN 1 ELSE 0 END)::BIGINT AS after_last_storm_count
        FROM positions pos
        JOIN matches m USING (match_id)
        LEFT JOIN m_bounds mb USING (match_id)
        WHERE m.playlist IS NOT NULL
          AND NOT pos.is_bot
    """).df()

    weapon_stats_coverage = con.execute("""
        WITH ws_player AS (
            SELECT w.match_id,
                   w.player_uid,
                   SUM(w.shots_fired) AS ws_shots,
                   SUM(w.hits) AS ws_hits
            FROM weapon_stats w
            JOIN matches m USING (match_id)
            WHERE m.playlist IS NOT NULL
            GROUP BY 1, 2
        )
        SELECT COUNT(*)::BIGINT AS total_humans,
               SUM(CASE WHEN p.shots_fired > 0 THEN 1 ELSE 0 END)::BIGINT AS humans_players_shots_gt0,
               ROUND(100.0 * SUM(CASE WHEN p.shots_fired > 0 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 1) AS pct_players_shots_gt0,
               SUM(CASE WHEN COALESCE(ws.ws_shots, 0) > 0 THEN 1 ELSE 0 END)::BIGINT AS humans_ws_shots_gt0,
               ROUND(100.0 * SUM(CASE WHEN COALESCE(ws.ws_shots, 0) > 0 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 1) AS pct_ws_shots_gt0,
               SUM(COALESCE(ws.ws_shots, 0))::BIGINT AS total_human_ws_shots,
               SUM(COALESCE(ws.ws_hits, 0))::BIGINT AS total_human_ws_hits,
               ROUND(100.0 * SUM(COALESCE(ws.ws_hits, 0)) / NULLIF(SUM(COALESCE(ws.ws_shots, 0)), 0), 2) AS overall_human_acc_pct
        FROM players p
        JOIN matches m USING (match_id)
        LEFT JOIN ws_player ws USING (match_id, player_uid)
        WHERE m.playlist IS NOT NULL
          AND NOT p.is_bot
    """).df()

    top_10_weapon_classes = con.execute("""
        SELECT w.weapon_class,
               SUM(w.shots_fired)::BIGINT AS shots_fired,
               SUM(w.hits)::BIGINT AS hits,
               ROUND(100.0 * SUM(w.hits) / NULLIF(SUM(w.shots_fired), 0), 2) AS accuracy_pct,
               COUNT(DISTINCT w.weapon_item)::BIGINT AS distinct_items,
               COUNT(DISTINCT w.match_id || '|' || w.player_uid)::BIGINT AS player_match_rows,
               COUNT(DISTINCT w.match_id)::BIGINT AS matches
        FROM weapon_stats w
        JOIN matches m USING (match_id)
        WHERE m.playlist IS NOT NULL
          AND NOT w.is_bot
        GROUP BY w.weapon_class
        ORDER BY shots_fired DESC
        LIMIT 10
    """).df()

    top_10_weapon_items = con.execute("""
        SELECT w.weapon_class,
               w.weapon_item,
               SUM(w.shots_fired)::BIGINT AS shots_fired,
               SUM(w.hits)::BIGINT AS hits,
               ROUND(100.0 * SUM(w.hits) / NULLIF(SUM(w.shots_fired), 0), 2) AS accuracy_pct,
               COUNT(DISTINCT w.match_id || '|' || w.player_uid)::BIGINT AS player_match_rows,
               COUNT(DISTINCT w.match_id)::BIGINT AS matches
        FROM weapon_stats w
        JOIN matches m USING (match_id)
        WHERE m.playlist IS NOT NULL
          AND NOT w.is_bot
        GROUP BY w.weapon_class, w.weapon_item
        ORDER BY shots_fired DESC
        LIMIT 10
    """).df()

    return {
        "prematch_and_skydiving": prematch_pos,
        "step_speed_spikes": step_spikes,
        "storm_phase_buckets": storm_phase_buckets,
        "human_pos_storm_coverage": human_pos_storm_coverage,
        "weapon_stats_coverage": weapon_stats_coverage,
        "top_10_weapon_classes": top_10_weapon_classes,
        "top_10_weapon_items": top_10_weapon_items,
    }


def run_full_audit(
    con: duckdb.DuckDBPyConnection,
    parquet_dir: Path | str | None = DEFAULT_PARQUET_DIR,
) -> dict[str, Any]:
    """Execute all 7 audit modules and return a nested dictionary of DataFrames and summaries."""
    return {
        "ingest_summary": get_ingest_summary(con, parquet_dir=parquet_dir),
        "match_cohorts": get_match_cohorts(con),
        "repeat_players": get_repeat_players(con),
        "relevancy_coverage": get_relevancy_coverage(con),
        "censoring_stats": get_censoring_stats(con),
        "combat_bot_split": get_combat_bot_split(con),
        "prematch_and_storm_checks": get_prematch_and_storm_checks(con),
    }


def _print_section(title: str) -> None:
    print("\n" + "=" * 96)
    print(title)
    print("=" * 96)


def _print_df(subtitle: str, df: pd.DataFrame) -> None:
    print(f"\n--- {subtitle} ---")
    if df.empty:
        print("(no rows)")
    else:
        print(df.to_string(index=False))


def print_audit_report(audit: dict[str, Any]) -> None:
    """Pretty-print all audit sections to stdout."""
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 90)

    _print_section("1. INGESTION SUMMARY & TABLE PARITY")
    ing = audit["ingest_summary"]
    _print_df("ingest_manifest status counts", ing["status_counts"])
    _print_df("non-ok manifest entries", ing["non_ok_files"])
    _print_df("DuckDB vs Parquet table counts", ing["table_counts"])

    _print_section("2. MATCH COHORTS, LENGTHS, PLACEMENTS, STORMS & VERSIONS")
    mc = audit["match_cohorts"]
    _print_df("98 ok matches by cohort", mc["cohort_summary"])
    _print_df("96 BR length_sec summary (all vs >=120s)", mc["br_length_summary"])
    _print_df("BR stub (<120s) or NULL owner_placement matches", mc["stub_matches"][[
        "match_id", "cohort", "length_sec", "owner_placement", "human_count",
        "bot_count", "storm_phase_count", "fight_count", "position_sample_count"
    ]])
    _print_df("96 BR owner_placement buckets", mc["placement_buckets"])
    _print_df("96 BR storm_phase_count distribution", mc["storm_phase_counts"])
    _print_df("fortnite_version counts", mc["fortnite_versions"])

    _print_section("3. REPEAT HUMAN PLAYERS (96 BR)")
    rp = audit["repeat_players"]
    print(f"\nDistinct human epic_ids across 96 BR matches: {rp['distinct_human_epic_ids']}")
    _print_df("Players overview (human vs bot)", rp["overview"])
    _print_df("Matches played per human epic_id (1, 2, 3-5, 6+)", rp["human_frequency_dist"])
    _print_df("Matches played per bot epic_id (1, 2, 3-5, 6+)", rp["bot_frequency_dist"])
    _print_df("Top 15 most frequent human players", rp["top_15_humans"])

    _print_section("4. NETWORK RELEVANCY COVERAGE & CONTINUITY BREAKS (96 BR)")
    rc = audit["relevancy_coverage"]
    _print_df("Coverage & continuity breaks by role (all_96_br)", rc["by_role_all_br"])
    _print_df("Coverage & continuity breaks by role (non_stub_br_ge120s)", rc["by_role_non_stub"])
    _print_df("Human vs Bot summary (both scopes)", rc["human_vs_bot"])

    _print_section("5. RIGHT-CENSORING OF ENEMY HUMANS (96 BR)")
    cs = audit["censoring_stats"]
    _print_df("Enemy human censoring by owner outcome (all_96_br)", cs["by_outcome_all_br"])
    _print_df("Enemy human censoring by owner outcome (non_stub_br_ge120s)", cs["by_outcome_non_stub"])
    _print_df("Non-Win (owner_placement > 1) enemy human crosstab", cs["non_win_crosstab"])

    _print_section("6. COMBAT BOT SPLIT & STANDARD BR VS RELOAD (96 BR)")
    cb = audit["combat_bot_split"]
    _print_df("fights breakdown by (player_is_bot, opponent_is_bot, outcome)", cb["fights_split"])
    _print_df("fights pair summary", cb["fights_pair_summary"])
    _print_df("damage_events breakdown by (attacker_is_bot, victim_is_bot)", cb["damage_events_split"])
    _print_df("killfeed eliminations raw (killer_is_bot, victim_is_bot)", cb["killfeed_elims_split"])
    _print_df("killfeed eliminations by cleaned killer_role -> victim_role", cb["killfeed_elims_by_role"])
    _print_df("Standard BR vs Reload (ForbiddenFruit) human respawns/deaths", cb["standard_vs_reload"])
    _print_df("All BR mode families human respawns/deaths", cb["mode_respawn_all_br"])

    _print_section("7. PRE-MATCH, SKYDIVING, SPEED SPIKES, STORM & WEAPON CHECKS (96 BR)")
    ps = audit["prematch_and_storm_checks"]
    _print_df("Pre-match positions, SkydivingFromBus & speed_ms > 50", ps["prematch_and_skydiving"])
    _print_df("Consecutive 2D step speed spikes (> 100 m/s)", ps["step_speed_spikes"])
    _print_df("storm_phases bucket distribution (0, 1-3, 4-6, 7+)", ps["storm_phase_buckets"])
    _print_df("Human positions falling within [min(start_t), max(end_t)]", ps["human_pos_storm_coverage"])
    _print_df("weapon_stats human coverage", ps["weapon_stats_coverage"])
    _print_df("Top 10 weapon_classes by human shots_fired", ps["top_10_weapon_classes"])
    _print_df("Top 10 weapon_items by human shots_fired", ps["top_10_weapon_items"])


def _df_json_ready(obj: Any) -> Any:
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    if isinstance(obj, dict):
        return {k: _df_json_ready(v) for k, v in obj.items()}
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Fortnite DuckDB data coverage & quality audit.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to fortnite.duckdb")
    parser.add_argument("--parquet-dir", type=Path, default=DEFAULT_PARQUET_DIR, help="Path to parquet directory")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of formatted tables")
    args = parser.parse_args()

    con = connect_db(args.db, read_only=True)
    try:
        audit = run_full_audit(con, parquet_dir=args.parquet_dir)
    finally:
        con.close()

    if args.json:
        print(json.dumps(_df_json_ready(audit), indent=2, default=str))
    else:
        print_audit_report(audit)


if __name__ == "__main__":
    main()
