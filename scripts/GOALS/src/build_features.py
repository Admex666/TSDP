"""Feature engineering pipeline for GOALS match analytics.

Reads match, team_match_stats, match_lineups, players, and optional match_events
tables from ``goals_analytics.db``, enriches sparse top-level columns from
``raw_metrics_json``, computes derived tactical/performance features and
team-vs-opponent differentials, and writes ``modeling_dataset.csv`` (or parquet).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_DB_PATH = DATA_DIR / "goals_analytics.db"
DEFAULT_OUTPUT_PATH = DATA_DIR / "modeling_dataset.csv"


def _safe_div(numerator: pd.Series, denominator: pd.Series, fill_value: float = 0.0) -> pd.Series:
    """Divide two Series safely, returning ``fill_value`` when denominator is 0 or NaN."""
    num = pd.to_numeric(numerator, errors="coerce")
    den = pd.to_numeric(denominator, errors="coerce")
    result = np.where((den.notna()) & (den != 0), num / den, fill_value)
    return pd.Series(result, index=numerator.index, dtype="float64")


def _extract_raw_metric(raw_json: str | None, *keys: str) -> float | None:
    """Safely traverse nested keys inside ``raw_metrics_json``."""
    if not raw_json:
        return None
    try:
        cur: Any = json.loads(raw_json)
    except (TypeError, json.JSONDecodeError):
        return None
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    if cur is None:
        return None
    try:
        return float(cur)
    except (TypeError, ValueError):
        return None


def _load_team_stats(conn: sqlite3.Connection) -> pd.DataFrame:
    """Load ``team_match_stats`` and backfill sparse columns from ``raw_metrics_json``."""
    df = pd.read_sql_query("SELECT * FROM team_match_stats", conn)
    if df.empty:
        return df

    raw_series = df.get("raw_metrics_json", pd.Series([None] * len(df), index=df.index))

    json_fallbacks: dict[str, tuple[str, ...]] = {
        "xg": ("shooting", "expected_goals"),
        "xt_pass": ("threat", "expected_threat_pass"),
        "xt_carry": ("threat", "expected_threat_carrying"),
        "pass_completion_pct": ("passing_network", "metrics", "pass_completion_pct"),
        "progressive_passes_completed": ("passing", "progressive_passes_completed"),
        "counterpress_recoveries": ("territory", "counterpress_recoveries"),
        "avg_recovery_time_seconds": ("territory", "avg_recovery_time_seconds"),
    }

    for col, path in json_fallbacks.items():
        extracted = raw_series.map(lambda s, p=path: _extract_raw_metric(s, *p))
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(extracted)
        else:
            df[col] = extracted

    # Additional playstyle metrics available in raw_metrics_json
    extra_json_metrics: dict[str, tuple[str, ...]] = {
        "possession_seconds": ("possession", "seconds"),
        "verticality_pct": ("passing_network", "metrics", "verticality_pct"),
        "avg_link_length": ("passing_network", "metrics", "avg_link_length"),
        "tilt_pct": ("territory", "tilt_pct"),
        "touches_in_opp_box": ("territory", "touches_in_opp_box"),
        "final_third_entries": ("territory", "final_third_entries"),
        "box_entries": ("territory", "box_entries"),
        "recoveries_total": ("territory", "recoveries_total"),
        "big_chances": ("shooting", "big_chances"),
        "shot_creating_actions": ("shooting", "shot_creating_actions"),
        "key_passes": ("passing", "key_passes"),
        "through_balls_completed": ("passing", "through_balls_completed"),
        "forward_passes_completed": ("passing", "forward_passes_completed"),
        "counter_attacks": ("transition", "counter_attacks"),
        "direct_attack_speed": ("transition", "direct_attack_speed"),
        "expected_assists": ("expected_assists",),
    }
    for col, path in extra_json_metrics.items():
        df[col] = raw_series.map(lambda s, p=path: _extract_raw_metric(s, *p))

    # Fallback pass_completion_pct from passes_completed / passes_attempted if still missing
    computed_pc = _safe_div(df["passes_completed"], df["passes_attempted"], fill_value=np.nan) * 100.0
    df["pass_completion_pct"] = df["pass_completion_pct"].fillna(computed_pc)

    # Zero-shot matches may leave shots_on_target / shots_inside_box NULL
    zero_shots_mask = pd.to_numeric(df["shots_total"], errors="coerce").fillna(0) == 0
    for shot_col in ("shots_on_target", "shots_inside_box"):
        df[shot_col] = pd.to_numeric(df[shot_col], errors="coerce")
        df.loc[zero_shots_mask & df[shot_col].isna(), shot_col] = 0.0

    return df.drop(columns=["raw_metrics_json"], errors="ignore")


def _parse_formation_parts(form_str: str | None) -> tuple[float, float, float]:
    """Parse formation string like '4-2-3-1' into (defenders, midfielders, attackers)."""
    if not form_str or not isinstance(form_str, str):
        return (np.nan, np.nan, np.nan)
    parts = [int(x) for x in form_str.strip().split("-") if x.isdigit()]
    if len(parts) < 2:
        return (np.nan, np.nan, np.nan)
    return (float(parts[0]), float(sum(parts[1:-1])), float(parts[-1]))


def _load_tactical_context(conn: sqlite3.Connection) -> pd.DataFrame:
    """Unpivot home/away tactical settings from ``matches`` into team-match rows."""
    matches = pd.read_sql_query("SELECT * FROM matches", conn)
    if matches.empty:
        return pd.DataFrame(columns=["match_id", "side", "formation", "defensive_depth", "build_up"])

    frames = []
    for side in ("home", "away"):
        parsed = matches[f"{side}_formation"].map(_parse_formation_parts)
        sub = pd.DataFrame(
            {
                "match_id": matches["match_id"],
                "side": side,
                "created_at": pd.to_numeric(matches.get("created_at"), errors="coerce"),
                "match_result": matches["match_result"],
                "formation": matches[f"{side}_formation"],
                "form_defenders": [p[0] for p in parsed],
                "form_midfielders": [p[1] for p in parsed],
                "form_attackers": [p[2] for p in parsed],
                "defensive_depth": pd.to_numeric(matches[f"{side}_defensive_depth"], errors="coerce"),
                "build_up": matches[f"{side}_build_up"],
            }
        )
        frames.append(sub)
    return pd.concat(frames, ignore_index=True)


def _load_squad_quality(conn: sqlite3.Connection) -> pd.DataFrame:
    """Aggregate squad quality attributes from ``match_lineups`` joined with ``players``.

    Uses starters (``is_starter = 1``) when present for a ``(match_id, side)``,
    and falls back to all available lineup entries if starter rows were not scraped.
    """
    query = """
    SELECT
        ml.match_id,
        ml.side,
        ml.is_starter,
        ml.position,
        COALESCE(ml.ovr, p.ovr) AS eff_ovr,
        ml.rating,
        p.pac,
        p.sho,
        p.pas,
        p.dri,
        p.def,
        p.phy
    FROM match_lineups ml
    LEFT JOIN players p ON ml.character_id = p.character_id
    """
    lineups = pd.read_sql_query(query, conn)
    if lineups.empty:
        return pd.DataFrame(
            columns=[
                "match_id",
                "side",
                "squad_ovr",
                "squad_pac",
                "squad_sho",
                "squad_pas",
                "squad_dri",
                "squad_def",
                "squad_phy",
                "squad_avg_rating",
                "lineup_count",
                "used_starter_rows",
            ]
        )

    # Identify (match_id, side) pairs that have starter rows
    starter_keys = set(
        lineups.loc[lineups["is_starter"] == 1, ["match_id", "side"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )

    is_pair_starter = lineups.apply(
        lambda r: (r["match_id"], r["side"]) in starter_keys, axis=1
    )
    filtered = lineups[(~is_pair_starter) | (lineups["is_starter"] == 1)].copy()

    wide_positions = {"WB", "FB", "LB", "RB", "WM", "LM", "RM", "WF", "LW", "RW"}
    central_mid_positions = {"DM", "CM", "AM"}
    striker_positions = {"CF", "ST"}

    agg = (
        filtered.groupby(["match_id", "side"], as_index=False)
        .agg(
            squad_ovr=("eff_ovr", "mean"),
            squad_pac=("pac", "mean"),
            squad_sho=("sho", "mean"),
            squad_pas=("pas", "mean"),
            squad_dri=("dri", "mean"),
            squad_def=("def", "mean"),
            squad_phy=("phy", "mean"),
            squad_avg_rating=("rating", "mean"),
            num_wide_players=("position", lambda s: int(s.isin(wide_positions).sum())),
            num_central_mids=("position", lambda s: int(s.isin(central_mid_positions).sum())),
            num_strikers=("position", lambda s: int(s.isin(striker_positions).sum())),
            lineup_count=("eff_ovr", "count"),
            used_starter_rows=("is_starter", lambda s: int((s == 1).any())),
        )
    )
    agg["formation_width_ratio"] = _safe_div(agg["num_wide_players"], agg["lineup_count"].clip(lower=1), fill_value=0.0)
    return agg


def _load_prematch_user_context(conn: sqlite3.Connection) -> pd.DataFrame:
    """Compute pre-match experience, win rate, recent form, and career rating per (match_id, side)."""
    try:
        tms = pd.read_sql_query("SELECT match_id, side, user_id FROM team_match_stats", conn)
        matches = pd.read_sql_query("SELECT match_id, created_at FROM matches", conn)
        hist = pd.read_sql_query("SELECT user_id, match_id, created_at, is_win FROM user_match_history", conn)
        ustats = pd.read_sql_query("SELECT user_id, matches_played, wins, skill_rating, rank FROM user_stats", conn)
    except sqlite3.Error:
        return pd.DataFrame(columns=["match_id", "side"])

    base = tms.merge(matches, on="match_id", how="left").merge(ustats, on="user_id", how="left")
    if hist.empty:
        return base[["match_id", "side"]].copy()

    hist_by_user = {
        uid: grp.sort_values("created_at")
        for uid, grp in hist.groupby("user_id")
    }

    rows = []
    for r in base.itertuples(index=False):
        uid = r.user_id
        ts = r.created_at
        pre_played, pre_wins, pre_wr, recent5_wr = np.nan, np.nan, np.nan, np.nan
        if uid in hist_by_user and pd.notna(ts):
            u_hist = hist_by_user[uid]
            prior = u_hist[u_hist["created_at"] < ts]
            later = u_hist[u_hist["created_at"] >= ts]
            # Prefer exact career matches_played minus later matches when available
            if pd.notna(r.matches_played):
                pre_played = float(max(0, int(r.matches_played) - len(later)))
                if pd.notna(r.wins):
                    pre_wins = float(max(0, int(r.wins) - int(later["is_win"].sum())))
                    pre_wr = pre_wins / pre_played if pre_played > 0 else np.nan
            else:
                pre_played = float(len(prior))
                pre_wins = float(prior["is_win"].sum())
                pre_wr = pre_wins / pre_played if pre_played > 0 else np.nan

            if len(prior) > 0:
                recent5_wr = float(prior.tail(5)["is_win"].mean())

        rows.append({
            "match_id": r.match_id,
            "side": r.side,
            "pre_match_played": pre_played,
            "pre_match_wins": pre_wins,
            "pre_match_win_rate": pre_wr,
            "pre_match_recent5_win_rate": recent5_wr,
            "user_skill_rating": r.skill_rating,
            "user_rank": r.rank,
        })
    return pd.DataFrame(rows)


def _load_event_summary(conn: sqlite3.Connection) -> pd.DataFrame:
    """Optionally aggregate event counts per (match_id, side) from ``match_events``."""
    try:
        events = pd.read_sql_query(
            """
            SELECT match_id, team AS side, COUNT(*) AS event_count
            FROM match_events
            WHERE team IN ('home', 'away')
            GROUP BY match_id, team
            """,
            conn,
        )
        return events
    except sqlite3.Error:
        return pd.DataFrame(columns=["match_id", "side", "event_count"])


def _add_derived_and_differential_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-team derived ratios and team-minus-opponent differentials."""
    df = df.copy()

    # Derived shooting & threat ratios
    df["shots_inside_box_ratio"] = _safe_div(df["shots_inside_box"], df["shots_total"], fill_value=0.0)
    df["xg_per_shot"] = _safe_div(df["xg"], df["shots_total"], fill_value=0.0)
    df["shot_accuracy"] = _safe_div(df["shots_on_target"], df["shots_total"], fill_value=0.0)
    df["xt_total"] = pd.to_numeric(df["xt_pass"], errors="coerce").fillna(0.0) + pd.to_numeric(
        df["xt_carry"], errors="coerce"
    ).fillna(0.0)
    df["xt_pass_share"] = _safe_div(df["xt_pass"], df["xt_total"], fill_value=0.5)
    df["pass_progressiveness"] = _safe_div(
        df["progressive_passes_completed"], df["passes_completed"], fill_value=0.0
    )
    df["defensive_actions"] = pd.to_numeric(df["tackles_successful"], errors="coerce").fillna(0.0) + pd.to_numeric(
        df["interceptions"], errors="coerce"
    ).fillna(0.0)
    df["is_home"] = (df["side"] == "home").astype(int)

    # Self-join on match_id to get opponent metrics (home <-> away)
    opp_cols = [
        "match_id",
        "side",
        "score",
        "xg",
        "possession_pct",
        "possession_seconds",
        "xt_total",
        "shots_total",
        "pass_completion_pct",
        "defensive_depth",
        "squad_ovr",
        "squad_pac",
        "squad_sho",
        "squad_pas",
        "squad_dri",
        "squad_def",
        "squad_phy",
        "defensive_actions",
        "pre_match_played",
        "pre_match_win_rate",
        "user_skill_rating",
        "num_wide_players",
    ]
    opp = df[opp_cols].copy()
    opp["side"] = np.where(opp["side"] == "home", "away", "home")
    opp = opp.rename(columns={c: f"opp_{c}" for c in opp_cols if c not in ("match_id", "side")})

    df = df.merge(opp, on=["match_id", "side"], how="left")

    # Tempo, efficiency, and playstyle ratio features
    poss_min = pd.to_numeric(df["possession_seconds"], errors="coerce") / 60.0
    opp_poss_min = pd.to_numeric(df["opp_possession_seconds"], errors="coerce") / 60.0
    match_min = poss_min + opp_poss_min
    shots_denom = pd.to_numeric(df["shots_total"], errors="coerce").clip(lower=1.0)
    passes_comp_denom = pd.to_numeric(df["passes_completed"], errors="coerce").clip(lower=1.0)

    df["passes_per_min_possession"] = _safe_div(df["passes_attempted"], poss_min, fill_value=np.nan)
    df["passes_per_match_min"] = _safe_div(df["passes_attempted"], match_min, fill_value=np.nan)
    df["passes_per_shot"] = _safe_div(df["passes_attempted"], shots_denom, fill_value=np.nan)
    df["prog_passes_per_shot"] = _safe_div(df["progressive_passes_completed"], shots_denom, fill_value=np.nan)
    df["xt_per_pass"] = _safe_div(df["xt_pass"], passes_comp_denom, fill_value=np.nan)
    df["xt_per_possession_min"] = _safe_div(df["xt_total"], poss_min, fill_value=np.nan)
    df["shots_per_possession_min"] = _safe_div(df["shots_total"], poss_min, fill_value=np.nan)
    df["xg_per_possession_min"] = _safe_div(df["xg"], poss_min, fill_value=np.nan)
    df["def_actions_per_opp_poss_min"] = _safe_div(df["defensive_actions"], opp_poss_min, fill_value=np.nan)
    df["counter_attack_share"] = _safe_div(df["counter_attacks"], shots_denom, fill_value=0.0)

    # Relative team - opponent differentials
    df["xg_diff"] = df["xg"] - df["opp_xg"]
    df["possession_diff"] = df["possession_pct"] - df["opp_possession_pct"]
    df["xt_total_diff"] = df["xt_total"] - df["opp_xt_total"]
    df["shots_diff"] = df["shots_total"] - df["opp_shots_total"]
    df["pass_completion_diff"] = df["pass_completion_pct"] - df["opp_pass_completion_pct"]
    df["defensive_depth_diff"] = df["defensive_depth"] - df["opp_defensive_depth"]
    df["ovr_diff"] = df["squad_ovr"] - df["opp_squad_ovr"]
    df["pac_diff"] = df["squad_pac"] - df["opp_squad_pac"]
    df["sho_diff"] = df["squad_sho"] - df["opp_squad_sho"]
    df["pas_diff"] = df["squad_pas"] - df["opp_squad_pas"]
    df["dri_diff"] = df["squad_dri"] - df["opp_squad_dri"]
    df["def_diff"] = df["squad_def"] - df["opp_squad_def"]
    df["phy_diff"] = df["squad_phy"] - df["opp_squad_phy"]
    df["defensive_actions_diff"] = df["defensive_actions"] - df["opp_defensive_actions"]
    df["pre_match_played_diff"] = df["pre_match_played"] - df["opp_pre_match_played"]
    df["pre_match_win_rate_diff"] = df["pre_match_win_rate"] - df["opp_pre_match_win_rate"]
    df["skill_rating_diff"] = df["user_skill_rating"] - df["opp_user_skill_rating"]
    df["wide_players_diff"] = df["num_wide_players"] - df["opp_num_wide_players"]

    # Ensure goal_diff is consistent if missing
    if "goal_diff" not in df.columns or df["goal_diff"].isna().any():
        computed_gd = df["score"] - df["opp_score"]
        df["goal_diff"] = df["goal_diff"].fillna(computed_gd) if "goal_diff" in df.columns else computed_gd

    return df


def build_modeling_dataset(db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Build the complete team-match modeling DataFrame from ``goals_analytics.db``."""
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    with sqlite3.connect(db_path) as conn:
        team_stats = _load_team_stats(conn)
        if team_stats.empty:
            return team_stats

        tactics = _load_tactical_context(conn)
        squad = _load_squad_quality(conn)
        events = _load_event_summary(conn)
        prematch = _load_prematch_user_context(conn)

    df = (
        team_stats.merge(tactics, on=["match_id", "side"], how="left")
        .merge(squad, on=["match_id", "side"], how="left")
        .merge(events, on=["match_id", "side"], how="left")
        .merge(prematch, on=["match_id", "side"], how="left")
    )
    df = _add_derived_and_differential_features(df)
    return df.sort_values(["match_id", "side"]).reset_index(drop=True)


def save_dataset(df: pd.DataFrame, output_path: Path | str = DEFAULT_OUTPUT_PATH) -> Path:
    """Save the modeling DataFrame to CSV or Parquet based on file suffix."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".parquet":
        df.to_parquet(out, index=False)
    else:
        df.to_csv(out, index=False)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build GOALS playstyle modeling dataset.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Path to goals_analytics.db")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output file path (.csv or .parquet)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = build_modeling_dataset(args.db)
    out_path = save_dataset(df, args.output)
    print(f"Built modeling dataset: {len(df)} team-match rows, {df.shape[1]} columns -> {out_path}")
    if not df.empty:
        print(
            f"Matches: {df['match_id'].nunique()}, "
            f"Wins: {int(df['is_win'].sum())}, "
            f"Avg OVR: {df['squad_ovr'].mean():.2f}, "
            f"Avg xG: {df['xg'].mean():.2f}"
        )


if __name__ == "__main__":
    main()
