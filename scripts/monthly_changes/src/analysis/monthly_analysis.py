"""
Havi aggregáció és formaingadozás elemzése (I. fejezet).
Minden naptári hónap külön marad, kötelező elemszám (n) és
maximálisan elérhető pontszám (3*n) jelöléssel.
n < 3 mérkőzés esetén a havi szórás NA.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Csapat × hónap szintű aggregáció per 90 / per meccs mutatókkal."""
    grouped = df.groupby(["Team", "YearMonth"], as_index=False).agg(
        Matches=("gameId", "count"),
        TotalPoints=("Points", "sum"),
        PPM=("Points", "mean"),
        xPTS_per_Match=("xPTS_Poisson", "mean"),
        GoalsFor_per90=("GoalsFor_per90", "mean"),
        GoalsAgainst_per90=("GoalsAgainst_per90", "mean"),
        GoalDiff_per90=("GoalDiff", "mean"),
        xG_per90=("xG_per90", "mean"),
        xGA_per90=("xGA_per90", "mean"),
        xGDiff_per90=("xGDiff", "mean"),
        xGOTDiff_per90=("xGOTDiff", "mean"),
        xPVDiff_per90=("xPVDiff", "mean"),
        Goals_minus_xG=("Goals_minus_xG", "mean"),
        GA_minus_xGA=("GA_minus_xGA", "mean"),
        Points_minus_xPTS=("Points_minus_xPTS", "mean"),
        Poss_Avg=("Poss%", "mean"),
        DirectSpeed_Avg=("DirectSpeed", "mean"),
        FieldTilt_Avg=("FldTilt", "mean"),
        PPDA_Avg=("PPDA", "mean"),
        Shots_per90=("Shots_per90", "mean"),
        TouchOpBox_per90=("TouchOpBox_per90", "mean"),
        Opp_PPM_Diff_Avg=("Opp_PPM_Diff_STD", "mean"),
        Pts_Vol_Month=("Points", lambda s: s.std(ddof=1) if len(s) >= 3 else np.nan),
        xGDiff_Vol_Month=("xGDiff", lambda s: s.std(ddof=1) if len(s) >= 3 else np.nan),
        GoalDiff_Vol_Month=("GoalDiff", lambda s: s.std(ddof=1) if len(s) >= 3 else np.nan),
    )

    grouped["MaxPoints"] = grouped["Matches"] * 3
    grouped["Points_Pct"] = grouped["TotalPoints"] / grouped["MaxPoints"] * 100.0
    grouped["LowSampleFlag"] = grouped["Matches"] < 3

    grouped = grouped.sort_values(["Team", "YearMonth"]).reset_index(drop=True)
    grouped["Delta_PPM"] = grouped.groupby("Team")["PPM"].diff()
    grouped["Delta_xGDiff"] = grouped.groupby("Team")["xGDiff_per90"].diff()
    grouped["Delta_xPTS"] = grouped.groupby("Team")["xPTS_per_Match"].diff()
    return grouped


def get_top_swings(monthly_df: pd.DataFrame, min_matches: int = 3) -> dict[str, pd.DataFrame]:
    """Azonosítja a legnagyobb pozitív és negatív havi formafordulókat (n >= min_matches)."""
    valid = monthly_df.copy()
    valid["PrevMatches"] = valid.groupby("Team")["Matches"].shift(1)
    valid = valid[(valid["Matches"] >= min_matches) & (valid["PrevMatches"] >= min_matches)].dropna(subset=["Delta_PPM"])

    pos = valid.sort_values("Delta_PPM", ascending=False).head(5)[
        ["Team", "YearMonth", "Matches", "PPM", "Delta_PPM", "xGDiff_per90", "Delta_xGDiff"]
    ]
    neg = valid.sort_values("Delta_PPM", ascending=True).head(5)[
        ["Team", "YearMonth", "Matches", "PPM", "Delta_PPM", "xGDiff_per90", "Delta_xGDiff"]
    ]
    return {"positive": pos, "negative": neg}
