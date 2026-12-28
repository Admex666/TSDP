"""
Volatilitási mutatók és kompozit Performance Volatility Index számítása.
1. Points Volatility (pont/meccs szórás)
2. xG Diff Volatility (xG-diff szórás)
3. Goals Diff Volatility (gólkülönbség szórás)
Időablakok: Havi volatilitás (n < 3 esetén NA) és Rolling 5 (és Rolling 10) volatilitás.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_rolling_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """Kiszámítja a mérkőzésszintű Rolling 5 és Rolling 10 átlagokat és szórásokat."""
    df = df.sort_values(["Team", "Date", "gameId"]).reset_index(drop=True).copy()

    for w in (5, 10):
        df[f"Roll{w}_PPM"] = df.groupby("Team")["Points"].transform(lambda s: s.rolling(w, min_periods=min(w, 3)).mean())
        df[f"Roll{w}_xGDiff"] = df.groupby("Team")["xGDiff"].transform(lambda s: s.rolling(w, min_periods=min(w, 3)).mean())
        df[f"Roll{w}_GoalDiff"] = df.groupby("Team")["GoalDiff"].transform(lambda s: s.rolling(w, min_periods=min(w, 3)).mean())
        df[f"Roll{w}_xPTS"] = df.groupby("Team")["xPTS_Poisson"].transform(lambda s: s.rolling(w, min_periods=min(w, 3)).mean())

        df[f"Roll{w}_Pts_Vol"] = df.groupby("Team")["Points"].transform(lambda s: s.rolling(w, min_periods=3).std(ddof=1))
        df[f"Roll{w}_xGDiff_Vol"] = df.groupby("Team")["xGDiff"].transform(lambda s: s.rolling(w, min_periods=3).std(ddof=1))
        df[f"Roll{w}_GoalDiff_Vol"] = df.groupby("Team")["GoalDiff"].transform(lambda s: s.rolling(w, min_periods=3).std(ddof=1))

    # EWMA trendek (span=5)
    df["EWMA5_PPM"] = df.groupby("Team")["Points"].transform(lambda s: s.ewm(span=5, adjust=False).mean())
    df["EWMA5_xGDiff"] = df.groupby("Team")["xGDiff"].transform(lambda s: s.ewm(span=5, adjust=False).mean())
    df["EWMA5_xPTS"] = df.groupby("Team")["xPTS_Poisson"].transform(lambda s: s.ewm(span=5, adjust=False).mean())

    return df


def compute_team_volatility_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Csapatonkénti szezonális átlagteljesítmény és volatilitási összefoglaló + Kompozit Index."""
    grp = df.groupby("Team", as_index=False).agg(
        Matches=("gameId", "count"),
        TotalPoints=("Points", "sum"),
        MaxPoints=("Points", lambda s: len(s) * 3),
        PPM=("Points", "mean"),
        xPTS_per_Match=("xPTS_Poisson", "mean"),
        xGDiff_per90=("xGDiff", "mean"),
        GoalDiff_per90=("GoalDiff", "mean"),
        Points_Vol=("Points", lambda s: s.std(ddof=1)),
        xGDiff_Vol=("xGDiff", lambda s: s.std(ddof=1)),
        GoalDiff_Vol=("GoalDiff", lambda s: s.std(ddof=1)),
    )
    grp["Points_Pct"] = grp["TotalPoints"] / grp["MaxPoints"] * 100.0

    # Kompozit Performance Volatility Index (standardizált dimenziók átlaga)
    for col, zcol in [("Points_Vol", "z_pts"), ("xGDiff_Vol", "z_xgd"), ("GoalDiff_Vol", "z_gd")]:
        std = grp[col].std(ddof=0)
        grp[zcol] = (grp[col] - grp[col].mean()) / (std if std > 0 else 1.0)

    grp["Osszesitett_Ingadozas"] = grp[["z_pts", "z_xgd", "z_gd"]].mean(axis=1)
    grp = grp.drop(columns=["z_pts", "z_xgd", "z_gd"])
    return grp.sort_values("Osszesitett_Ingadozas", ascending=False).reset_index(drop=True)
