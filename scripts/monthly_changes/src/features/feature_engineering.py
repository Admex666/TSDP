"""
Feature engineering modul:
- xPTS_Poisson (független Poisson-eloszlás, 0..10 gól tartomány, P_A + P_B = 3)
- Hatékonysági mutatók (Goals - xG, GA - xGA, xGOT - xG, Points - xPTS_Poisson)
- Terhelési mutatók (Rest Days, Matches Last 14 Days)
- Per 90 standardizálás (GM = 1 rögzítéssel)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson


def compute_xpts_poisson_pair(lam_home: float, lam_away: float, max_goals: int = 12) -> tuple[float, float]:
    """Kiszámítja a két csapat várható pontszámát független Poisson-eloszlással."""
    k = np.arange(0, max_goals + 1)
    p_h = poisson.pmf(k, max(lam_home, 1e-6))
    p_a = poisson.pmf(k, max(lam_away, 1e-6))
    # Normalizálás a csonkolási hiba elkerülésére
    p_h = p_h / p_h.sum()
    p_a = p_a / p_a.sum()

    mat = np.outer(p_h, p_a)
    p_home_win = float(np.tril(mat, k=-1).sum())
    p_draw = float(np.trace(mat))
    p_away_win = float(np.triu(mat, k=1).sum())

    xpts_home = 3.0 * p_home_win + 1.0 * p_draw
    xpts_away = 3.0 * p_away_win + 1.0 * p_draw
    return xpts_home, xpts_away


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Hozzáadja a számított metrikákat a mérkőzésszintű adatbázishoz."""
    df = df.copy()

    # xPTS_Poisson kiszámítása minden sorra (xG és xGA alapján)
    xpts_vals = []
    for xg_f, xg_a in zip(df["xG"], df["xGA"]):
        xpts_f, _ = compute_xpts_poisson_pair(float(xg_f), float(xg_a))
        xpts_vals.append(xpts_f)
    df["xPTS_Poisson"] = np.round(xpts_vals, 4)

    # Különbségi és hatékonysági mutatók (per 90 = per match, mivel GM = 1)
    df["GoalDiff"] = df["GoalsFor"] - df["GoalsAgainst"]
    df["xGDiff"] = df["xG"] - df["xGA"]
    df["xGOTDiff"] = df["xGOT"] - df["xGOTA"]
    df["xPVDiff"] = df["xPVAdded"] - df["xPVA"]

    df["Goals_minus_xG"] = df["GoalsFor"] - df["xG"]
    df["GA_minus_xGA"] = df["GoalsAgainst"] - df["xGA"]
    df["xGOT_minus_xG"] = df["xGOT"] - df["xG"]
    df["Points_minus_xPTS"] = df["Points"] - df["xPTS_Poisson"]

    # Per 90 mutatók explicit jelöléssel (GM = 1)
    minutes_factor = 1.0 / df["GM"].replace(0, np.nan)
    df["GoalsFor_per90"] = df["GoalsFor"] * minutes_factor
    df["GoalsAgainst_per90"] = df["GoalsAgainst"] * minutes_factor
    df["xG_per90"] = df["xG"] * minutes_factor
    df["xGA_per90"] = df["xGA"] * minutes_factor
    df["Shots_per90"] = df["ShtIncBl"] * minutes_factor
    df["SOG_per90"] = df["SOG"] * minutes_factor
    df["BigChances_per90"] = df["BgChnc"] * minutes_factor
    df["TouchOpBox_per90"] = df["TouchOpBox"] * minutes_factor

    # Terhelési mutatók csapatonként időrendben (kizárólag múltbeli adatokból)
    df = df.sort_values(["Team", "Date", "gameId"]).reset_index(drop=True)
    df["RestDays"] = df.groupby("Team")["Date"].diff().dt.days

    # Matches Last 14 Days: adott meccset megelőző 14 napban lejátszott meccsek száma
    matches_14d = []
    for _, grp in df.groupby("Team", sort=False):
        dates = grp["Date"].values
        for i, d in enumerate(dates):
            window_start = d - np.timedelta64(14, "D")
            cnt = int(np.sum((dates[:i] >= window_start) & (dates[:i] < d)))
            matches_14d.append(cnt)
    df["MatchesLast14Days"] = matches_14d

    return df
