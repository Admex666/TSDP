"""
Ellenfélerősség számítása szigorúan mérkőzés előtti adatokból (data leakage nélkül).
Három külön dimenzió:
1. Eredményességi erősség (Opponent PPM & PPM Diff)
2. Támadóerő (Opponent Attack Index & Attack Diff)
3. Védekezőerő (Opponent Defense Index & Defense Diff)
Két időablak: Season-to-date (STD) és Rolling 5 (R5).
Első fordulóban hiányzó előzmények esetén NA.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_opponent_strength(df: pd.DataFrame) -> pd.DataFrame:
    """Kiszámítja az ellenfélerősségi változókat STD és Rolling 5 ablakban."""
    df = df.sort_values(["Date", "Round", "gameId", "Team"]).reset_index(drop=True).copy()

    # Először minden csapat saját meccs előtti mutatóit számoljuk ki
    team_pre = []
    for team, grp in df.groupby("Team", sort=False):
        grp = grp.sort_values(["Date", "Round", "gameId"])
        pts = grp["Points"].values
        gf = grp["GoalsFor"].values
        ga = grp["GoalsAgainst"].values
        for i in range(len(grp)):
            if i == 0:
                std_ppm = std_gf = std_ga = np.nan
                r5_ppm = r5_gf = r5_ga = np.nan
            else:
                std_ppm = float(np.mean(pts[:i]))
                std_gf = float(np.mean(gf[:i]))
                std_ga = float(np.mean(ga[:i]))
                start_5 = max(0, i - 5)
                r5_ppm = float(np.mean(pts[start_5:i]))
                r5_gf = float(np.mean(gf[start_5:i]))
                r5_ga = float(np.mean(ga[start_5:i]))
            team_pre.append({
                "gameId": grp["gameId"].iloc[i],
                "Team": team,
                "pre_std_ppm": std_ppm,
                "pre_std_gf": std_gf,
                "pre_std_ga": std_ga,
                "pre_r5_ppm": r5_ppm,
                "pre_r5_gf": r5_gf,
                "pre_r5_ga": r5_ga,
            })

    pre_df = pd.DataFrame(team_pre)

    # Ligaátlagok az adott mérkőzés dátuma előtti összes lejátszott meccsből
    lg_rows = []
    for idx, row in df.iterrows():
        dt = row["Date"]
        past = df[df["Date"] < dt]
        if len(past) == 0:
            lg_rows.append({"lg_ppm": np.nan, "lg_gf": np.nan, "lg_ga": np.nan})
        else:
            lg_rows.append({
                "lg_ppm": float(past["Points"].mean()),
                "lg_gf": float(past["GoalsFor"].mean()),
                "lg_ga": float(past["GoalsAgainst"].mean()),
            })
    lg_df = pd.DataFrame(lg_rows, index=df.index)
    df = pd.concat([df, lg_df], axis=1)

    # Ellenfél meccs előtti mutatóinak becsatolása
    opp_pre = pre_df.rename(columns={
        "Team": "opponentFullName",
        "pre_std_ppm": "Opp_PPM_STD",
        "pre_std_gf": "opp_gf_std",
        "pre_std_ga": "opp_ga_std",
        "pre_r5_ppm": "Opp_PPM_R5",
        "pre_r5_gf": "opp_gf_r5",
        "pre_r5_ga": "opp_ga_r5",
    })
    df = df.merge(opp_pre, on=["gameId", "opponentFullName"], how="left")

    # Különbségek és indexek számítása
    df["Opp_PPM_Diff_STD"] = df["Opp_PPM_STD"] - df["lg_ppm"]
    df["Opp_Attack_Index_STD"] = df["opp_gf_std"] / df["lg_gf"].replace(0, np.nan)
    df["Opp_Attack_Diff_STD"] = df["opp_gf_std"] - df["lg_gf"]
    df["Opp_Defense_Index_STD"] = df["opp_ga_std"] / df["lg_ga"].replace(0, np.nan)
    df["Opp_Defense_Diff_STD"] = df["opp_ga_std"] - df["lg_ga"]

    df["Opp_PPM_Diff_R5"] = df["Opp_PPM_R5"] - df["lg_ppm"]
    df["Opp_Attack_Index_R5"] = df["opp_gf_r5"] / df["lg_gf"].replace(0, np.nan)
    df["Opp_Attack_Diff_R5"] = df["opp_gf_r5"] - df["lg_gf"]
    df["Opp_Defense_Index_R5"] = df["opp_ga_r5"] / df["lg_ga"].replace(0, np.nan)
    df["Opp_Defense_Diff_R5"] = df["opp_ga_r5"] - df["lg_ga"]

    return df.sort_values(["Team", "Date", "gameId"]).reset_index(drop=True)
