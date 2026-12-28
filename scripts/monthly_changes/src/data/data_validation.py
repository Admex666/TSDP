"""
Adatvalidációs és minőség-ellenőrzési modul.
Ellenőrzi a handover.md 6.1 pontjában előírt strukturális feltételeket.
"""

from __future__ import annotations

import pandas as pd


def validate_match_data(df: pd.DataFrame) -> pd.DataFrame:
    """Futtatja az adatminőségi ellenőrzéseket és összefoglaló táblát ad vissza."""
    checks = []

    n_rows = len(df)
    n_games = df["gameId"].nunique()
    n_teams = df["Team"].nunique()

    # 1. Minden meccshez pontosan 2 sor tartozik-e
    counts_per_game = df.groupby("gameId").size()
    invalid_games = int((counts_per_game != 2).sum())
    checks.append(("Mérkőzésenként pontosan 2 csapatoldali sor", invalid_games == 0, f"Eltérő meccsek: {invalid_games}"))

    # 2. Duplikált (gameId, Team) rekordok
    dups = int(df.duplicated(subset=["gameId", "Team"]).sum())
    checks.append(("Duplikált (gameId, Team) rekordok hiánya", dups == 0, f"Duplikátumok: {dups}"))

    # 3. Hazai és vendégoldal konzisztencia (1 Home + 1 Away per game)
    home_sum = df.groupby("gameId")["IsHome"].sum()
    invalid_venues = int((home_sum != 1).sum())
    checks.append(("Hazai/Vendég párosítás konzisztenciája", invalid_venues == 0, f"Hibás meccsek: {invalid_venues}"))

    # 4. Gólok és pontok konzisztenciája
    expected_pts = (
        (df["GoalsFor"] > df["GoalsAgainst"]).astype(int) * 3
        + (df["GoalsFor"] == df["GoalsAgainst"]).astype(int) * 1
    )
    pts_mismatch = int((df["Points"] != expected_pts).sum())
    checks.append(("Gólkülönbség és pontszám összhangja", pts_mismatch == 0, f"Eltérések: {pts_mismatch}"))

    # 5. Hiányzó értékek a kulcsmetrikákban
    key_cols = ["Date", "Round", "Team", "opponentFullName", "GoalsFor", "GoalsAgainst", "Points", "xG", "xGA", "xGOT", "PPDA"]
    missing_total = int(df[key_cols].isna().sum().sum())
    checks.append(("Kulcsváltozók hiányzó értékeinek száma", missing_total == 0, f"Hiányzó cellák: {missing_total}"))

    # 6. GM = 1 (90 perces bajnoki egységesség)
    gm_ok = bool((df["GM"] == 1).all())
    checks.append(("Egységes 90 perces meccshossz (GM = 1)", gm_ok, f"Sorok: {n_rows}, Meccsek: {n_games}, Csapatok: {n_teams}"))

    return pd.DataFrame(checks, columns=["Ellenőrzési szempont", "Státusz (OK)", "Részletek"])
