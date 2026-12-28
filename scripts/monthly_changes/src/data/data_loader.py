"""
Adatbetöltő és egységesítő modul.
Kezeli a %-os string oszlopokat, a duplikált oszlopneveket (ha vannak),
valamint az ellenféloldali mutatók (xGA, xGOTA, xPVA) összekapcsolását.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd


PCT_COLUMNS = ["Poss%", "FldTilt", "Touches_in_Op_Box_%"]


def _parse_pct(series: pd.Series) -> pd.Series:
    if series.dtype == object or pd.api.types.is_string_dtype(series):
        return pd.to_numeric(series.astype(str).str.rstrip("%"), errors="coerce")
    return pd.to_numeric(series, errors="coerce")


def load_match_data(csv_path: str | Path, merge_july_august: bool = True) -> pd.DataFrame:
    """Beolvassa a mérkőzésszintű CSV-t és előkészíti a csapatoldali rekordokat."""
    df = pd.read_csv(csv_path)

    # Duplikált oszlopnevek (pl. teamFullName.1) eltávolítása, ha léteznek
    dup_cols = [c for c in df.columns if c.endswith(".1")]
    if dup_cols:
        df = df.drop(columns=dup_cols)

    df["Date"] = pd.to_datetime(df["Date"])
    ym = df["Date"].dt.to_period("M").astype(str)
    if merge_july_august:
        ym = ym.str.replace(r"-07$", "-07/08", regex=True).str.replace(r"-08$", "-07/08", regex=True)
    df["YearMonth"] = ym
    df["MonthLabel"] = ym

    for col in PCT_COLUMNS:
        if col in df.columns:
            df[col] = _parse_pct(df[col])

    # Egységes elnevezések a handover.md alapján
    df["GoalsFor"] = pd.to_numeric(df["score"], errors="coerce")
    df["GoalsAgainst"] = pd.to_numeric(df["finalScoreOpponent"], errors="coerce")
    df["Points"] = pd.to_numeric(df["P"], errors="coerce")
    df["Round"] = pd.to_numeric(df["Week"], errors="coerce")
    df["IsHome"] = df["Home"].astype(bool)

    # Ellenféloldali mutatók csatolása gameId alapján (xG Against, xGOT Against, xPV Against)
    opp_metrics = df[["gameId", "Team", "xG", "xGOT", "xPVAdded"]].rename(
        columns={
            "Team": "opponentFullName",
            "xG": "xGA",
            "xGOT": "xGOTA",
            "xPVAdded": "xPVA",
        }
    )
    df = df.merge(opp_metrics, on=["gameId", "opponentFullName"], how="left")

    df = df.sort_values(["Team", "Date", "Round", "gameId"]).reset_index(drop=True)
    return df
