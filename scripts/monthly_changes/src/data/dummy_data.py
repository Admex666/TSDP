"""
Szintetikus bajnoki adathalmaz generátor a mockup prototípushoz.

12 fiktív csapat, 18 forduló (2026. július – december), 108 mérkőzés (216 sor).
A séma kompatibilis a későbbi éles adatszerkezettel, de semmilyen valódi
bajnoksághoz vagy csapathoz nem kapcsolódik.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


TEAMS = [
    ("Apex FC", "APX", "#1B4F72", "dominant_stable"),
    ("Borealis", "BOR", "#117864", "turnaround_up"),
    ("Corona", "COR", "#B7950B", "upper_mid"),
    ("Delta", "DLT", "#78281F", "mid_steady"),
    ("Eon", "EON", "#512E5F", "mid_steady"),
    ("Fjord", "FJD", "#1F618D", "unlucky_underperf"),
    ("Gaia", "GAI", "#196F3D", "mid_attacking"),
    ("Helios", "HEL", "#CA6F1E", "turnaround_down"),
    ("Ion", "ION", "#2E4053", "lower_steady"),
    ("Juno", "JUN", "#6C3483", "lower_defensive"),
    ("Kronos", "KRN", "#C0392B", "volatile_roller"),
    ("Lyra", "LYR", "#5D6D7E", "relegation_fight"),
]

# 18 forduló dátumai július végétől december közepéig (csonka július és december, hogy az elemszám-kezelés látszódjon)
ROUND_DATES = [
    "2026-07-25",  # R1 (Júl: 1 meccs)
    "2026-08-01",  # R2
    "2026-08-08",  # R3
    "2026-08-15",  # R4
    "2026-08-22",  # R5 (Aug: 4 meccs)
    "2026-09-12",  # R6
    "2026-09-19",  # R7
    "2026-09-26",  # R8 (Szept: 3 meccs)
    "2026-10-03",  # R9
    "2026-10-17",  # R10
    "2026-10-24",  # R11
    "2026-10-31",  # R12 (Okt: 4 meccs)
    "2026-11-07",  # R13
    "2026-11-21",  # R14
    "2026-11-28",  # R15 (Nov: 3 meccs)
    "2026-12-05",  # R16
    "2026-12-12",  # R17
    "2026-12-19",  # R18 (Dec: 3 meccs)
]


def _round_robin_schedule(n_teams: int, n_rounds: int, rng: np.random.Generator) -> list[list[tuple[int, int]]]:
    """Körforgásos (Berger-táblás) sorsolás n_teams csapatra, n_rounds fordulóra."""
    idx = list(range(n_teams))
    rounds: list[list[tuple[int, int]]] = []
    for r in range(n_rounds):
        pairs = []
        for i in range(n_teams // 2):
            t1, t2 = idx[i], idx[n_teams - 1 - i]
            if (r + i) % 2 == 0:
                pairs.append((t1, t2))
            else:
                pairs.append((t2, t1))
        rounds.append(pairs)
        idx = [idx[0]] + [idx[-1]] + idx[1:-1]
    return rounds


def _team_strength(archetype: str, week: int, rng: np.random.Generator) -> dict[str, float]:
    """Csapat-archetípus paraméterek az adott fordulóban."""
    if archetype == "dominant_stable":
        return dict(att=1.95, dfn=0.75, vol=0.18, poss=58.0, ppda=7.8, direct=1.45, finish=0.05)
    if archetype == "turnaround_up":
        # 1-8. forduló gyenge, 9. fordulótól éles javulás
        if week <= 8:
            return dict(att=0.95, dfn=1.65, vol=0.30, poss=44.0, ppda=13.5, direct=1.95, finish=-0.15)
        return dict(att=1.85, dfn=0.85, vol=0.22, poss=55.0, ppda=8.6, direct=1.55, finish=0.10)
    if archetype == "turnaround_down":
        # 1-9. forduló erős, 10. fordulótól visszaesés
        if week <= 9:
            return dict(att=1.70, dfn=0.95, vol=0.25, poss=53.0, ppda=9.2, direct=1.60, finish=0.08)
        return dict(att=0.95, dfn=1.60, vol=0.32, poss=46.0, ppda=13.0, direct=1.85, finish=-0.18)
    if archetype == "volatile_roller":
        # Nagyon magas meccsenkénti szórás
        swing = rng.choice([-0.85, 0.95])
        return dict(att=max(0.45, 1.45 + swing), dfn=max(0.55, 1.35 - swing * 0.6), vol=0.65, poss=50.0 + swing * 8, ppda=10.5 - swing * 2.5, direct=1.85, finish=swing * 0.25)
    if archetype == "unlucky_underperf":
        # Jó játékminőség (xG), de tartósan rosszabb helyzetkihasználás és kapott gól
        return dict(att=1.60, dfn=1.05, vol=0.28, poss=54.0, ppda=9.0, direct=1.50, finish=-0.45)
    if archetype == "upper_mid":
        return dict(att=1.55, dfn=1.05, vol=0.26, poss=53.0, ppda=9.5, direct=1.58, finish=0.04)
    if archetype == "mid_attacking":
        return dict(att=1.50, dfn=1.35, vol=0.34, poss=51.0, ppda=10.2, direct=1.80, finish=0.02)
    if archetype == "mid_steady":
        return dict(att=1.25, dfn=1.20, vol=0.22, poss=49.0, ppda=11.0, direct=1.65, finish=0.0)
    if archetype == "lower_steady":
        return dict(att=1.05, dfn=1.35, vol=0.24, poss=45.0, ppda=12.8, direct=1.78, finish=-0.03)
    if archetype == "lower_defensive":
        return dict(att=0.90, dfn=1.15, vol=0.22, poss=41.0, ppda=14.5, direct=1.92, finish=0.02)
    return dict(att=0.88, dfn=1.70, vol=0.35, poss=42.0, ppda=14.8, direct=2.00, finish=-0.08)


def generate_dummy_dataset(output_path: str | Path, seed: int = 42) -> pd.DataFrame:
    """Legenerálja és elmenti a dummy bajnoki CSV-t."""
    rng = np.random.default_rng(seed)
    schedule = _round_robin_schedule(len(TEAMS), len(ROUND_DATES), rng)

    rows = []
    for week_idx, (base_date, pairs) in enumerate(zip(ROUND_DATES, schedule), start=1):
        base_dt = pd.Timestamp(base_date)
        for match_idx, (h_i, a_i) in enumerate(pairs):
            # Kis dátumszórás péntek–vasárnap között
            day_offset = int(rng.choice([-1, 0, 0, 1]))
            match_date = (base_dt + pd.Timedelta(days=day_offset)).strftime("%Y-%m-%d")
            game_id = f"G{week_idx:02d}_{match_idx+1:02d}"

            h_name, h_abbr, h_color, h_arch = TEAMS[h_i]
            a_name, a_abbr, a_color, a_arch = TEAMS[a_i]

            hs = _team_strength(h_arch, week_idx, rng)
            as_ = _team_strength(a_arch, week_idx, rng)

            # Hazai pálya enyhe előnye (+0.18 xG)
            h_xg = float(np.clip(rng.normal(hs["att"] * (as_["dfn"] / 1.20) + 0.16, hs["vol"]), 0.20, 4.20))
            a_xg = float(np.clip(rng.normal(as_["att"] * (hs["dfn"] / 1.20) - 0.06, as_["vol"]), 0.15, 3.80))

            # Gólok Poisson-ból + archetípus befejezési torzítás
            h_rate = max(0.10, h_xg + hs["finish"])
            a_rate = max(0.10, a_xg + as_["finish"])
            if h_arch == "unlucky_underperf":
                a_rate += 0.28
            if a_arch == "unlucky_underperf":
                h_rate += 0.28

            h_goals = int(rng.poisson(h_rate))
            a_goals = int(rng.poisson(a_rate))

            h_xgot = float(np.clip(h_xg * rng.uniform(0.65, 1.35) + h_goals * 0.22, 0.05, 5.0))
            a_xgot = float(np.clip(a_xg * rng.uniform(0.65, 1.35) + a_goals * 0.22, 0.05, 5.0))

            h_xpv = float(np.clip(h_xg * rng.uniform(0.70, 1.30), 0.15, 3.8))
            a_xpv = float(np.clip(a_xg * rng.uniform(0.70, 1.30), 0.15, 3.8))

            # Taktikai mutatók (kiegészítő birtoklás & field tilt 100%-ra)
            raw_poss = hs["poss"] - as_["poss"] + 50.0 + rng.normal(0, 4.5)
            h_poss = float(np.clip(raw_poss, 28.0, 72.0))
            a_poss = 100.0 - h_poss

            h_tilt = float(np.clip(h_poss + rng.normal(0, 6.0), 22.0, 78.0))
            a_tilt = 100.0 - h_tilt

            h_shots = int(np.clip(round(h_xg * 7.5 + rng.normal(3, 2.5)), 4, 28))
            a_shots = int(np.clip(round(a_xg * 7.5 + rng.normal(3, 2.5)), 3, 26))

            h_sog = int(np.clip(round(h_shots * rng.uniform(0.25, 0.55)), h_goals, h_shots))
            a_sog = int(np.clip(round(a_shots * rng.uniform(0.25, 0.55)), a_goals, a_shots))

            h_bc = int(np.clip(round(h_xg * 1.4 + rng.normal(0, 0.8)), 0, 8))
            a_bc = int(np.clip(round(a_xg * 1.4 + rng.normal(0, 0.8)), 0, 8))

            h_touch_box = int(np.clip(round(h_shots * 1.6 + h_tilt * 0.15 + rng.normal(0, 3)), 6, 52))
            a_touch_box = int(np.clip(round(a_shots * 1.6 + a_tilt * 0.15 + rng.normal(0, 3)), 5, 48))

            h_touch_pct = float(np.clip(h_touch_box / max(150, h_poss * 9.5) * 100, 1.2, 9.5))
            a_touch_pct = float(np.clip(a_touch_box / max(150, a_poss * 9.5) * 100, 1.2, 9.5))

            h_ppda = float(np.clip(hs["ppda"] + rng.normal(0, 1.8), 5.0, 24.0))
            a_ppda = float(np.clip(as_["ppda"] + rng.normal(0, 1.8), 5.0, 24.0))

            h_direct = float(np.clip(hs["direct"] + rng.normal(0, 0.22), 0.9, 2.9))
            a_direct = float(np.clip(as_["direct"] + rng.normal(0, 0.22), 0.9, 2.9))

            h_seq = float(np.clip(2.0 + (h_poss - 35) * 0.06 + rng.normal(0, 0.4), 1.5, 5.5))
            a_seq = float(np.clip(2.0 + (a_poss - 35) * 0.06 + rng.normal(0, 0.4), 1.5, 5.5))

            h_pts = 3 if h_goals > a_goals else (1 if h_goals == a_goals else 0)
            a_pts = 3 if a_goals > h_goals else (1 if a_goals == h_goals else 0)

            match_label = f"{h_abbr} vs {a_abbr}"

            common_base = {
                "Season": "2026-2027",
                "leagueName": "Mockup League",
                "GM": 1,
                "Week": week_idx,
                "game": match_label,
                "Date": match_date,
                "gameId": game_id,
                "gameStatus": "Played",
            }

            rows.append({
                **common_base,
                "Team": h_name,
                "teamAbbrevName": h_abbr,
                "newestTeamColor": h_color,
                "opponent": a_abbr,
                "opponentFullName": a_name,
                "Home": True,
                "Away": False,
                "Win": h_pts == 3,
                "Draw": h_pts == 1,
                "Loss": h_pts == 0,
                "score": h_goals,
                "finalScoreOpponent": a_goals,
                "P": h_pts,
                "xG": round(h_xg, 2),
                "xGOT": round(h_xgot, 2),
                "xPVAdded": round(h_xpv, 2),
                "ShtIncBl": h_shots,
                "SOG": h_sog,
                "BgChnc": h_bc,
                "Poss%": f"{h_poss:.1f}%",
                "DirectSpeed": round(h_direct, 2),
                "AvgSeqPass": round(h_seq, 1),
                "FldTilt": f"{h_tilt:.1f}%",
                "TouchOpBox": h_touch_box,
                "Touches_in_Op_Box_%": f"{h_touch_pct:.1f}%",
                "PPDA": round(h_ppda, 2),
            })

            rows.append({
                **common_base,
                "Team": a_name,
                "teamAbbrevName": a_abbr,
                "newestTeamColor": a_color,
                "opponent": h_abbr,
                "opponentFullName": h_name,
                "Home": False,
                "Away": True,
                "Win": a_pts == 3,
                "Draw": a_pts == 1,
                "Loss": a_pts == 0,
                "score": a_goals,
                "finalScoreOpponent": h_goals,
                "P": a_pts,
                "xG": round(a_xg, 2),
                "xGOT": round(a_xgot, 2),
                "xPVAdded": round(a_xpv, 2),
                "ShtIncBl": a_shots,
                "SOG": a_sog,
                "BgChnc": a_bc,
                "Poss%": f"{a_poss:.1f}%",
                "DirectSpeed": round(a_direct, 2),
                "AvgSeqPass": round(a_seq, 1),
                "FldTilt": f"{a_tilt:.1f}%",
                "TouchOpBox": a_touch_box,
                "Touches_in_Op_Box_%": f"{a_touch_pct:.1f}%",
                "PPDA": round(a_ppda, 2),
            })

    df = pd.DataFrame(rows).sort_values(["Week", "Date", "gameId", "Home"], ascending=[True, True, True, False])
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    df_out = generate_dummy_dataset("data/raw/dummy_league_autumn.csv")
    print(f"Generated {len(df_out)} rows, {df_out['gameId'].nunique()} matches, {df_out['Team'].nunique()} teams.")
