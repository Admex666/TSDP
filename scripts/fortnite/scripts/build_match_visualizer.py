#!/usr/bin/env python3
"""Generate the 96-match interactive Fortnite tactical visualizer with live Win%/Placement curves and AI Coach."""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = ROOT_DIR / "data" / "cache_json"
DEFAULT_PREDICTIONS = ROOT_DIR / "data" / "models" / "checkpoint_predictions.parquet"
DEFAULT_OUTPUT = ROOT_DIR / "reports" / "match_visualizer.html"
FEATURED_MATCH_ID = "UnsavedReplay-2026.05.17-20.21.28"

RARITY_SUFFIX_MAP: dict[str, str] = {
    "C": "Common",
    "UC": "Uncommon",
    "R": "Rare",
    "VR": "Epic",
    "SR": "Legendary",
    "UR": "Mythic",
    "EX": "Exotic",
    "X": "Exotic",
}

WEAPON_OVERRIDE_MAP: dict[str, str] = {
    "B_Assault_MoonFlax_CombatAR_HS_Athena_C": "MoonFlax Combat AR",
    "B_Assault_MoonFlax_CombatAR_HS_Athena_UR_C": "MoonFlax Combat AR (Mythic)",
    "B_Assault_Paprika_Heavy_Athena_C": "Paprika Heavy AR",
    "B_Assault_MusterScoped_Athena_C": "Muster Scoped AR",
    "B_Assault_PastaRipper_C": "PastaRipper AR",
    "B_Assault_Auto_Zoom_SR_Child_Athena_C": "Tactical Scoped AR",
    "B_DMR_TeaCake_Athena_C": "TeaCake DMR",
    "B_Shotgun_Auto_Dual_DragonCart_Athena_C": "Dual DragonCart Auto Shotgun",
    "B_Shotgun_Pump_DragonCart_Athena_C": "DragonCart Pump Shotgun",
    "B_Shotgun_SingleFire_TeaCake_Athena_C": "TeaCake Single-Fire Shotgun",
    "B_SMG_MusterQuick_Athena_C": "Muster Quick SMG",
    "B_SMG_Paprika_Burst_Athena_HS_C": "Paprika Burst SMG",
    "B_Pistol_Athena_HighTier_C": "Tactical Pistol (High Tier)",
    "B_Pistol_Heavy_TeaCake_Athena_C": "TeaCake Heavy Pistol",
    "B_Pistol_Vigilante_Athena_C": "Vigilante Pistol",
    "B_Rifle_Shredder_Athena_C": "Shredder Rifle",
    "B_RocketLauncher_Generic_Athena_HighTier_C": "Rocket Launcher",
    "B_Weapon_RiftGauntlets_C": "Rift Gauntlets",
    "B_LavaLeaf_1P_C": "LavaLeaf",
}

DRIVER_FEATURES: list[str] = [
    "zone_dist_ratio",
    "is_outside_next_zone",
    "in_storm_share_to_t",
    "closing_toward_zone_30s",
    "team_spread_m",
    "teammates_active_share",
    "total_hp_t",
    "human_dmg_dealt_rate_to_t",
    "dmg_taken_rate_to_t",
    "first_hit_share_to_t",
    "fight_win_rate_to_t",
    "bot_dmg_share_to_t",
    "sprint_share_30s",
    "crouch_target_share_30s",
]

DRIVER_LABELS_HU: dict[str, str] = {
    "zone_dist_ratio": "Zónapozíció (d/R)",
    "is_outside_next_zone": "Következő zónán kívül",
    "in_storm_share_to_t": "Viharban töltött időarány",
    "closing_toward_zone_30s": "Zóna felé közeledés (30s)",
    "team_spread_m": "Csapat szétszóródás (m)",
    "teammates_active_share": "Aktív csapattárs arány",
    "total_hp_t": "Aktuális HP + Pajzs",
    "human_dmg_dealt_rate_to_t": "Humán sebzés ütem (/perc)",
    "dmg_taken_rate_to_t": "Kapott sebzés ütem (/perc)",
    "first_hit_share_to_t": "Első találat arány (HvH)",
    "fight_win_rate_to_t": "Harcnyerési arány (HvH)",
    "bot_dmg_share_to_t": "Bot-sebzés arány",
    "sprint_share_30s": "Sprint arány (30s)",
    "crouch_target_share_30s": "Guggolás / Célzás arány (30s)",
}


def clean_weapon_name(raw: str | None) -> str:
    """Convert raw Unreal blueprint/WID weapon identifier into a clean human-readable weapon name."""
    if not raw:
        return "Ismeretlen fegyver"
    if raw in WEAPON_OVERRIDE_MAP:
        return WEAPON_OVERRIDE_MAP[raw]

    name = re.sub(r"^(WID|B)_", "", raw)
    name = re.sub(r"_Ore_T\d+$", "", name)
    name = re.sub(r"_ZB$", "", name)
    name = re.sub(r"_C$", "", name)
    name = re.sub(r"_Athena$", "", name)
    parts = [p for p in name.split("_") if p]
    while parts and parts[-1] in {"Athena", "HS", "1P", "C", "UC", "R", "VR", "SR", "UR", "EX", "X"}:
        parts.pop()
    if not parts:
        return raw
    parts = [re.sub(r"([a-z])([A-Z])", r"\1 \2", p) for p in parts]
    return " ".join(parts)


def infer_rarity(raw_item: str | None, explicit_rarity: str | None = None) -> str:
    """Resolve weapon rarity string cleanly."""
    if explicit_rarity:
        return explicit_rarity
    if not raw_item:
        return "Common"
    tokens = re.sub(r"_Ore_T\d+$", "", raw_item).replace("_ZB", "").split("_")
    for tok in reversed(tokens):
        if tok in RARITY_SUFFIX_MAP:
            return RARITY_SUFFIX_MAP[tok]
    return "Common"


def parse_length_seconds(raw: dict[str, Any]) -> float:
    """Determine canonical replay length in seconds across both cache_json and legacy exports."""
    meta = raw.get("Metadata") or {}
    if isinstance(meta.get("LengthMs"), (int, float)) and meta["LengthMs"] > 0:
        return round(float(meta["LengthMs"]) / 1000.0, 2)
    length_ms = (raw.get("ReplayInfo") or {}).get("LengthInMs")
    if isinstance(length_ms, (int, float)) and length_ms > 0:
        return round(float(length_ms) / 1000.0, 2)
    meta_len = meta.get("Length")
    if isinstance(meta_len, str) and ":" in meta_len:
        parts = meta_len.split(":")
        if len(parts) == 3:
            return round(int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2]), 2)
    max_t = 0.0
    for p in (raw.get("Players") or []):
        for m in (p.get("Movement") or p.get("Positions") or []):
            if m.get("T", 0) > max_t:
                max_t = float(m["T"])
    return round(max(10.0, max_t), 2)


def classify_mode(playlist: str, squad_size_hint: int | None = None) -> tuple[str, str]:
    """Return (modeGroup, modeLabel) for filter chips and selector labels."""
    low = (playlist or "").lower()
    if "forbiddenfruit" in low:
        if "squad" in low or squad_size_hint == 4:
            return "reload", "Reload Squad"
        return "reload", "Reload Duo"
    if "trio" in low or squad_size_hint == 3:
        return "trio", "Standard Trio"
    if "squad" in low or squad_size_hint == 4:
        return "squad", "Squad"
    return "duo", "Standard Duo"


def classify_map_object(archetype: str) -> tuple[str, str]:
    """Map Unreal object archetype to (category, friendly_hungarian_label)."""
    low = (archetype or "").lower()
    if "sportscar" in low:
        return "vehicle", "Sportautó"
    if "basicsuv" in low or "suv" in low:
        return "vehicle", "SUV"
    if "carriage" in low or "vehicle" in low:
        return "vehicle", "Jármű"
    if "vending" in low:
        if "mending" in low:
            return "vending", "Mending Automata"
        if "shotgun" in low:
            return "vending", "Shotgun Automata"
        if "smg" in low:
            return "vending", "SMG Automata"
        if "assaultrifle" in low:
            return "vending", "AR Automata"
        if "pistol" in low:
            return "vending", "Pistol Automata"
        return "vending", "Automata"
    if "supplydrop" in low or "cavalcrates" in low or "supplyballoon" in low:
        return "supply", "Supply Drop"
    return "other", archetype.replace("_C", "")


def round_num(val: Any, digits: int = 1) -> float | None:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    return round(float(val), digits)


def build_track(player: dict[str, Any]) -> list[list[Any]]:
    """Build compact movement track [[t, x, y, speed, flags], ...]."""
    movement = player.get("Movement") or []
    if movement:
        track: list[list[Any]] = []
        for m in movement:
            loc = m.get("Location") or {}
            x, y = loc.get("X"), loc.get("Y")
            if x is None or y is None:
                continue
            flags = m.get("Flags") or ""
            if flags == "None":
                flags = ""
            spd = round(float(m.get("Speed") or 0.0), 1)
            track.append([round(float(m["T"]), 2), round(float(x), 1), round(float(y), 1), spd, flags])
        return track

    positions = player.get("Positions") or []
    track = []
    for p in positions:
        loc = p.get("Location") or {}
        x, y = loc.get("X"), loc.get("Y")
        if x is None or y is None:
            continue
        track.append([round(float(p["T"]), 2), round(float(x), 1), round(float(y), 1), 0.0, ""])
    return track


def find_position_at_time(track: list[list[Any]], t: float) -> tuple[float, float] | None:
    """Find nearest coordinate in a player's track at time t (within 15s)."""
    if not track:
        return None
    best_idx = 0
    best_diff = abs(track[0][0] - t)
    for idx, pt in enumerate(track):
        diff = abs(pt[0] - t)
        if diff < best_diff:
            best_diff = diff
            best_idx = idx
        elif pt[0] > t and diff > best_diff:
            break
    if best_diff <= 15.0:
        return (track[best_idx][1], track[best_idx][2])
    return None


def fmt_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}:{s % 60:02d}"


def extract_checkpoints_and_coach(
    match_id: str,
    df_pred: pd.DataFrame | None,
    players_out: list[dict[str, Any]],
    deaths_out: list[dict[str, Any]],
    fights_out: list[dict[str, Any]],
    storm_phases: list[dict[str, Any]],
    owner_id: int | None,
    owner_team: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Convert parquet predictions into compact checkpoints and synthesize concrete AI Coach cards."""
    if df_pred is None or df_pred.empty:
        # Fallback for the 2 matches without checkpoint predictions (e.g. stub or missing)
        fallback_events: list[dict[str, Any]] = []
        for f in fights_out:
            if f["attackerRole"] in {"owner", "teammate"} and f["outcome"] in {"Won", "Lost"}:
                is_win_f = f["outcome"] == "Won"
                fallback_events.append(
                    {
                        "t": f["start"],
                        "tCkpt": f["start"],
                        "severity": "positive" if is_win_f else "negative",
                        "deltaWinPp": 0.0,
                        "deltaRank": 0.0,
                        "title": f"Harc {'nyerve' if is_win_f else 'elveszítve'}: {f['attacker']} vs {f['opponent']}",
                        "whatHappened": f"{f['attacker']} {f['dur']:.1f}s harcot vívott {f['opponent']} ellen ({f['dmgDealt']} okozott, {f['dmgTaken']} kapott sebzés).",
                        "whyChanged": "Ehhez a meccshez nem készült ML-előrejelzési görbe (túl rövid / kizárt minta), ezért csak a nyers harci események jelennek meg.",
                        "advice": "Tartsd az első találati kezdeményezést (81,8% vs 29,2% nyerési esély) és a csapatközelséget.",
                        "drivers": [],
                    }
                )
        summary = {
            "badge": "Nincs modell-görbe",
            "strengths": ["A nyers replay-pozíciók és harcok megtekinthetők a térképen."],
            "improvements": ["Ehhez a meccshez nem készült 30 másodperces OOF modell-előrejelzés."],
        }
        return [], fallback_events[:15], summary

    df_s = df_pred.sort_values("t_ckpt").reset_index(drop=True)
    checkpoints: list[dict[str, Any]] = []
    team_players = [p for p in players_out if p["role"] in {"owner", "teammate"}]
    owner_obj = next((p for p in players_out if p["role"] == "owner"), None)

    for _, row in df_s.iterrows():
        top_drv = []
        for feat in DRIVER_FEATURES:
            w_val = float(row.get(f"driver_win_logodds_{feat}", 0.0) or 0.0)
            p_val = float(row.get(f"driver_place_pct_{feat}", 0.0) or 0.0)
            f_val = float(row.get(feat, 0.0) or 0.0)
            top_drv.append(
                {
                    "key": feat,
                    "label": DRIVER_LABELS_HU.get(feat, feat),
                    "winLogOdds": round(w_val, 3),
                    "placePct": round(p_val * 100.0, 2),
                    "val": round(f_val, 3),
                }
            )
        top_drv.sort(key=lambda x: abs(x["winLogOdds"]), reverse=True)

        checkpoints.append(
            {
                "t": round(float(row["t_ckpt"]), 2),
                "winProb": round(float(row["oof_win_prob"]) * 100.0, 1),
                "expRank": round(float(row["oof_exp_place_rank"]), 2),
                "expPct": round(float(row["oof_exp_place_pct"]) * 100.0, 1),
                "deltaWinPp": round(float(row.get("delta_win_pp") or 0.0), 2),
                "deltaRank": round(float(row.get("delta_place_rank") or 0.0), 2),
                "nTeams": int(row.get("n_teams") or 50),
                "stormIdx": int(row.get("storm_phase_idx") or 0),
                "feats": {
                    "zoneDistRatio": round(float(row.get("zone_dist_ratio") or 0.0), 2),
                    "isOutsideNext": int(row.get("is_outside_next_zone") or 0),
                    "inStormShare": round(float(row.get("in_storm_share_to_t") or 0.0), 3),
                    "teamSpreadM": round(float(row.get("team_spread_m") or 0.0), 1),
                    "totalHp": round(float(row.get("total_hp_t") or 0.0), 0),
                    "humanDmgRate": round(float(row.get("human_dmg_dealt_rate_to_t") or 0.0), 1),
                    "dmgTakenRate": round(float(row.get("dmg_taken_rate_to_t") or 0.0), 1),
                    "firstHitShare": round(float(row.get("first_hit_share_to_t") or 0.5), 2),
                    "fightWinRate": round(float(row.get("fight_win_rate_to_t") or 0.5), 2),
                    "botDmgShare": round(float(row.get("bot_dmg_share_to_t") or 0.0), 2),
                },
                "topDrivers": top_drv[:6],
            }
        )

    # Synthesize Coach events per checkpoint window (t_prev, t_curr]
    coach_events: list[dict[str, Any]] = []
    team_fights = [f for f in fights_out if f["attackerRole"] in {"owner", "teammate"}]
    team_dmg_dealt = [
        (p["name"], ev) for p in team_players for ev in p.get("dmgDealtEv", [])
    ]
    team_dmg_taken = [
        (p["name"], ev) for p in team_players for ev in p.get("dmgTakenEv", [])
    ]

    for idx, cp in enumerate(checkpoints):
        if idx == 0:
            continue
        prev = checkpoints[idx - 1]
        t_prev = prev["t"]
        t_curr = cp["t"]
        dw = cp["deltaWinPp"]
        dr = cp["deltaRank"]

        # Gather micro-events in (t_prev, t_curr]
        win_fights = [
            f for f in team_fights if (t_prev < f["start"] <= t_curr) or (t_prev < f["end"] <= t_curr)
        ]
        dealt_ev = [(n, e) for (n, e) in team_dmg_dealt if t_prev < e["t"] <= t_curr]
        taken_ev = [(n, e) for (n, e) in team_dmg_taken if t_prev < e["t"] <= t_curr]
        sum_dealt = sum(e["amt"] for _, e in dealt_ev)
        sum_taken = sum(e["amt"] for _, e in taken_ev)
        team_deaths_win = [
            d for d in deaths_out if t_prev < d["t"] <= t_curr and d["role"] in {"owner", "teammate"}
        ]
        storm_starts = [sp for sp in storm_phases if t_prev < sp["startT"] <= t_curr]

        # Shield heal check on owner/teammates
        shield_heals: list[tuple[str, float, float]] = []
        for tp in team_players:
            hps = tp.get("hp") or []
            for j in range(1, len(hps)):
                ht = hps[j][0]
                if t_prev < ht <= t_curr:
                    sh_diff = hps[j][2] - hps[j - 1][2]
                    if sh_diff >= 40:
                        shield_heals.append((tp["name"], ht, sh_diff))

        storm_inc = cp["feats"]["inStormShare"] - prev["feats"]["inStormShare"]
        spread_jump = cp["feats"]["teamSpreadM"] > 55 and prev["feats"]["teamSpreadM"] <= 55 and t_curr > 150

        notable = (
            abs(dw) >= 1.2
            or abs(dr) >= 0.30
            or bool(win_fights)
            or sum_taken >= 35
            or sum_dealt >= 50
            or bool(team_deaths_win)
            or bool(storm_starts)
            or bool(shield_heals)
            or storm_inc > 0.015
            or spread_jump
        )
        if not notable:
            continue

        # Build concrete What Happened
        what_parts: list[str] = []
        seek_t = t_curr
        if team_deaths_win:
            d0 = team_deaths_win[0]
            seek_t = d0["t"]
            what_parts.append(f"{d0['victim']} kiesett ({d0['killer']} által).")
        if win_fights:
            f0 = sorted(win_fights, key=lambda x: x["dmgDealt"] + x["dmgTaken"], reverse=True)[0]
            seek_t = f0["start"]
            res_hu = "nyert" if f0["outcome"] == "Won" else ("elveszített" if f0["outcome"] == "Lost" else "folyamatban lévő")
            what_parts.append(
                f"{f0['attacker']} {res_hu} harca {f0['opponent']} ellen ({f0['dmgDealt']:.0f} okozott / {f0['dmgTaken']:.0f} kapott sebzés)."
            )
        elif sum_taken >= 35:
            seek_t = taken_ev[0][1]["t"]
            who, e0 = taken_ev[0]
            what_parts.append(f"{who} {sum_taken:.0f} sebzést kapott ({e0['attacker']} · {e0['weapon']}).")
        elif sum_dealt >= 35:
            seek_t = dealt_ev[0][1]["t"]
            who, e0 = dealt_ev[0]
            what_parts.append(f"{who} {sum_dealt:.0f} sebzést osztott ki ({e0['victim']} ellen · {e0['weapon']}).")

        if shield_heals:
            nm, ht, sh_d = shield_heals[0]
            if seek_t == t_curr:
                seek_t = ht
            what_parts.append(f"{nm} pajzsot töltött (+{sh_d:.0f} pajzs, aktuális csapat HP+P: {cp['feats']['totalHp']:.0f}).")

        if storm_starts:
            sp0 = storm_starts[0]
            if seek_t == t_curr:
                seek_t = sp0["startT"]
            what_parts.append(f"Elindult a {sp0['idx'] + 1}. viharzóna szűkülése (d/R = {cp['feats']['zoneDistRatio']:.2f}).")

        if spread_jump:
            what_parts.append(f"A csapat szétszóródott ({cp['feats']['teamSpreadM']:.0f} m távolság).")

        if not what_parts:
            what_parts.append(
                f"Pozíció & harci állapot frissülés: d/R = {cp['feats']['zoneDistRatio']:.2f}, "
                f"HP+Pajzs = {cp['feats']['totalHp']:.0f}, csapat-távolság = {cp['feats']['teamSpreadM']:.0f} m."
            )

        # Compute driver deltas between prev and cp
        prev_drv_map = {d["key"]: d for d in prev["topDrivers"]}
        drv_changes = []
        for d in cp["topDrivers"]:
            pd_item = prev_drv_map.get(d["key"])
            d_log = d["winLogOdds"] - (pd_item["winLogOdds"] if pd_item else 0.0)
            drv_changes.append((abs(d_log), d_log, d))
        drv_changes.sort(reverse=True, key=lambda x: x[0])

        top_change = drv_changes[0] if drv_changes else None
        top_active = cp["topDrivers"][0] if cp["topDrivers"] else None

        # Why changed explanation grounded in model drivers + empirical benchmarks
        why_parts: list[str] = []
        if abs(dw) >= 0.8 or abs(dr) >= 0.25:
            sign_w = "+" if dw >= 0 else ""
            sign_r = "+" if dr >= 0 else ""
            why_parts.append(
                f"Esélyváltozás: {sign_w}{dw:.1f} pp (aktuális: {cp['winProb']:.1f}%), várható helyezés: {sign_r}{dr:.2f} hely (#{cp['expRank']:.1f})."
            )
        if top_change and top_change[0] >= 0.02:
            d_obj = top_change[2]
            direction_txt = "javította" if top_change[1] > 0 else "rontotta"
            why_parts.append(f"Fő modell-tényező: {d_obj['label']} ({direction_txt} a győzelmi log-oddsot: {top_change[1]:+.2f}).")
        elif top_active:
            why_parts.append(f"Domináns állapot-tényező: {top_active['label']} (hatás: {top_active['winLogOdds']:+.2f} log-odds).")

        # Concrete benchmark notes & actionable advice
        advice = "Tartsd az optimális zónaszéli kontrollt (0,6 <= d/R <= 1,0) és a csapatkohéziót!"
        if team_deaths_win:
            advice = "Csapattárs elvesztése drasztikusan rontja a végjáték esélyét — ilyenkor elsődleges a fedezékbe húzódás, a harmadik fél elkerülése és a biztonságos reboot-ablak kivárása."
        elif sum_taken >= 40 or cp["feats"]["dmgTakenRate"] > 100:
            why_parts.append(f"A kapott sebzés üteme magas ({cp['feats']['dmgTakenRate']:.0f} HP/perc — a győztes sáv < 57 HP/perc, 124+ felett meredeken esik a nyerési esély).")
            advice = "Kerüld a nyílt terepen vívott sebzéscserét! Zero Buildben használj domborzatot/fedezéket és tölts teljes pajzsra (180+ HP+Pajzs), mielőtt újabb harcba mész."
        elif win_fights and any(f["outcome"] == "Lost" for f in win_fights):
            why_parts.append("Az adatok szerint az első találatot elérő csapat 81,8%-ban nyeri a humán harcokat, míg a reakcióra kényszerülő fél csak 29,2%-ban.")
            advice = "Ha nem ti adtátok le az első találatot, ne erőltessétek a 50/50 lövöldözést — bontsatok fedezék mögé és pozícionáljatok újra!"
        elif win_fights and any(f["outcome"] == "Won" for f in win_fights):
            why_parts.append("Az első találati kezdeményezés (81,8% vs 29,2% benchmark) és a tiszta harcnyerés közvetlenül megemeli a túlélési és győzelmi görbét.")
            advice = "Szép kivitelezés! Azonnal tölts vissza 180+ HP+Pajzsra és figyelj a közelben várakozó third-party csapatokra."
        elif storm_inc > 0.015 or cp["feats"]["inStormShare"] > 0.03:
            why_parts.append("A viharban töltött idő közvetlen HP-veszteséget és kényszerített rotációt okoz fedezék nélküli szögben.")
            advice = "Indulj el 15–20 másodperccel korábban a viharzárás előtt a szélzóna (0,6 <= d/R <= 1,0) irányába!"
        elif cp["feats"]["teamSpreadM"] > 55 and t_curr > 180:
            why_parts.append(f"A csapat szétszóródása ({cp['feats']['teamSpreadM']:.0f} m) elmarad a győztes végjáték-mediántól (19,4 m), így nincs fókuszált kereszttűz.")
            advice = "Zárjatok össze 20–30 méteren belülre, hogy egy célpontot egyszerre tudjatok fókuszálni és fedezni egymást."
        elif cp["feats"]["botDmgShare"] > 0.60 and t_curr > 240:
            why_parts.append(f"Magas bot-sebzés arány ({cp['feats']['botDmgShare']*100:.0f}%): a botokkal való harc felfedi a pozíciót és hígítja a valós humán-harci felkészülést.")
            advice = "Ne üldözz feleslegesen AI botokat nyílt terepen közép/végjátékban — inkább őrizd a szélzónás pozíciót!"
        elif 0.60 <= cp["feats"]["zoneDistRatio"] <= 1.00 and dw > 0:
            why_parts.append(f"Optimális Pinwheel/szélzóna pozíció (d/R = {cp['feats']['zoneDistRatio']:.2f}): nincs ellenfél a hátadban, és befelé nézhetsz a rotálókra.")
            advice = "Tartsd ezt a 0,6–1,0 közötti szélzónás ívet a következő körzárásig, hogy tiszta rálátásod legyen a befutókra."
        elif cp["feats"]["zoneDistRatio"] > 1.05:
            why_parts.append(f"A zónán kívül maradtál (d/R = {cp['feats']['zoneDistRatio']:.2f}), ami növeli a vihar- és zónaőrzési kockázatot.")
            advice = "Használd ki a természetes fedezékeket vagy járművet a mielőbbi bejutáshoz a 0,6–0,95 közötti külső gyűrűbe."

        # Determine severity
        if team_deaths_win or dw <= -1.2 or dr >= 0.30 or sum_taken >= 45 or (win_fights and any(f["outcome"] == "Lost" for f in win_fights)):
            severity = "negative"
        elif dw >= 1.2 or dr <= -0.30 or (win_fights and any(f["outcome"] == "Won" for f in win_fights)) or bool(shield_heals):
            severity = "positive"
        else:
            severity = "neutral"

        # Concise headline
        if team_deaths_win:
            title = f"Csapattárs kiesése ({team_deaths_win[0]['victim']})"
        elif win_fights:
            f0 = win_fights[0]
            title = f"Harc ({f0['outcome']}): {f0['attacker']} vs {f0['opponent']}"
        elif storm_starts:
            title = f"{storm_starts[0]['idx'] + 1}. Viharzóna indulása"
        elif shield_heals:
            title = f"Pajzsfeltöltés ({shield_heals[0][0]})"
        elif dw >= 1.2:
            title = f"Esélyugrás (+{dw:.1f} pp)"
        elif dw <= -1.2:
            title = f"Esélyesés ({dw:.1f} pp)"
        elif dr <= -0.30:
            title = f"Helyezésjavulás ({dr:.2f} hely)"
        else:
            title = f"Taktikai fordulópont ({fmt_mmss(seek_t)})"

        coach_events.append(
            {
                "t": round(seek_t, 2),
                "tCkpt": t_curr,
                "severity": severity,
                "deltaWinPp": dw,
                "deltaRank": dr,
                "title": title,
                "whatHappened": " ".join(what_parts),
                "whyChanged": " ".join(why_parts),
                "advice": advice,
                "drivers": cp["topDrivers"][:4],
            }
        )

    # Match-level summary
    last_cp = checkpoints[-1]
    feats_end = last_cp["feats"]
    avg_hp = sum(c["feats"]["totalHp"] for c in checkpoints) / len(checkpoints)
    avg_spread = sum(c["feats"]["teamSpreadM"] for c in checkpoints) / len(checkpoints)
    pinwheel_share = sum(1 for c in checkpoints if 0.6 <= c["feats"]["zoneDistRatio"] <= 1.0) / len(checkpoints)

    strengths: list[str] = []
    improvements: list[str] = []

    if feats_end["firstHitShare"] >= 0.60:
        strengths.append(f"Erős harckezdeményezés: az első találatok {feats_end['firstHitShare']*100:.0f}%-a a csapaté volt (benchmark: 81,8% nyerési ráta első találatnál).")
    elif feats_end["firstHitShare"] < 0.48:
        improvements.append(f"Első találat arány csak {feats_end['firstHitShare']*100:.0f}% — nyitó lövés nélkül csak 29,2% a harcnyerési esély; törekedj proaktív pozícióból nyitni.")

    if feats_end["dmgTakenRate"] <= 65:
        strengths.append(f"Fegyelmezett sebzésvédelem: csak {feats_end['dmgTakenRate']:.0f} kapott HP/perc (győztes zóna: < 57–60 HP/perc).")
    elif feats_end["dmgTakenRate"] >= 95:
        improvements.append(f"Magas kapott sebzés ({feats_end['dmgTakenRate']:.0f} HP/perc) — használj több terep-fedezéket és bontsd a vesztes pozíciójú csetepatékat.")

    if pinwheel_share >= 0.40:
        strengths.append(f"Tudatos Pinwheel/szélzónás mozgás: a checkpointok {pinwheel_share*100:.0f}%-ában a 0,6–1,0 d/R külső gyűrűben haladtatok.")
    else:
        improvements.append(f"Szélzóna-arány csak {pinwheel_share*100:.0f}% — a 0,6 <= d/R <= 1,0 gyűrűben ritkább a hátbatámadás.")

    if avg_hp >= 175:
        strengths.append(f"Magas életerő-puffer (átlag {avg_hp:.0f} HP+Pajzs a meccs során).")
    elif avg_hp < 155:
        improvements.append(f"Alacsonyabb átlagos HP+Pajzs ({avg_hp:.0f}) — priorizáld a pajzstöltést harcok között.")

    if avg_spread <= 45:
        strengths.append(f"Szoros csapattartás (átlagos távolság: {avg_spread:.1f} m).")
    elif avg_spread > 80:
        improvements.append(f"Nagy csapat-távolság (átlag {avg_spread:.1f} m) — végjátékban célozd a 20 m alatti közelséget.")

    if feats_end["botDmgShare"] > 0.65:
        improvements.append(f"Magas bot-sebzés arány ({feats_end['botDmgShare']*100:.0f}%) — ne pazarolj pozíciót AI botok üldözésére.")

    if not strengths:
        strengths.append(f"Stabil meccsvezetés, záró győzelmi esély: {last_cp['winProb']:.1f}%.")
    if not improvements:
        improvements.append("Kiegyensúlyozott végrehajtás — tartsd a korai első találatokat és az alacsony kapott sebzést.")

    is_win = (owner_obj and owner_obj.get("place") == 1)
    if is_win and last_cp["winProb"] >= 60:
        badge = "Domináns Győzelem"
    elif is_win:
        badge = "Fegyelmezett Győzelem"
    elif last_cp["expRank"] <= 5:
        badge = "Top Végjáték · Esélyes"
    else:
        badge = "Sebzés / Pozíció Tanulság"

    return checkpoints, coach_events, {
        "badge": badge,
        "strengths": strengths[:3],
        "improvements": improvements[:3],
    }


def extract_match_payload(
    json_path: Path,
    df_pred: pd.DataFrame | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract normalized match payload and lightweight index metadata from one cache_json replay."""
    with json_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    match_id = json_path.stem
    meta = raw.get("Metadata") or {}
    match = raw.get("Match") or {}
    owner_meta = raw.get("ReplayOwner") or {}
    owner_id = owner_meta.get("Id")
    owner_team = owner_meta.get("TeamIndex")
    playlist = meta.get("Playlist") or ""

    humans = raw.get("Players") or []
    bots = raw.get("Bots") or []
    all_actors = humans + bots

    owner_obj = next((p for p in humans if p.get("IsReplayOwner") or p.get("Id") == owner_id), None)
    if owner_obj:
        owner_id = owner_obj.get("Id")
        owner_team = owner_obj.get("TeamIndex")

    squad_size_hint = None
    n_teams_hint = None
    if df_pred is not None and not df_pred.empty:
        squad_size_hint = int(df_pred["squad_size"].iloc[0])
        n_teams_hint = int(df_pred["n_teams"].iloc[0])
    else:
        n_teams_hint = int(match.get("TotalTeamsData") or 50)

    mode_group, mode_label = classify_mode(playlist, squad_size_hint)
    length_sec = parse_length_seconds(raw)

    # StormPhases
    storm_raw = match.get("StormPhases") or []
    storm_phases: list[dict[str, Any]] = []
    for sp in storm_raw:
        fc = sp.get("FromCenter") or {}
        tc = sp.get("ToCenter") or {}
        storm_phases.append(
            {
                "idx": int(sp.get("Index", len(storm_phases))),
                "startT": round(float(sp.get("StartT", 0.0)), 2),
                "endT": round(float(sp.get("EndT", 0.0)), 2),
                "fx": round(float(fc.get("X", 0.0)), 1),
                "fy": round(float(fc.get("Y", 0.0)), 1),
                "fr": round(float(sp.get("FromRadius", 0.0)), 1),
                "tx": round(float(tc.get("X", 0.0)), 1),
                "ty": round(float(tc.get("Y", 0.0)), 1),
                "tr": round(float(sp.get("ToRadius", 0.0)), 1),
            }
        )

    # Compute WorldTimeSeconds offset from KillFeed vs Player.DeathTime
    kill_feed = match.get("KillFeed") or []
    kf_final_by_pid: dict[int, float] = {}
    for kf in kill_feed:
        if not kf.get("IsDowned") and not kf.get("IsRevived") and kf.get("PlayerId") is not None:
            wt = kf.get("ReplicatedWorldTimeSecondsDouble")
            if isinstance(wt, (int, float)) and wt > 0:
                kf_final_by_pid[int(kf["PlayerId"])] = float(wt)

    offsets = []
    for actor in all_actors:
        dt = actor.get("DeathTime")
        aid = actor.get("Id")
        if dt is not None and aid in kf_final_by_pid:
            offsets.append(kf_final_by_pid[int(aid)] - float(dt))
    world_time_offset = sorted(offsets)[len(offsets) // 2] if offsets else 0.0

    def get_role(p: dict[str, Any]) -> str:
        if p.get("IsBot"):
            return "bot"
        if p.get("Id") == owner_id or p.get("IsReplayOwner"):
            return "owner"
        if owner_team is not None and p.get("TeamIndex") == owner_team:
            return "teammate"
        return "enemy"

    # Build DamageTaken index across all actors' DamageDealtEvents (since cache_json omits DamageTakenEvents)
    actor_by_id = {p.get("Id"): p for p in all_actors if p.get("Id") is not None}
    dmg_taken_by_pid: dict[int, list[dict[str, Any]]] = {}
    for p in all_actors:
        for de in p.get("DamageDealtEvents") or []:
            vic = de.get("Victim") or {}
            vid = vic.get("Id")
            if vid is None:
                continue
            w_raw = de.get("Weapon") or de.get("WeaponItem") or ""
            dmg_taken_by_pid.setdefault(int(vid), []).append(
                {
                    "t": round(float(de.get("T", 0.0)), 2),
                    "attacker": p.get("Name") or "Ismeretlen",
                    "amt": round(float(de.get("Amount") or 0.0), 1),
                    "weapon": clean_weapon_name(w_raw) if w_raw else "Fegyver / Egyéb",
                    "crit": bool(de.get("IsCritical")),
                    "shield": bool(de.get("IsShield")),
                    "fatal": bool(de.get("IsFatal")),
                }
            )
    for evs in dmg_taken_by_pid.values():
        evs.sort(key=lambda x: x["t"])

    min_x = float("inf")
    max_x = float("-inf")
    min_y = float("inf")
    max_y = float("-inf")

    def expand_bounds(x: float, y: float, r: float = 0.0) -> None:
        nonlocal min_x, max_x, min_y, max_y
        if x - r < min_x:
            min_x = x - r
        if x + r > max_x:
            max_x = x + r
        if y - r < min_y:
            min_y = y - r
        if y + r > max_y:
            max_y = y + r

    for sp in storm_phases:
        expand_bounds(sp["fx"], sp["fy"], sp["fr"])
        expand_bounds(sp["tx"], sp["ty"], sp["tr"])

    players_out: list[dict[str, Any]] = []
    deaths_out: list[dict[str, Any]] = []
    fights_out: list[dict[str, Any]] = []
    seen_death_keys: set[tuple[int, int]] = set()

    # Extract deaths from KillFeed (non-downed) first, with exact coordinates
    for kf in kill_feed:
        if kf.get("IsDowned") or kf.get("IsRevived"):
            continue
        pid = kf.get("PlayerId")
        dl = kf.get("DeathLocation") or {}
        x, y = dl.get("X"), dl.get("Y")
        if pid is None or x is None or y is None or (x == 0 and y == 0):
            continue
        wt = float(kf.get("ReplicatedWorldTimeSecondsDouble") or 0.0)
        actor = actor_by_id.get(int(pid))
        if actor and actor.get("DeathTime") is not None and abs((wt - world_time_offset) - float(actor["DeathTime"])) < 15.0:
            t_death = float(actor["DeathTime"])
        else:
            t_death = max(0.0, wt - world_time_offset) if world_time_offset > 0 else wt
        key = (int(pid), int(round(t_death / 5.0)))
        if key in seen_death_keys:
            continue
        seen_death_keys.add(key)
        expand_bounds(float(x), float(y))
        role = get_role(actor) if actor else ("bot" if kf.get("PlayerIsBot") else "enemy")
        fin_id = kf.get("FinisherOrDowner")
        fin_actor = actor_by_id.get(int(fin_id)) if fin_id is not None else None
        killer_name = (fin_actor.get("Name") if fin_actor else None) or kf.get("FinisherOrDownerName") or "Vihar / Környezet"
        deaths_out.append(
            {
                "t": round(t_death, 2),
                "x": round(float(x), 1),
                "y": round(float(y), 1),
                "victim": (actor.get("Name") if actor else None) or kf.get("PlayerName") or "Ismeretlen",
                "victimId": int(pid),
                "isBot": bool(kf.get("PlayerIsBot")),
                "role": role,
                "killer": killer_name,
                "killerIsBot": bool(kf.get("FinisherOrDownerIsBot")),
            }
        )

    for p in all_actors:
        role = get_role(p)
        is_bot = bool(p.get("IsBot"))
        pid = p.get("Id")
        track = build_track(p)
        for pt in track:
            expand_bounds(pt[1], pt[2])

        p_data = p.get("Data") or {}
        dl = p_data.get("DeathLocation")
        has_valid_dl = bool(dl and (dl.get("X", 0) != 0 or dl.get("Y", 0) != 0))
        if has_valid_dl:
            expand_bounds(float(dl["X"]), float(dl["Y"]))

        # Fallback death entry if Player.DeathTime exists and wasn't already captured from KillFeed
        death_time = p.get("DeathTime")
        if death_time is not None and pid is not None:
            key = (int(pid), int(round(float(death_time) / 5.0)))
            if key not in seen_death_keys:
                coord = (round(float(dl["X"]), 1), round(float(dl["Y"]), 1)) if has_valid_dl else find_position_at_time(track, float(death_time))
                if coord is not None:
                    seen_death_keys.add(key)
                    deaths_out.append(
                        {
                            "t": round(float(death_time), 2),
                            "x": coord[0],
                            "y": coord[1],
                            "victim": p.get("Name") or "Ismeretlen",
                            "victimId": int(pid),
                            "isBot": is_bot,
                            "role": role,
                            "killer": "Ismeretlen",
                            "killerIsBot": False,
                        }
                    )

        if not is_bot or track:
            hp_timeline = [
                [round(float(h["T"]), 2), round(float(h.get("Health", 0.0)), 1), round(float(h.get("Shield", 0.0)), 1)]
                for h in (p.get("HealthTimeline") or [])
            ]

            weapons_out: list[dict[str, Any]] = []
            for ws in p.get("WeaponShots") or []:
                raw_w = ws.get("Weapon") or ""
                items_out = []
                best_rarity = "Common"
                best_shots = -1
                for it in ws.get("Items") or []:
                    r_str = infer_rarity(it.get("Item"), it.get("Rarity"))
                    s_cnt = int(it.get("ShotsFired") or 0)
                    if s_cnt > best_shots:
                        best_shots = s_cnt
                        best_rarity = r_str
                    items_out.append(
                        {
                            "item": it.get("Item"),
                            "rarity": r_str,
                            "shots": s_cnt,
                            "hits": int(it.get("Hits") or 0),
                            "acc": round(float(it.get("Accuracy") or 0.0) * 100.0, 1),
                        }
                    )
                weapons_out.append(
                    {
                        "name": clean_weapon_name(raw_w),
                        "raw": raw_w,
                        "rarity": best_rarity,
                        "shots": int(ws.get("ShotsFired") or 0),
                        "hits": int(ws.get("Hits") or 0),
                        "acc": round(float(ws.get("Accuracy") or 0.0) * 100.0, 1),
                        "items": items_out,
                    }
                )

            dmg_dealt_ev = []
            for de in p.get("DamageDealtEvents") or []:
                vic = de.get("Victim") or {}
                w_raw = de.get("Weapon") or de.get("WeaponItem") or ""
                dmg_dealt_ev.append(
                    {
                        "t": round(float(de.get("T", 0.0)), 2),
                        "victim": vic.get("Name") or "Ismeretlen",
                        "victimTeam": vic.get("TeamIndex"),
                        "victimBot": bool(vic.get("IsBot")),
                        "amt": round(float(de.get("Amount") or 0.0), 1),
                        "weapon": clean_weapon_name(w_raw),
                        "rarity": infer_rarity(de.get("WeaponItem"), de.get("WeaponRarity")),
                        "crit": bool(de.get("IsCritical")),
                        "shield": bool(de.get("IsShield")),
                        "fatal": bool(de.get("IsFatal")),
                        "downed": bool(de.get("VictimWasDowned")),
                    }
                )

            dmg_taken_ev = p.get("DamageTakenEvents") or (dmg_taken_by_pid.get(int(pid), []) if pid is not None else [])

            players_out.append(
                {
                    "id": pid,
                    "name": p.get("Name") or "Ismeretlen",
                    "team": p.get("TeamIndex"),
                    "place": p.get("Placement"),
                    "isBot": is_bot,
                    "role": role,
                    "kills": int(p.get("Kills") or 0),
                    "assists": int(p.get("Assists") or 0),
                    "knocks": int(p.get("Knocks") or 0),
                    "deaths": int(p.get("Deaths") or 0),
                    "deathTime": round_num(death_time, 2),
                    "timeAlive": round_num(p.get("TimeAlive"), 1),
                    "dmgDealt": round(float(p.get("DamageDealt") or 0.0), 1),
                    "dmgTaken": round(float(p.get("DamageTaken") or 0.0), 1),
                    "shotsFired": int(p.get("ShotsFired") or 0),
                    "hits": int(p.get("AccuracyHits") or p.get("Hits") or 0),
                    "acc": round(float(p.get("Accuracy") or 0.0) * 100.0, 1),
                    "posCount": len(track),
                    "track": track,
                    "hp": hp_timeline,
                    "weapons": weapons_out,
                    "dmgDealtEv": dmg_dealt_ev,
                    "dmgTakenEv": dmg_taken_ev,
                }
            )

        if not is_bot:
            for f in p.get("Fights") or []:
                opp = f.get("Opponent") or {}
                fights_out.append(
                    {
                        "attacker": p.get("Name") or "Ismeretlen",
                        "attackerId": pid,
                        "attackerRole": role,
                        "opponent": opp.get("Name") or "Ismeretlen",
                        "opponentId": opp.get("Id"),
                        "oppIsBot": bool(opp.get("IsBot")),
                        "oppTeam": opp.get("TeamIndex"),
                        "start": round(float(f.get("Start") or 0.0), 2),
                        "end": round(float(f.get("End") or 0.0), 2),
                        "dur": round(float(f.get("Duration") or 0.0), 2),
                        "outcome": f.get("Outcome") or "Open",
                        "dmgDealt": round(float(f.get("DamageDealt") or 0.0), 1),
                        "dmgTaken": round(float(f.get("DamageTaken") or 0.0), 1),
                        "hitsDealt": int(f.get("HitsDealt") or 0),
                        "hitsTaken": int(f.get("HitsTaken") or 0),
                        "ttk": round_num(f.get("TimeToKill"), 2),
                        "ttkKnock": round_num(f.get("TimeToKnock"), 2),
                        "isEndgame": bool(f.get("IsEndgame")),
                    }
                )

    fights_out.sort(key=lambda item: item["start"])
    deaths_out.sort(key=lambda item: item["t"])

    # Map objects from ChannelsOpened (cache_json) or MapObjectArchetypes (legacy)
    map_objects: list[dict[str, Any]] = []
    seen_guids: set[int] = set()
    channels_opened = raw.get("ChannelsOpened") or []
    if channels_opened:
        for smp in channels_opened:
            arch_name = smp.get("Archetype") or ""
            cat, label = classify_map_object(arch_name)
            if cat == "other":
                continue
            guid = smp.get("ActorGuid")
            if isinstance(guid, int) and guid in seen_guids:
                continue
            if isinstance(guid, int):
                seen_guids.add(guid)
            loc = smp.get("Location") or {}
            x, y = loc.get("X"), loc.get("Y")
            if x is None or y is None or (x == 0 and y == 0):
                continue
            map_objects.append(
                {
                    "type": cat,
                    "label": label,
                    "archetype": arch_name,
                    "t": round(float(smp.get("T") or 0.0), 2),
                    "x": round(float(x), 1),
                    "y": round(float(y), 1),
                }
            )
    else:
        for arch in raw.get("MapObjectArchetypes") or []:
            arch_name = arch.get("Archetype") or ""
            cat, label = classify_map_object(arch_name)
            if cat == "other":
                continue
            for smp in arch.get("Samples") or []:
                guid = smp.get("ActorGuid")
                if isinstance(guid, int) and guid in seen_guids:
                    continue
                if isinstance(guid, int):
                    seen_guids.add(guid)
                loc = smp.get("Location") or {}
                x, y = loc.get("X"), loc.get("Y")
                if x is None or y is None or (x == 0 and y == 0):
                    continue
                map_objects.append(
                    {
                        "type": cat,
                        "label": label,
                        "archetype": arch_name,
                        "t": round(float(smp.get("T") or 0.0), 2),
                        "x": round(float(x), 1),
                        "y": round(float(y), 1),
                    }
                )

    if min_x == float("inf"):
        min_x, max_x, min_y, max_y = -150000.0, 150000.0, -150000.0, 150000.0

    span_x = max(10000.0, max_x - min_x)
    span_y = max(10000.0, max_y - min_y)
    pad_x = span_x * 0.04
    pad_y = span_y * 0.04

    sample_pos = None
    sample_fight = None
    sample_dmg = None
    if owner_obj:
        sample_pos = (owner_obj.get("Movement") or owner_obj.get("Positions") or [None])[0]
        sample_fight = (owner_obj.get("Fights") or [None])[0]
        sample_dmg = (owner_obj.get("DamageDealtEvents") or [None])[0]
    if sample_pos is None:
        sample_pos = next(((p.get("Movement") or p.get("Positions") or [None])[0] for p in humans if (p.get("Movement") or p.get("Positions"))), None)
    if sample_fight is None:
        sample_fight = next((p["Fights"][0] for p in humans if p.get("Fights")), None)
    if sample_dmg is None:
        sample_dmg = next((p["DamageDealtEvents"][0] for p in humans if p.get("DamageDealtEvents")), None)

    raw_samples = {
        "Position": sample_pos,
        "StormPhase": storm_raw[0] if storm_raw else None,
        "DamageDealtEvent": sample_dmg,
        "Fight": sample_fight,
        "KillFeed": kill_feed[0] if kill_feed else None,
    }

    checkpoints, coach_events, coach_summary = extract_checkpoints_and_coach(
        match_id=match_id,
        df_pred=df_pred,
        players_out=players_out,
        deaths_out=deaths_out,
        fights_out=fights_out,
        storm_phases=storm_phases,
        owner_id=owner_id,
        owner_team=owner_team,
    )

    recorded_at = str(meta.get("RecordedAt") or "")
    date_str = recorded_at[:16].replace("T", " ") if recorded_at else match_id
    placement = int(owner_obj.get("Placement") if owner_obj and owner_obj.get("Placement") is not None else (owner_meta.get("Placement") or 99))
    is_win = placement == 1
    team_kills = sum(int(p.get("Kills") or 0) for p in humans if p.get("TeamIndex") == owner_team)
    owner_kills = int(owner_obj.get("Kills") or 0) if owner_obj else 0
    owner_acc = round(float(owner_obj.get("Accuracy") or 0.0) * 100.0, 1) if owner_obj else 0.0
    owner_dmg = round(float(owner_obj.get("DamageDealt") or 0.0), 1) if owner_obj else 0.0
    owner_taken = round(float(owner_obj.get("DamageTaken") or 0.0), 1) if owner_obj else 0.0

    end_win_prob = checkpoints[-1]["winProb"] if checkpoints else None
    end_exp_rank = checkpoints[-1]["expRank"] if checkpoints else None
    win_tag = " (WIN)" if is_win else ""
    label = f"[{date_str}] · {mode_label} · #{placement}{win_tag} · {fmt_mmss(length_sec)} · {team_kills} TK"

    index_entry = {
        "id": match_id,
        "label": label,
        "recordedAt": recorded_at,
        "dateStr": date_str,
        "modeLabel": mode_label,
        "modeGroup": mode_group,
        "placement": placement,
        "isWin": is_win,
        "nTeams": n_teams_hint,
        "kills": owner_kills,
        "teamKills": team_kills,
        "lengthSec": length_sec,
        "hasPredictions": len(checkpoints) > 0,
        "endWinProb": end_win_prob,
        "endExpRank": end_exp_rank,
    }

    payload = {
        "id": match_id,
        "label": label,
        "modeLabel": mode_label,
        "modeGroup": mode_group,
        "metadata": {
            "recordedAt": recorded_at,
            "dateStr": date_str,
            "playlist": playlist,
            "map": (meta.get("Map") or "").split("/")[-1],
            "version": (meta.get("FortniteVersion") or "").replace("++Fortnite+Release-", "v"),
            "lengthSec": length_sec,
            "totalHumans": len(humans),
            "totalBots": len(bots),
            "nTeams": n_teams_hint,
            "ownerId": owner_id,
            "ownerName": owner_obj.get("Name") if owner_obj else owner_meta.get("Name"),
            "ownerTeam": owner_team,
            "placement": placement,
            "isWin": is_win,
            "winningTeam": match.get("WinningTeam"),
            "teamKills": team_kills,
            "ownerKills": owner_kills,
            "ownerAcc": owner_acc,
            "ownerDmgDealt": owner_dmg,
            "ownerDmgTaken": owner_taken,
            "stormPhaseCount": len(storm_phases),
            "hasPredictions": len(checkpoints) > 0,
        },
        "bounds": {
            "minX": round(min_x - pad_x, 1),
            "maxX": round(max_x + pad_x, 1),
            "minY": round(min_y - pad_y, 1),
            "maxY": round(max_y + pad_y, 1),
        },
        "stormPhases": storm_phases,
        "players": players_out,
        "deaths": deaths_out,
        "mapObjects": map_objects,
        "fights": fights_out,
        "checkpoints": checkpoints,
        "coachEvents": coach_events,
        "coachSummary": coach_summary,
        "rawSamples": raw_samples,
    }
    return index_entry, payload


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="hu">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Fortnite Meccs Elemző · 96 Meccs · Taktikai Replay &amp; AI Coach</title>
<style>
  :root {
    --bg: #070b14;
    --bg-panel: #0d1424;
    --bg-elev: #131c31;
    --bg-hover: #192540;
    --border: #1e293b;
    --border-strong: #334155;
    --text: #f1f5f9;
    --text-dim: #94a3b8;
    --text-muted: #64748b;
    --owner: #10b981;
    --owner-cyan: #06b6d4;
    --teammate: #38bdf8;
    --enemy: #f59e0b;
    --enemy-rose: #f43f5e;
    --bot: #64748b;
    --storm: #a855f7;
    --danger: #ef4444;
    --gold: #eab308;
    --mono: 'JetBrains Mono', 'Cascadia Code', 'Fira Code', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
  }

  * { box-sizing: border-box; }

  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 13px;
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
  }

  .num { font-family: var(--mono); font-variant-numeric: tabular-nums; }

  /* Header & Match Selector */
  .topbar {
    position: sticky;
    top: 0;
    z-index: 50;
    background: rgba(7, 11, 20, 0.94);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
    padding: 10px 18px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
  }

  .brand-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: linear-gradient(135deg, var(--owner), var(--owner-cyan));
    box-shadow: 0 0 12px rgba(16, 185, 129, 0.7);
  }

  .brand-title { font-size: 15px; font-weight: 700; letter-spacing: -0.01em; }
  .brand-sub { font-size: 11px; color: var(--text-dim); }

  .selector-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    max-width: 100%;
    min-width: 0;
  }

  .chip-group {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    background: var(--bg-panel);
    padding: 3px;
    border-radius: 8px;
    border: 1px solid var(--border);
    max-width: 100%;
    min-width: 0;
  }

  .chip-btn {
    border: 1px solid transparent;
    background: transparent;
    color: var(--text-dim);
    padding: 4px 9px;
    border-radius: 6px;
    cursor: pointer;
    font-size: 11px;
    font-weight: 600;
    font-family: var(--sans);
    transition: all 0.12s ease;
  }

  .chip-btn:hover { color: var(--text); background: var(--bg-elev); }
  .chip-btn.active {
    background: rgba(16, 185, 129, 0.16);
    color: #34d399;
    border-color: rgba(16, 185, 129, 0.45);
  }

  .match-nav {
    display: flex;
    align-items: center;
    gap: 5px;
    max-width: 100%;
    min-width: 0;
  }

  .nav-arrow {
    background: var(--bg-panel);
    border: 1px solid var(--border-strong);
    color: var(--text);
    border-radius: 6px;
    padding: 5px 9px;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
    flex-shrink: 0;
  }

  .nav-arrow:hover:not(:disabled) { border-color: var(--owner-cyan); color: #67e8f9; }
  .nav-arrow:disabled { opacity: 0.35; cursor: not-allowed; }

  #matchSelect {
    background: var(--bg-panel);
    border: 1px solid var(--border-strong);
    color: var(--text);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
    font-family: var(--mono);
    max-width: 440px;
    min-width: 0;
    text-overflow: ellipsis;
    cursor: pointer;
  }

  /* Main container */
  .container {
    max-width: 1560px;
    margin: 0 auto;
    padding: 14px 18px 28px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }

  /* KPI Strip */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px;
  }

  .kpi-card {
    background: var(--bg-panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }

  .kpi-label {
    font-size: 11px;
    color: var(--text-dim);
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 3px;
  }

  .kpi-val {
    font-size: 18px;
    font-weight: 700;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
  }

  .kpi-sub { font-size: 11px; color: var(--text-muted); margin-top: 2px; }

  /* Workspace */
  .workspace {
    display: grid;
    grid-template-columns: minmax(420px, 620px) minmax(400px, 1fr);
    gap: 14px;
    align-items: start;
  }

  @media (max-width: 1100px) {
    .workspace { grid-template-columns: 1fr; }
  }

  .workspace > *, .right-col > * { min-width: 0; }

  .panel {
    background: var(--bg-panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    min-width: 0;
  }

  .panel-header {
    padding: 9px 14px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
    background: rgba(19, 28, 49, 0.55);
  }

  .panel-title {
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text);
  }

  /* Map Canvas */
  .map-wrap {
    position: relative;
    width: 100%;
    aspect-ratio: 1 / 1;
    background: #050811;
    overflow: hidden;
    user-select: none;
  }

  #mapCanvas { width: 100%; height: 100%; display: block; cursor: grab; }
  #mapCanvas:active { cursor: grabbing; }

  .map-hud-tl {
    position: absolute;
    top: 10px;
    left: 10px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    pointer-events: none;
  }

  .hud-pill {
    background: rgba(7, 11, 20, 0.85);
    border: 1px solid var(--border-strong);
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 11px;
    color: var(--text);
    backdrop-filter: blur(4px);
    display: inline-flex;
    align-items: center;
    gap: 6px;
    width: fit-content;
  }

  .map-hud-tr {
    position: absolute;
    top: 10px;
    right: 10px;
    display: flex;
    gap: 5px;
  }

  .btn-mini {
    background: rgba(13, 20, 36, 0.9);
    border: 1px solid var(--border-strong);
    color: var(--text-dim);
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
    font-family: var(--sans);
  }
  .btn-mini:hover { color: var(--text); border-color: var(--owner-cyan); }

  .map-tooltip {
    position: absolute;
    pointer-events: none;
    z-index: 30;
    background: rgba(7, 11, 20, 0.95);
    border: 1px solid var(--border-strong);
    border-radius: 7px;
    padding: 7px 10px;
    font-size: 11px;
    min-width: 170px;
    max-width: 260px;
    box-shadow: 0 10px 25px rgba(0, 0, 0, 0.55);
    display: none;
  }

  .tt-flags { display: flex; flex-wrap: wrap; gap: 3px; margin-top: 4px; }
  .flag-chip {
    font-size: 10px;
    padding: 1px 5px;
    border-radius: 4px;
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.35);
    color: #7dd3fc;
    font-family: var(--mono);
  }
  .flag-chip.warn { background: rgba(244, 63, 94, 0.16); border-color: rgba(244, 63, 94, 0.4); color: #fda4af; }
  .flag-chip.storm { background: rgba(168, 85, 247, 0.18); border-color: rgba(168, 85, 247, 0.45); color: #d8b4fe; }

  /* Controls */
  .controls-bar {
    padding: 10px 14px;
    border-top: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 9px;
    background: var(--bg-panel);
  }

  .scrubber-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .play-btn {
    background: var(--owner);
    color: #03150e;
    border: none;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 700;
    font-size: 12px;
    cursor: pointer;
    min-width: 82px;
  }
  .play-btn.playing { background: var(--enemy); color: #1a0d02; }

  .speed-group { display: flex; gap: 3px; flex-shrink: 0; }
  .spd-btn {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    color: var(--text-dim);
    border-radius: 5px;
    padding: 4px 7px;
    font-size: 11px;
    font-family: var(--mono);
    cursor: pointer;
  }
  .spd-btn.active {
    background: rgba(6, 182, 212, 0.18);
    border-color: var(--owner-cyan);
    color: #67e8f9;
    font-weight: 700;
  }

  input[type="range"].scrubber { flex: 1 1 160px; min-width: 140px; accent-color: var(--owner-cyan); cursor: pointer; }
  .toggles-row { display: flex; flex-wrap: wrap; gap: 6px; }
  .toggle-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 8px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--bg-elev);
    color: var(--text-dim);
    font-size: 11px;
    cursor: pointer;
    user-select: none;
  }
  .toggle-pill.active { color: var(--text); border-color: var(--border-strong); background: var(--bg-hover); }
  .swatch { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }

  .relevancy-note {
    font-size: 11px;
    color: var(--text-dim);
    background: rgba(245, 158, 11, 0.08);
    border: 1px solid rgba(245, 158, 11, 0.25);
    border-radius: 6px;
    padding: 6px 10px;
  }

  /* Right Column: Live Predictions + Dual Chart + Coach */
  .right-col { display: flex; flex-direction: column; gap: 14px; }

  .live-pred-strip {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    padding: 10px 12px 4px;
  }

  .pred-box {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 11px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }

  .pred-label { font-size: 10px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--text-dim); }
  .pred-main { font-size: 20px; font-weight: 700; font-family: var(--mono); }
  .pred-sub { font-size: 11px; color: var(--text-muted); }

  .delta-pill {
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 700;
    padding: 3px 7px;
    border-radius: 5px;
    white-space: nowrap;
  }
  .delta-pos { background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.4); }
  .delta-neg { background: rgba(244, 63, 94, 0.16); color: #fda4af; border: 1px solid rgba(244, 63, 94, 0.4); }
  .delta-flat { background: rgba(148, 163, 184, 0.14); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.3); }

  .chart-wrap { position: relative; padding: 6px 12px 10px; }
  #predCanvas { width: 100%; height: 175px; display: block; cursor: crosshair; margin-bottom: 6px; }
  #hpCanvas { width: 100%; height: 175px; display: block; cursor: crosshair; }

  .chart-tooltip {
    position: absolute;
    pointer-events: none;
    z-index: 25;
    background: rgba(7, 11, 20, 0.95);
    border: 1px solid var(--border-strong);
    border-radius: 6px;
    padding: 6px 9px;
    font-size: 11px;
    display: none;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.5);
  }

  .chart-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 11px;
    color: var(--text-dim);
    margin-top: 6px;
  }

  /* AI Coach Panel */
  .coach-body { padding: 10px 12px 12px; display: flex; flex-direction: column; gap: 10px; }

  .coach-summary-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }
  @media (max-width: 720px) { .coach-summary-grid { grid-template-columns: 1fr; } }

  .coach-box {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 10px;
    font-size: 11px;
  }
  .coach-box ul { margin: 4px 0 0; padding-left: 16px; color: var(--text-dim); }
  .coach-box li { margin-bottom: 3px; }

  .drivers-wrap {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 10px;
  }

  .driver-row {
    display: grid;
    grid-template-columns: 165px 1fr 68px;
    align-items: center;
    gap: 8px;
    font-size: 11px;
    margin-top: 4px;
  }
  .driver-bar-track {
    height: 7px;
    background: #070b14;
    border-radius: 4px;
    position: relative;
    overflow: hidden;
  }
  .driver-bar-fill { height: 100%; border-radius: 4px; }

  .coach-feed {
    display: flex;
    flex-direction: column;
    gap: 7px;
    max-height: 300px;
    overflow-y: auto;
    padding-right: 3px;
  }

  .coach-card {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-left: 3px solid var(--text-muted);
    border-radius: 7px;
    padding: 8px 10px;
    cursor: pointer;
    transition: background 0.12s ease, border-color 0.12s ease;
  }
  .coach-card:hover { background: var(--bg-hover); }
  .coach-card.positive { border-left-color: var(--owner); }
  .coach-card.negative { border-left-color: var(--enemy-rose); }
  .coach-card.neutral { border-left-color: var(--storm); }
  .coach-card.active-card {
    background: rgba(6, 182, 212, 0.12);
    border-color: rgba(6, 182, 212, 0.55);
  }

  .coach-card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    margin-bottom: 4px;
  }

  .coach-field { font-size: 11px; color: var(--text-dim); margin-top: 3px; }
  .coach-field strong { color: var(--text); }
  .coach-advice {
    margin-top: 5px;
    padding: 4px 7px;
    border-radius: 5px;
    background: rgba(16, 185, 129, 0.08);
    border: 1px solid rgba(16, 185, 129, 0.22);
    font-size: 11px;
    color: #a7f3d0;
  }

  /* Live Team Cards */
  .live-cards {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
    gap: 8px;
    padding: 10px 12px;
  }
  .live-unit {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 10px;
    font-size: 11px;
  }
  .bar-track { height: 5px; background: #0a0f1d; border-radius: 3px; overflow: hidden; margin-top: 4px; }
  .bar-hp { height: 100%; background: var(--owner); }
  .bar-sh { height: 100%; background: var(--teammate); }

  /* Tabs & Tables */
  .tabs-header {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    padding: 8px 12px;
    border-bottom: 1px solid var(--border);
    background: rgba(19, 28, 49, 0.55);
  }
  .tab-btn {
    background: transparent;
    border: 1px solid transparent;
    color: var(--text-dim);
    padding: 6px 12px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    font-family: var(--sans);
  }
  .tab-btn:hover { color: var(--text); background: var(--bg-elev); }
  .tab-btn.active { background: rgba(6, 182, 212, 0.14); border-color: rgba(6, 182, 212, 0.4); color: #67e8f9; }
  .tab-body { padding: 12px 14px; }
  .filter-bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 10px; }

  select.ctrl-select {
    background: var(--bg-elev);
    border: 1px solid var(--border-strong);
    color: var(--text);
    border-radius: 6px;
    padding: 5px 9px;
    font-size: 12px;
    font-family: var(--sans);
  }

  .table-scroll {
    overflow-x: auto;
    max-height: 410px;
    overflow-y: auto;
    border: 1px solid var(--border);
    border-radius: 7px;
  }

  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th {
    position: sticky;
    top: 0;
    z-index: 5;
    background: #10192d;
    color: var(--text-dim);
    font-weight: 600;
    text-align: left;
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
    cursor: pointer;
    user-select: none;
  }
  th:hover { color: var(--text); }
  td { padding: 7px 10px; border-bottom: 1px solid rgba(30, 41, 59, 0.6); white-space: nowrap; }
  tr.clickable { cursor: pointer; }
  tr.clickable:hover td { background: rgba(56, 189, 248, 0.08); }
  tr.selected td { background: rgba(16, 185, 129, 0.14); }

  .badge {
    display: inline-block;
    padding: 1px 6px;
    border-radius: 4px;
    font-size: 10px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }
  .b-won { background: rgba(16, 185, 129, 0.18); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.4); }
  .b-lost { background: rgba(244, 63, 94, 0.18); color: #fda4af; border: 1px solid rgba(244, 63, 94, 0.4); }
  .b-open { background: rgba(148, 163, 184, 0.15); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.35); }
  .b-crit { background: rgba(234, 179, 8, 0.2); color: #fde047; }
  .b-shield { background: rgba(56, 189, 248, 0.2); color: #7dd3fc; }
  .b-fatal { background: rgba(244, 63, 94, 0.22); color: #fda4af; }

  .rarity-Common { color: #cbd5e1; }
  .rarity-Uncommon { color: #4ade80; }
  .rarity-Rare { color: #38bdf8; }
  .rarity-Epic { color: #c084fc; }
  .rarity-Legendary { color: #fb923c; }
  .rarity-Mythic { color: #facc15; }
  .rarity-Exotic { color: #2dd4bf; }

  .split-grid { display: grid; grid-template-columns: minmax(320px, 1fr) minmax(360px, 1.3fr); gap: 12px; }
  @media (max-width: 980px) { .split-grid { grid-template-columns: 1fr; } }

  @media (max-width: 640px) {
    .topbar { position: static; padding: 10px 12px; }
    .container { padding: 10px 10px 24px; }
    .selector-bar { width: 100%; }
    .match-nav { width: 100%; max-width: 100%; min-width: 0; }
    #matchSelect { flex: 1 1 0%; width: 100%; max-width: 100%; min-width: 0; }
    .live-pred-strip { grid-template-columns: 1fr; }
    .driver-row { grid-template-columns: minmax(110px, 145px) 1fr 56px; gap: 6px; }
    select.ctrl-select { max-width: 100%; }
  }
  .schema-tabs { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
  pre.json-box {
    background: #050811;
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 12px;
    font-family: var(--mono);
    font-size: 11px;
    color: #cbd5e1;
    overflow: auto;
    max-height: 400px;
    margin: 0;
    line-height: 1.5;
  }
</style>
</head>
<body>

<header class="topbar">
  <div class="brand">
    <div class="brand-dot"></div>
    <div>
      <div class="brand-title">Fortnite Taktikai Meccs Elemző &amp; AI Coach</div>
      <div class="brand-sub" id="matchSubtitle">Betöltés...</div>
    </div>
  </div>
  <div class="selector-bar">
    <div class="chip-group" id="modeChips"></div>
    <div class="match-nav">
      <button class="nav-arrow" id="btnPrevMatch" title="Újabb meccs">◀</button>
      <select id="matchSelect"></select>
      <button class="nav-arrow" id="btnNextMatch" title="Régebbi meccs">▶</button>
    </div>
  </div>
</header>

<main class="container">
  <section class="kpi-grid" id="kpiGrid"></section>

  <section class="workspace">
    <!-- Left: 2D Tactical Map -->
    <div class="panel">
      <div class="panel-header">
        <span class="panel-title">2D Taktikai Térkép (1:1)</span>
        <span class="num" id="clockDisplay" style="font-size: 12px; color: #67e8f9; font-weight: 700;">00:00 / 00:00</span>
      </div>
      <div class="map-wrap" id="mapWrap">
        <canvas id="mapCanvas"></canvas>
        <div class="map-hud-tl">
          <div class="hud-pill" id="stormBadge">Vihar: —</div>
          <div class="hud-pill" id="zoomBadge">Zoom: 1.0x</div>
        </div>
        <div class="map-hud-tr">
          <button class="btn-mini" id="btnZoomStorm" title="Nagyítás az aktuális viharzónára">Vihar zóna</button>
          <button class="btn-mini" id="btnResetView" title="Teljes pálya visszaállítása">Teljes pálya</button>
        </div>
        <div class="map-tooltip" id="mapTooltip"></div>
      </div>
      <div class="controls-bar">
        <div class="scrubber-row">
          <button class="play-btn" id="btnPlay">▶ Lejátszás</button>
          <input type="range" class="scrubber" id="timeScrubber" min="0" max="1000" step="0.2" value="0" />
          <div class="speed-group" id="speedGroup">
            <button class="spd-btn active" data-speed="1">1x</button>
            <button class="spd-btn" data-speed="2">2x</button>
            <button class="spd-btn" data-speed="5">5x</button>
            <button class="spd-btn" data-speed="10">10x</button>
          </div>
        </div>
        <div class="toggles-row" id="layerToggles"></div>
        <div class="relevancy-note">
          <strong>Relevanciabuborék:</strong> A Fortnite kliens-replay csak a tulajdonos körüli ~300–500 m-es hálózati buborékon belüli ellenfelekről és botokról rögzít pozíciót — ezért az ellenfél-útvonalak a buborékba belépéskor jelennek meg, kilépéskor eltűnnek.
        </div>
      </div>
      <div class="panel-header" style="border-top:1px solid var(--border);">
        <span class="panel-title">Aktív Csapattagok</span>
        <span id="aliveCounter" class="num" style="font-size: 11px; color: var(--text-dim);">—</span>
      </div>
      <div class="live-cards" id="liveTeamCards"></div>
    </div>

    <!-- Right: Live Win% & Placement + HP/Shield Dual Chart + AI Coach -->
    <div class="right-col">
      <div class="panel">
        <div class="panel-header">
          <span class="panel-title">Életerő, Pajzs, Győzelmi Esély &amp; Várható Helyezés</span>
          <select class="ctrl-select" id="hpPlayerSelect"></select>
        </div>
        <div class="live-pred-strip">
          <div class="pred-box">
            <div>
              <div class="pred-label">Aktuális Győzelmi Esély P(Win|t)</div>
              <div class="pred-main" id="liveWinVal" style="color: var(--owner);">—</div>
              <div class="pred-sub" id="liveWinSub">OOF dinamikus modell</div>
            </div>
            <div class="delta-pill delta-flat" id="liveWinDelta">—</div>
          </div>
          <div class="pred-box">
            <div>
              <div class="pred-label">Aktuális Várható Helyezés E[Place|t]</div>
              <div class="pred-main" id="liveRankVal" style="color: var(--teammate);">—</div>
              <div class="pred-sub" id="liveRankSub">—</div>
            </div>
            <div class="delta-pill delta-flat" id="liveRankDelta">—</div>
          </div>
        </div>
        <div class="chart-wrap">
          <canvas id="predCanvas"></canvas>
          <canvas id="hpCanvas"></canvas>
          <div class="chart-tooltip" id="chartTooltip"></div>
          <div class="chart-legend">
            <span><span class="swatch" style="background: var(--owner);"></span> Győzelmi esély % / HP</span>
            <span><span class="swatch" style="background: var(--teammate);"></span> Várható helyezés / Pajzs</span>
            <span><span class="swatch" style="background: var(--enemy);"></span> Okozott sebzés</span>
            <span><span class="swatch" style="background: var(--enemy-rose);"></span> Kapott sebzés</span>
            <span><span class="swatch" style="background: var(--storm);"></span> Vihar fázis</span>
            <span style="color: var(--text-muted); margin-left: auto;">Kattints bármelyik grafikonra az ugráshoz</span>
          </div>
        </div>
      </div>

      <!-- AI Coach Panel -->
      <div class="panel">
        <div class="panel-header">
          <span class="panel-title">AI Coach · Miért változott &amp; Mit lehetett volna jobban csinálni?</span>
          <div style="display:flex; gap:5px; align-items:center;">
            <span class="badge b-won" id="coachBadge">—</span>
            <select class="ctrl-select" id="coachFilterSel" style="padding:3px 7px; font-size:11px;">
              <option value="all">Minden fordulópont</option>
              <option value="positive">Pozitív ▲</option>
              <option value="negative">Figyelmeztetés ▼</option>
            </select>
          </div>
        </div>
        <div class="coach-body">
          <div class="coach-summary-grid" id="coachSummaryGrid"></div>
          <div class="drivers-wrap" id="liveDriversBox"></div>
          <div class="coach-feed" id="coachFeed"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- Bottom Interactive Tabs -->
  <section class="panel">
    <div class="tabs-header" id="tabsHeader">
      <button class="tab-btn active" data-tab="fights">Harcok &amp; TTK</button>
      <button class="tab-btn" data-tab="weapons">Fegyverek &amp; Sebzések</button>
      <button class="tab-btn" data-tab="players">Játékoslista (Humánok)</button>
      <button class="tab-btn" data-tab="deaths">Eliminációs Napló</button>
      <button class="tab-btn" data-tab="schema">Nyers Adatstruktúra (Minta JSON)</button>
    </div>
    <div class="tab-body" id="tabBody"></div>
  </section>
</main>

<script>
  window.__MATCH_CACHE = window.__MATCH_CACHE || {};
  window.__MATCH_WAITERS = window.__MATCH_WAITERS || {};
  window.__registerMatchData = function (id, payload) {
    window.__MATCH_CACHE[id] = payload;
    const waiters = window.__MATCH_WAITERS[id];
    if (waiters) {
      delete window.__MATCH_WAITERS[id];
      waiters.forEach((cb) => cb(payload));
    }
  };
</script>
<script id="match-index" type="application/json">__MATCH_INDEX_JSON__</script>
<script>__FEATURED_MATCH_REGISTER_JS__</script>
<script>
(function () {
  "use strict";

  const MATCH_INDEX = JSON.parse(document.getElementById("match-index").textContent);

  const STATE = {
    matchId: "__FEATURED_MATCH_ID__",
    modeFilter: "all", // all | win | duo | trio | reload
    t: 0,
    playing: false,
    speed: 1,
    lastFrameMs: 0,
    activeTab: "fights",
    fightFilter: "owner",
    coachFilter: "all",
    weaponPlayerId: null,
    hpPlayerId: null,
    highlightedPlayerId: null,
    schemaKey: "Position",
    playerSort: { col: "place", asc: true },
    layers: {
      teammates: true,
      enemies: true,
      bots: false,
      trails: true,
      deaths: true,
      mapObjects: true,
    },
    view: {
      zoom: 1,
      panX: 0,
      panY: 0,
      dragging: false,
      lastX: 0,
      lastY: 0,
    },
  };

  if (!window.__MATCH_CACHE[STATE.matchId] && MATCH_INDEX.length > 0) {
    STATE.matchId = MATCH_INDEX[0].id;
  }

  const ROLE_COLORS = {
    owner: "#10b981",
    ownerGlow: "rgba(6, 182, 212, 0.38)",
    teammate: "#38bdf8",
    enemy: "#f59e0b",
    bot: "#64748b",
  };

  const LAYER_DEFS = [
    { key: "teammates", label: "Csapattársak", color: "#38bdf8" },
    { key: "enemies", label: "Ellenfél humánok", color: "#f59e0b" },
    { key: "bots", label: "Botok", color: "#64748b" },
    { key: "trails", label: "Útvonalak", color: "#06b6d4" },
    { key: "deaths", label: "Halálpontok", color: "#f43f5e" },
    { key: "mapObjects", label: "Pályaobjektumok", color: "#a855f7" },
  ];

  // DOM refs
  const modeChipsEl = document.getElementById("modeChips");
  const matchSelectEl = document.getElementById("matchSelect");
  const btnPrevMatch = document.getElementById("btnPrevMatch");
  const btnNextMatch = document.getElementById("btnNextMatch");
  const matchSubtitleEl = document.getElementById("matchSubtitle");
  const kpiGridEl = document.getElementById("kpiGrid");
  const mapWrapEl = document.getElementById("mapWrap");
  const mapCanvas = document.getElementById("mapCanvas");
  const mapCtx = mapCanvas.getContext("2d");
  const mapTooltipEl = document.getElementById("mapTooltip");
  const stormBadgeEl = document.getElementById("stormBadge");
  const zoomBadgeEl = document.getElementById("zoomBadge");
  const clockDisplayEl = document.getElementById("clockDisplay");
  const timeScrubberEl = document.getElementById("timeScrubber");
  const btnPlay = document.getElementById("btnPlay");
  const speedGroupEl = document.getElementById("speedGroup");
  const layerTogglesEl = document.getElementById("layerToggles");
  const hpPlayerSelectEl = document.getElementById("hpPlayerSelect");
  const predCanvas = document.getElementById("predCanvas");
  const predCtx = predCanvas.getContext("2d");
  const hpCanvas = document.getElementById("hpCanvas");
  const hpCtx = hpCanvas.getContext("2d");
  const chartTooltipEl = document.getElementById("chartTooltip");
  const liveWinValEl = document.getElementById("liveWinVal");
  const liveWinSubEl = document.getElementById("liveWinSub");
  const liveWinDeltaEl = document.getElementById("liveWinDelta");
  const liveRankValEl = document.getElementById("liveRankVal");
  const liveRankSubEl = document.getElementById("liveRankSub");
  const liveRankDeltaEl = document.getElementById("liveRankDelta");
  const coachBadgeEl = document.getElementById("coachBadge");
  const coachFilterSelEl = document.getElementById("coachFilterSel");
  const coachSummaryGridEl = document.getElementById("coachSummaryGrid");
  const liveDriversBoxEl = document.getElementById("liveDriversBox");
  const coachFeedEl = document.getElementById("coachFeed");
  const liveTeamCardsEl = document.getElementById("liveTeamCards");
  const aliveCounterEl = document.getElementById("aliveCounter");
  const tabsHeaderEl = document.getElementById("tabsHeader");
  const tabBodyEl = document.getElementById("tabBody");

  function currentMatch() {
    return window.__MATCH_CACHE[STATE.matchId];
  }

  function loadMatch(id) {
    return new Promise((resolve, reject) => {
      if (window.__MATCH_CACHE[id]) {
        resolve(window.__MATCH_CACHE[id]);
        return;
      }
      if (!window.__MATCH_WAITERS[id]) {
        window.__MATCH_WAITERS[id] = [];
        const s = document.createElement("script");
        s.src = `match_data/${id}.js`;
        s.async = true;
        s.onerror = () => {
          delete window.__MATCH_WAITERS[id];
          reject(new Error(`Nem tölthető be: match_data/${id}.js`));
        };
        document.head.appendChild(s);
      }
      window.__MATCH_WAITERS[id].push(resolve);
    });
  }

  async function selectMatch(id) {
    if (!id) return;
    STATE.playing = false;
    updatePlayBtn();
    STATE.matchId = id;
    renderSelectorBar();
    matchSubtitleEl.textContent = "Meccs betöltése...";
    try {
      await loadMatch(id);
      STATE.t = 0;
      STATE.highlightedPlayerId = null;
      initMatchUI();
    } catch (err) {
      matchSubtitleEl.textContent = err.message;
    }
  }

  function getFilteredIndex() {
    return MATCH_INDEX.filter((m) => {
      if (STATE.modeFilter === "win") return m.isWin;
      if (STATE.modeFilter === "duo") return m.modeGroup === "duo";
      if (STATE.modeFilter === "trio") return m.modeGroup === "trio";
      if (STATE.modeFilter === "reload") return m.modeGroup === "reload";
      return true;
    });
  }

  function renderSelectorBar() {
    const counts = {
      all: MATCH_INDEX.length,
      win: MATCH_INDEX.filter((m) => m.isWin).length,
      duo: MATCH_INDEX.filter((m) => m.modeGroup === "duo").length,
      trio: MATCH_INDEX.filter((m) => m.modeGroup === "trio").length,
      reload: MATCH_INDEX.filter((m) => m.modeGroup === "reload").length,
    };
    const chipDefs = [
      ["all", `Mind (${counts.all})`],
      ["win", `Win #1 (${counts.win})`],
      ["duo", `Standard Duo (${counts.duo})`],
      ["trio", `Standard Trio (${counts.trio})`],
      ["reload", `Reload (${counts.reload})`],
    ];
    modeChipsEl.innerHTML = chipDefs
      .map(([k, lbl]) => `<button class="chip-btn ${STATE.modeFilter === k ? "active" : ""}" data-filter="${k}">${esc(lbl)}</button>`)
      .join("");
    modeChipsEl.querySelectorAll(".chip-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.modeFilter = btn.dataset.filter;
        const list = getFilteredIndex();
        if (list.length > 0 && !list.some((x) => x.id === STATE.matchId)) {
          selectMatch(list[0].id);
        } else {
          renderSelectorBar();
        }
      });
    });

    const filtered = getFilteredIndex();
    matchSelectEl.innerHTML = filtered
      .map((m) => `<option value="${esc(m.id)}" ${m.id === STATE.matchId ? "selected" : ""}>${esc(m.label)}</option>`)
      .join("");
    const curIdx = filtered.findIndex((m) => m.id === STATE.matchId);
    btnPrevMatch.disabled = curIdx <= 0;
    btnNextMatch.disabled = curIdx === -1 || curIdx >= filtered.length - 1;
  }

  function fmtTime(sec) {
    const s = Math.max(0, Math.floor(sec));
    return String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
  }

  function fmtTimeExact(sec) {
    if (sec === null || sec === undefined) return "—";
    const s = Math.max(0, Number(sec));
    return `${String(Math.floor(s / 60)).padStart(2, "0")}:${(s % 60).toFixed(1).padStart(4, "0")}`;
  }

  function fmtDec(v, d = 1) {
    return Number(v).toFixed(d).replace(".", ",");
  }

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function sampleTrackAt(track, t) {
    if (!track || track.length === 0) return null;
    if (t < track[0][0] - 2) return null;
    let lo = 0, hi = track.length - 1, idx = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (track[mid][0] <= t) { idx = mid; lo = mid + 1; }
      else { hi = mid - 1; }
    }
    if (idx === -1) {
      if (track[0][0] - t <= 2) return { x: track[0][1], y: track[0][2], speed: track[0][3], flags: track[0][4] };
      return null;
    }
    const p0 = track[idx];
    const p1 = track[idx + 1];
    if (!p1) {
      if (t - p0[0] > 8) return null;
      return { x: p0[1], y: p0[2], speed: p0[3], flags: p0[4] };
    }
    const dt = p1[0] - p0[0];
    const dist = Math.hypot(p1[1] - p0[1], p1[2] - p0[2]);
    if (dt > 10 || dist > 18000) {
      if (t - p0[0] <= 4) return { x: p0[1], y: p0[2], speed: p0[3], flags: p0[4] };
      return null;
    }
    const alpha = dt > 0 ? Math.max(0, Math.min(1, (t - p0[0]) / dt)) : 0;
    return {
      x: p0[1] + (p1[1] - p0[1]) * alpha,
      y: p0[2] + (p1[2] - p0[2]) * alpha,
      speed: p0[3] + (p1[3] - p0[3]) * alpha,
      flags: p0[4],
    };
  }

  function getStormAt(match, t) {
    const phases = match.stormPhases;
    if (!phases || phases.length === 0) return null;
    if (t < phases[0].startT) {
      const p = phases[0];
      return { phaseIdx: 0, totalPhases: phases.length, state: "várakozás", cx: p.fx, cy: p.fy, r: p.fr, nx: p.tx, ny: p.ty, nr: p.tr, remSec: p.startT - t };
    }
    for (let i = 0; i < phases.length; i++) {
      const p = phases[i];
      if (t >= p.startT && t <= p.endT) {
        const u = p.endT > p.startT ? (t - p.startT) / (p.endT - p.startT) : 1;
        return {
          phaseIdx: i + 1, totalPhases: phases.length, state: "szűkül",
          cx: p.fx + (p.tx - p.fx) * u, cy: p.fy + (p.ty - p.fy) * u, r: p.fr + (p.tr - p.fr) * u,
          nx: p.tx, ny: p.ty, nr: p.tr, remSec: p.endT - t,
        };
      }
      const next = phases[i + 1];
      if (next && t > p.endT && t < next.startT) {
        return {
          phaseIdx: i + 1, totalPhases: phases.length, state: "tartja",
          cx: p.tx, cy: p.ty, r: p.tr, nx: next.tx, ny: next.ty, nr: next.tr, remSec: next.startT - t,
        };
      }
    }
    const last = phases[phases.length - 1];
    return { phaseIdx: phases.length, totalPhases: phases.length, state: "lezárva", cx: last.tx, cy: last.ty, r: last.tr, nx: null, ny: null, nr: null, remSec: 0 };
  }

  function getHpAt(hpArr, t) {
    if (!hpArr || hpArr.length === 0) return null;
    let last = hpArr[0];
    for (let i = 0; i < hpArr.length; i++) {
      if (hpArr[i][0] <= t) last = hpArr[i];
      else break;
    }
    return { hp: last[1], sh: last[2] };
  }

  function getPredictionAt(match, t) {
    const cps = match.checkpoints;
    if (!cps || cps.length === 0) return null;
    if (t <= cps[0].t) {
      return {
        winProb: cps[0].winProb,
        expRank: cps[0].expRank,
        expPct: cps[0].expPct,
        deltaWinPp: cps[0].deltaWinPp,
        deltaRank: cps[0].deltaRank,
        nTeams: cps[0].nTeams,
        topDrivers: cps[0].topDrivers,
        nearestCkptT: cps[0].t,
      };
    }
    for (let i = 1; i < cps.length; i++) {
      if (t <= cps[i].t) {
        const a = cps[i - 1];
        const b = cps[i];
        const u = b.t > a.t ? (t - a.t) / (b.t - a.t) : 1;
        const active = u >= 0.5 ? b : a;
        return {
          winProb: a.winProb + (b.winProb - a.winProb) * u,
          expRank: a.expRank + (b.expRank - a.expRank) * u,
          expPct: a.expPct + (b.expPct - a.expPct) * u,
          deltaWinPp: b.deltaWinPp,
          deltaRank: b.deltaRank,
          nTeams: b.nTeams,
          topDrivers: active.topDrivers,
          nearestCkptT: active.t,
        };
      }
    }
    const last = cps[cps.length - 1];
    return {
      winProb: last.winProb,
      expRank: last.expRank,
      expPct: last.expPct,
      deltaWinPp: last.deltaWinPp,
      deltaRank: last.deltaRank,
      nTeams: last.nTeams,
      topDrivers: last.topDrivers,
      nearestCkptT: last.t,
    };
  }

  function getBaseTransform(match, cssSize) {
    const b = match.bounds;
    const span = Math.max(b.maxX - b.minX, b.maxY - b.minY);
    return { scale: cssSize / span, cx: (b.minX + b.maxX) / 2, cy: (b.minY + b.maxY) / 2 };
  }

  function worldToScreen(wx, wy, match, cssSize) {
    const base = getBaseTransform(match, cssSize);
    const effScale = base.scale * STATE.view.zoom;
    return [
      cssSize / 2 + (wx - base.cx) * effScale + STATE.view.panX,
      cssSize / 2 + (wy - base.cy) * effScale + STATE.view.panY,
      effScale,
    ];
  }

  function screenToWorld(sx, sy, match, cssSize) {
    const base = getBaseTransform(match, cssSize);
    const effScale = base.scale * STATE.view.zoom;
    return [
      base.cx + (sx - cssSize / 2 - STATE.view.panX) / effScale,
      base.cy + (sy - cssSize / 2 - STATE.view.panY) / effScale,
    ];
  }

  function resetView() {
    STATE.view.zoom = 1;
    STATE.view.panX = 0;
    STATE.view.panY = 0;
    zoomBadgeEl.textContent = "Zoom: 1.0x";
    renderAll();
  }

  function zoomToStorm() {
    const match = currentMatch();
    if (!match) return;
    const storm = getStormAt(match, STATE.t);
    if (!storm || !storm.r) return;
    const cssSize = mapWrapEl.clientWidth;
    const base = getBaseTransform(match, cssSize);
    const targetDiameter = Math.max(storm.r * 2.35, 16000);
    const zoom = Math.max(1, Math.min(20, (cssSize / targetDiameter) / base.scale));
    STATE.view.zoom = zoom;
    const effScale = base.scale * zoom;
    STATE.view.panX = (base.cx - storm.cx) * effScale;
    STATE.view.panY = (base.cy - storm.cy) * effScale;
    zoomBadgeEl.textContent = `Zoom: ${zoom.toFixed(1)}x`;
    renderAll();
  }

  function seekTo(sec) {
    const m = currentMatch();
    if (!m) return;
    STATE.t = Math.max(0, Math.min(m.metadata.lengthSec, sec));
    timeScrubberEl.value = STATE.t;
    renderFrame();
  }

  function initMatchUI() {
    const m = currentMatch();
    if (!m) return;
    renderSelectorBar();

    const md = m.metadata;
    matchSubtitleEl.textContent = `${md.dateStr} · ${m.modeLabel} · ${md.map} · ${md.version} · ${fmtTime(md.lengthSec)}`;

    const lastCp = m.checkpoints && m.checkpoints.length ? m.checkpoints[m.checkpoints.length - 1] : null;
    kpiGridEl.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Helyezés</div>
        <div class="kpi-val" style="color: ${md.isWin ? "var(--owner)" : "var(--enemy)"};">#${md.placement} <span style="font-size:12px; color:var(--text-dim);">/ ${md.nTeams}</span></div>
        <div class="kpi-sub">${esc(md.ownerName)} (Csapat #${md.ownerTeam})</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Csapat / Saját Kill</div>
        <div class="kpi-val" style="color: var(--owner-cyan);">${md.teamKills} <span style="font-size:13px; color:var(--text-dim);">(${md.ownerKills} saját)</span></div>
        <div class="kpi-sub">${md.totalHumans} humán · ${md.totalBots} bot</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Saját Pontosság</div>
        <div class="kpi-val">${fmtDec(md.ownerAcc)}%</div>
        <div class="kpi-sub">Okozott: ${md.ownerDmgDealt} · Kapott: ${md.ownerDmgTaken}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Záró Győzelmi Esély</div>
        <div class="kpi-val" style="color: var(--owner);">${lastCp ? fmtDec(lastCp.winProb) + "%" : "—"}</div>
        <div class="kpi-sub">${lastCp ? "Várható rang: #" + fmtDec(lastCp.expRank) : "Nincs OOF modell görbe"}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Meccs Hossz</div>
        <div class="kpi-val">${fmtTime(md.lengthSec)}</div>
        <div class="kpi-sub">${md.stormPhaseCount} vihar fázis · ${m.checkpoints.length} checkpoint</div>
      </div>
    `;

    timeScrubberEl.max = md.lengthSec;
    timeScrubberEl.value = STATE.t;

    const hpCandidates = m.players.filter((p) => !p.isBot && p.hp && p.hp.length > 0);
    if (!hpCandidates.some((p) => p.id === STATE.hpPlayerId)) {
      STATE.hpPlayerId = md.ownerId;
    }
    hpPlayerSelectEl.innerHTML = hpCandidates.length
      ? hpCandidates.map((p) => `<option value="${p.id}" ${p.id === STATE.hpPlayerId ? "selected" : ""}>${esc(p.name)} (${p.role === "owner" ? "Tulajdonos" : "Csapattárs"}) · ${p.hp.length} minta</option>`).join("")
      : `<option value="">Nincs HP adat</option>`;

    if (!m.players.some((p) => !p.isBot && p.id === STATE.weaponPlayerId)) {
      STATE.weaponPlayerId = md.ownerId;
    }

    renderCoachStatic(m);
    resetView();
    renderTab();
  }

  function renderCoachStatic(m) {
    const cs = m.coachSummary || { badge: "—", strengths: [], improvements: [] };
    coachBadgeEl.textContent = cs.badge;
    coachSummaryGridEl.innerHTML = `
      <div class="coach-box">
        <strong style="color:#34d399;">Erősségek ebben a meccsben</strong>
        <ul>${cs.strengths.map((s) => `<li>${esc(s)}</li>`).join("")}</ul>
      </div>
      <div class="coach-box">
        <strong style="color:#fda4af;">Mit lehetett volna jobban csinálni?</strong>
        <ul>${cs.improvements.map((s) => `<li>${esc(s)}</li>`).join("")}</ul>
      </div>
    `;
    renderCoachFeed(m);
  }

  function renderCoachFeed(m) {
    const list = (m.coachEvents || []).filter((ev) => {
      if (STATE.coachFilter === "positive") return ev.severity === "positive";
      if (STATE.coachFilter === "negative") return ev.severity === "negative";
      return true;
    });
    if (list.length === 0) {
      coachFeedEl.innerHTML = `<div style="color:var(--text-muted); font-size:11px; padding:6px;">Nincs a szűrőnek megfelelő fordulópont ebben a meccsben.</div>`;
      return;
    }
    coachFeedEl.innerHTML = list.map((ev, i) => {
      const dWin = ev.deltaWinPp !== 0 ? `${ev.deltaWinPp > 0 ? "+" : ""}${fmtDec(ev.deltaWinPp)} pp` : "";
      const dRank = ev.deltaRank !== 0 ? `${ev.deltaRank > 0 ? "+" : ""}${fmtDec(ev.deltaRank, 2)} hely` : "";
      const deltaTxt = [dWin, dRank].filter(Boolean).join(" · ");
      const pillCls = ev.deltaWinPp > 0.4 || ev.deltaRank < -0.15 ? "delta-pos" : (ev.deltaWinPp < -0.4 || ev.deltaRank > 0.15 ? "delta-neg" : "delta-flat");
      return `
        <div class="coach-card ${ev.severity}" data-seek="${ev.t}" data-tckpt="${ev.tCkpt}">
          <div class="coach-card-top">
            <div>
              <span class="num" style="color:#67e8f9; font-weight:700;">${fmtTimeExact(ev.t)}</span>
              <strong style="margin-left:6px;">${esc(ev.title)}</strong>
            </div>
            ${deltaTxt ? `<span class="delta-pill ${pillCls}">${esc(deltaTxt)}</span>` : ""}
          </div>
          <div class="coach-field"><strong>Mi történt?</strong> ${esc(ev.whatHappened)}</div>
          <div class="coach-field"><strong>Miért változott?</strong> ${esc(ev.whyChanged)}</div>
          <div class="coach-advice"><strong>Coach tanács:</strong> ${esc(ev.advice)}</div>
        </div>
      `;
    }).join("");

    coachFeedEl.querySelectorAll(".coach-card[data-seek]").forEach((card) => {
      card.addEventListener("click", () => seekTo(Number(card.dataset.seek)));
    });
  }

  function renderLiveDrivers(m) {
    const pred = getPredictionAt(m, STATE.t);
    if (!pred) {
      liveWinValEl.textContent = "—";
      liveWinSubEl.textContent = "Nincs OOF előrejelzés";
      liveWinDeltaEl.textContent = "—";
      liveWinDeltaEl.className = "delta-pill delta-flat";
      liveRankValEl.textContent = "—";
      liveRankSubEl.textContent = "—";
      liveRankDeltaEl.textContent = "—";
      liveRankDeltaEl.className = "delta-pill delta-flat";
      liveDriversBoxEl.innerHTML = `<div style="font-size:11px; color:var(--text-muted);">Nincs aktív modell tényező-bontás ehhez a meccshez.</div>`;
      return;
    }

    liveWinValEl.textContent = `${fmtDec(pred.winProb)}%`;
    liveWinSubEl.textContent = `Legközelebbi checkpoint: ${fmtTime(pred.nearestCkptT)}`;
    const dw = pred.deltaWinPp;
    liveWinDeltaEl.textContent = `${dw >= 0 ? "+" : ""}${fmtDec(dw)} pp`;
    liveWinDeltaEl.className = "delta-pill " + (dw >= 0.4 ? "delta-pos" : dw <= -0.4 ? "delta-neg" : "delta-flat");

    liveRankValEl.textContent = `#${fmtDec(pred.expRank)} / ${pred.nTeams}`;
    liveRankSubEl.textContent = `Top ${fmtDec(pred.expPct)}%`;
    const dr = pred.deltaRank;
    liveRankDeltaEl.textContent = `${dr >= 0 ? "+" : ""}${fmtDec(dr, 2)} hely`;
    liveRankDeltaEl.className = "delta-pill " + (dr <= -0.15 ? "delta-pos" : dr >= 0.15 ? "delta-neg" : "delta-flat");

    const maxAbs = Math.max(0.12, ...pred.topDrivers.map((d) => Math.abs(d.winLogOdds)));
    liveDriversBoxEl.innerHTML = `
      <div style="display:flex; justify-content:space-between; font-size:11px; color:var(--text-dim); margin-bottom:2px;">
        <strong>Aktív modell tényezők (t = ${fmtTime(STATE.t)})</strong>
        <span>Győzelmi log-odds hatás</span>
      </div>
      ${pred.topDrivers.slice(0, 5).map((d) => {
        const pct = Math.min(100, (Math.abs(d.winLogOdds) / maxAbs) * 100);
        const pos = d.winLogOdds >= 0;
        const col = pos ? "var(--owner)" : "var(--enemy-rose)";
        return `<div class="driver-row">
          <span style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap;" title="${esc(d.label)}">${esc(d.label)}</span>
          <div class="driver-bar-track"><div class="driver-bar-fill" style="width:${pct}%; background:${col};"></div></div>
          <span class="num" style="text-align:right; color:${pos ? "#34d399" : "#fda4af"};">${pos ? "+" : ""}${fmtDec(d.winLogOdds, 2)}</span>
        </div>`;
      }).join("")}
    `;

    // Highlight nearest coach card without re-rendering list
    let bestCard = null;
    let bestDiff = 99999;
    coachFeedEl.querySelectorAll(".coach-card").forEach((c) => {
      c.classList.remove("active-card");
      const diff = Math.abs(Number(c.dataset.seek) - STATE.t);
      if (diff < bestDiff && diff <= 25) {
        bestDiff = diff;
        bestCard = c;
      }
    });
    if (bestCard) bestCard.classList.add("active-card");
  }

  function renderLayerToggles() {
    layerTogglesEl.innerHTML = LAYER_DEFS.map((d) => {
      const on = STATE.layers[d.key];
      return `<button class="toggle-pill ${on ? "active" : ""}" data-layer="${d.key}">
        <span class="swatch" style="background:${d.color}; opacity:${on ? 1 : 0.35};"></span>
        ${esc(d.label)}
      </button>`;
    }).join("");
    layerTogglesEl.querySelectorAll(".toggle-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.layer;
        STATE.layers[k] = !STATE.layers[k];
        renderLayerToggles();
        renderMap();
      });
    });
  }

  let hoverTargets = [];
  function renderMap() {
    const m = currentMatch();
    if (!m) return;
    const cssSize = mapWrapEl.clientWidth;
    if (!cssSize) return;
    const dpr = window.devicePixelRatio || 1;
    if (mapCanvas.width !== Math.round(cssSize * dpr) || mapCanvas.height !== Math.round(cssSize * dpr)) {
      mapCanvas.width = Math.round(cssSize * dpr);
      mapCanvas.height = Math.round(cssSize * dpr);
    }
    const ctx = mapCtx;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = "#050811";
    ctx.fillRect(0, 0, cssSize, cssSize);

    // Grid
    const gridStep = 25000;
    const [tlX, tlY] = screenToWorld(0, 0, m, cssSize);
    const [brX, brY] = screenToWorld(cssSize, cssSize, m, cssSize);
    ctx.strokeStyle = "rgba(30, 41, 59, 0.45)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let gx = Math.floor(tlX / gridStep) * gridStep; gx <= brX; gx += gridStep) {
      const [sx] = worldToScreen(gx, 0, m, cssSize);
      ctx.moveTo(sx, 0); ctx.lineTo(sx, cssSize);
    }
    for (let gy = Math.floor(tlY / gridStep) * gridStep; gy <= brY; gy += gridStep) {
      const [, sy] = worldToScreen(0, gy, m, cssSize);
      ctx.moveTo(0, sy); ctx.lineTo(cssSize, sy);
    }
    ctx.stroke();

    // Storm
    const storm = getStormAt(m, STATE.t);
    if (storm) {
      const [scx, scy, effScale] = worldToScreen(storm.cx, storm.cy, m, cssSize);
      const sr = storm.r * effScale;
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, cssSize, cssSize);
      ctx.arc(scx, scy, Math.max(0, sr), 0, Math.PI * 2, true);
      ctx.fillStyle = "rgba(139, 92, 246, 0.14)";
      ctx.fill("evenodd");
      ctx.restore();

      ctx.beginPath();
      ctx.arc(scx, scy, Math.max(0, sr), 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(168, 85, 247, 0.85)";
      ctx.lineWidth = 2;
      ctx.stroke();

      if (storm.nx !== null && storm.nr !== null) {
        const [ncx, ncy] = worldToScreen(storm.nx, storm.ny, m, cssSize);
        ctx.save();
        ctx.setLineDash([6, 5]);
        ctx.beginPath();
        ctx.arc(ncx, ncy, Math.max(0, storm.nr * effScale), 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(226, 232, 240, 0.72)";
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.restore();
      }
      const remText = storm.remSec > 0 ? ` · ${fmtTime(storm.remSec)}` : "";
      stormBadgeEl.innerHTML = `<span class="swatch" style="background:var(--storm);"></span> Vihar ${storm.phaseIdx}/${storm.totalPhases} (${storm.state}${remText})`;
    } else {
      stormBadgeEl.textContent = "Vihar: nincs adat";
    }

    hoverTargets = [];

    if (STATE.layers.mapObjects) {
      for (const obj of m.mapObjects) {
        if (obj.type === "supply" && STATE.t < obj.t) continue;
        const [sx, sy] = worldToScreen(obj.x, obj.y, m, cssSize);
        if (sx < -20 || sx > cssSize + 20 || sy < -20 || sy > cssSize + 20) continue;
        if (obj.type === "vehicle") {
          ctx.fillStyle = "rgba(148, 163, 184, 0.55)";
          ctx.fillRect(sx - 3, sy - 2.5, 6, 5);
        } else if (obj.type === "vending") {
          ctx.fillStyle = "rgba(56, 189, 248, 0.7)";
          ctx.fillRect(sx - 3, sy - 3, 6, 6);
        } else if (obj.type === "supply") {
          ctx.fillStyle = "#eab308";
          ctx.beginPath();
          ctx.moveTo(sx, sy - 5); ctx.lineTo(sx + 5, sy + 4); ctx.lineTo(sx - 5, sy + 4);
          ctx.closePath(); ctx.fill();
        }
        hoverTargets.push({ kind: "mapObject", sx, sy, r: 7, data: obj });
      }
    }

    if (STATE.layers.deaths) {
      for (const d of m.deaths) {
        if (d.t > STATE.t) continue;
        if (d.isBot && !STATE.layers.bots) continue;
        const [sx, sy] = worldToScreen(d.x, d.y, m, cssSize);
        if (sx < -20 || sx > cssSize + 20 || sy < -20 || sy > cssSize + 20) continue;
        ctx.strokeStyle = d.isBot ? "rgba(148, 163, 184, 0.6)" : "#f43f5e";
        ctx.lineWidth = d.isBot ? 1.3 : 2;
        const sz = d.isBot ? 3.5 : 5;
        ctx.beginPath();
        ctx.moveTo(sx - sz, sy - sz); ctx.lineTo(sx + sz, sy + sz);
        ctx.moveTo(sx + sz, sy - sz); ctx.lineTo(sx - sz, sy + sz);
        ctx.stroke();
        hoverTargets.push({ kind: "death", sx, sy, r: 7, data: d });
      }
    }

    const drawOrder = ["bot", "enemy", "teammate", "owner"];
    const visiblePlayers = m.players.filter((p) => {
      if (p.role === "bot" && !STATE.layers.bots) return false;
      if (p.role === "enemy" && !STATE.layers.enemies) return false;
      if (p.role === "teammate" && !STATE.layers.teammates) return false;
      return p.track && p.track.length > 0;
    });
    visiblePlayers.sort((a, b) => drawOrder.indexOf(a.role) - drawOrder.indexOf(b.role));

    if (STATE.layers.trails) {
      for (const p of visiblePlayers) {
        const isHi = STATE.highlightedPlayerId === p.id;
        ctx.save();
        ctx.strokeStyle =
          p.role === "owner" ? "rgba(16, 185, 129, 0.75)" :
          p.role === "teammate" ? "rgba(56, 189, 248, 0.62)" :
          p.role === "enemy" ? (isHi ? "rgba(244, 63, 94, 0.9)" : "rgba(245, 158, 11, 0.42)") :
          "rgba(100, 116, 139, 0.28)";
        ctx.lineWidth = p.role === "owner" || isHi ? 2.2 : p.role === "teammate" ? 1.7 : 1.15;
        ctx.beginPath();
        let prev = null, started = false;
        for (let i = 0; i < p.track.length; i++) {
          const pt = p.track[i];
          if (pt[0] > STATE.t) break;
          const [sx, sy] = worldToScreen(pt[1], pt[2], m, cssSize);
          if (prev) {
            const dt = pt[0] - prev[0];
            const dist = Math.hypot(pt[1] - prev[1], pt[2] - prev[2]);
            if (dt > 10 || dist > 18000) { ctx.moveTo(sx, sy); started = true; }
            else { ctx.lineTo(sx, sy); }
          } else { ctx.moveTo(sx, sy); started = true; }
          prev = pt;
        }
        if (started) ctx.stroke();
        ctx.restore();
      }
    }

    let liveHumans = 0, liveBots = 0;
    for (const p of visiblePlayers) {
      const sample = sampleTrackAt(p.track, STATE.t);
      if (!sample) continue;
      if (p.isBot) liveBots++; else liveHumans++;
      const [sx, sy] = worldToScreen(sample.x, sample.y, m, cssSize);
      if (sx < -25 || sx > cssSize + 25 || sy < -25 || sy > cssSize + 25) continue;
      const isHi = STATE.highlightedPlayerId === p.id;
      const radius = p.role === "owner" ? 6.5 : p.role === "teammate" ? 5.5 : p.role === "enemy" ? (isHi ? 6.5 : 4.5) : 3.2;

      ctx.save();
      if (p.role === "owner" || isHi) {
        ctx.beginPath();
        ctx.arc(sx, sy, radius + 4.5, 0, Math.PI * 2);
        ctx.fillStyle = p.role === "owner" ? ROLE_COLORS.ownerGlow : "rgba(244, 63, 94, 0.35)";
        ctx.fill();
      }
      const flags = sample.flags || "";
      if (flags.includes("Downed")) {
        ctx.beginPath(); ctx.arc(sx, sy, radius + 3, 0, Math.PI * 2);
        ctx.strokeStyle = "#ef4444"; ctx.lineWidth = 2; ctx.stroke();
      } else if (flags.includes("InStorm")) {
        ctx.beginPath(); ctx.arc(sx, sy, radius + 3, 0, Math.PI * 2);
        ctx.strokeStyle = "#a855f7"; ctx.lineWidth = 1.6; ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(sx, sy, radius, 0, Math.PI * 2);
      ctx.fillStyle = ROLE_COLORS[p.role] || "#94a3b8";
      ctx.fill();
      ctx.lineWidth = 1.5; ctx.strokeStyle = "#050811"; ctx.stroke();

      if (p.role === "owner" || p.role === "teammate" || isHi || (p.role === "enemy" && STATE.view.zoom >= 2.2)) {
        ctx.font = "600 10px Inter, Segoe UI, sans-serif";
        ctx.fillStyle = "#f8fafc";
        ctx.shadowColor = "rgba(0,0,0,0.9)";
        ctx.shadowBlur = 4;
        ctx.fillText(p.name, sx + radius + 4, sy + 3);
      }
      ctx.restore();
      hoverTargets.push({ kind: "player", sx, sy, r: Math.max(8, radius + 4), data: { player: p, sample } });
    }
    aliveCounterEl.textContent = `Buborékban: ${liveHumans} humán · ${liveBots} bot`;
    ctx.restore();
  }

  // Draw Dual Prediction Chart (#predCanvas)
  function renderPredChart() {
    const m = currentMatch();
    if (!m) return;
    const width = predCanvas.parentElement.clientWidth - 24;
    const height = 175;
    const dpr = window.devicePixelRatio || 1;
    if (predCanvas.width !== Math.round(width * dpr) || predCanvas.height !== Math.round(height * dpr)) {
      predCanvas.width = Math.round(width * dpr);
      predCanvas.height = Math.round(height * dpr);
    }

    const ctx = predCtx;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = "#070b14";
    ctx.fillRect(0, 0, width, height);

    const pad = { l: 38, r: 40, t: 16, b: 18 };
    const cw = Math.max(60, width - pad.l - pad.r);
    const ch = Math.max(40, height - pad.t - pad.b);
    const maxT = Math.max(1, m.metadata.lengthSec);
    const xOf = (t) => pad.l + (t / maxT) * cw;
    const yWin = (pct) => pad.t + ch - (Math.max(0, Math.min(100, pct)) / 100) * ch;
    const nTeams = Math.max(2, m.metadata.nTeams || 50);
    // Inverted rank axis: #1 at top, #nTeams at bottom
    const yRank = (rk) => pad.t + ((Math.max(1, Math.min(nTeams, rk)) - 1) / (nTeams - 1)) * ch;

    ctx.font = "10px JetBrains Mono, monospace";
    for (const v of [0, 25, 50, 75, 100]) {
      const y = yWin(v);
      ctx.strokeStyle = v === 0 || v === 100 ? "rgba(51, 65, 85, 0.7)" : "rgba(30, 41, 59, 0.55)";
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + cw, y); ctx.stroke();
      ctx.fillStyle = "#34d399";
      ctx.textAlign = "right";
      ctx.fillText(`${v}%`, pad.l - 5, y + 3);
    }

    // Right axis ticks (#1, mid, #N)
    ctx.textAlign = "left";
    ctx.fillStyle = "#7dd3fc";
    for (const rk of [1, Math.round(nTeams / 2), nTeams]) {
      ctx.fillText(`#${rk}`, pad.l + cw + 5, yRank(rk) + 3);
    }

    // Storm markers
    ctx.save();
    ctx.setLineDash([3, 3]);
    for (const sp of m.stormPhases) {
      const x = xOf(sp.startT);
      ctx.strokeStyle = "rgba(168, 85, 247, 0.4)";
      ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ch); ctx.stroke();
    }
    ctx.restore();

    const cps = m.checkpoints || [];
    if (cps.length === 0) {
      ctx.fillStyle = "#64748b";
      ctx.textAlign = "center";
      ctx.font = "12px Inter, sans-serif";
      ctx.fillText("Ehhez a meccshez nem tartozik OOF dinamikus előrejelzés.", pad.l + cw / 2, pad.t + ch / 2);
    } else {
      // Expected Rank curve (sky blue)
      ctx.save();
      ctx.beginPath();
      cps.forEach((c, i) => {
        const x = xOf(c.t), y = yRank(c.expRank);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.restore();

      // Win Prob curve (emerald) + subtle area
      ctx.save();
      ctx.beginPath();
      cps.forEach((c, i) => {
        const x = xOf(c.t), y = yWin(c.winProb);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 2.4;
      ctx.stroke();
      ctx.lineTo(xOf(cps[cps.length - 1].t), yWin(0));
      ctx.lineTo(xOf(cps[0].t), yWin(0));
      ctx.closePath();
      ctx.fillStyle = "rgba(16, 185, 129, 0.10)";
      ctx.fill();
      ctx.restore();

      // Coach turning-point markers
      for (const ev of m.coachEvents || []) {
        if (ev.severity === "neutral") continue;
        const predAt = getPredictionAt(m, ev.tCkpt || ev.t);
        if (!predAt) continue;
        const x = xOf(ev.t);
        const y = yWin(predAt.winProb);
        ctx.fillStyle = ev.severity === "positive" ? "#34d399" : "#f43f5e";
        ctx.beginPath();
        if (ev.severity === "positive") {
          ctx.moveTo(x, y - 6); ctx.lineTo(x + 4, y + 1); ctx.lineTo(x - 4, y + 1);
        } else {
          ctx.moveTo(x, y + 6); ctx.lineTo(x + 4, y - 1); ctx.lineTo(x - 4, y - 1);
        }
        ctx.closePath();
        ctx.fill();
      }
    }

    // Playhead
    const px = xOf(STATE.t);
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(px, pad.t - 4); ctx.lineTo(px, pad.t + ch + 4); ctx.stroke();
    ctx.restore();
  }

  // Draw HP & Shield Timeline (#hpCanvas)
  function renderHpChart() {
    const m = currentMatch();
    if (!m) return;
    const player = m.players.find((p) => p.id === STATE.hpPlayerId) || m.players.find((p) => p.role === "owner");
    const width = hpCanvas.parentElement.clientWidth - 24;
    const height = 175;
    const dpr = window.devicePixelRatio || 1;
    if (hpCanvas.width !== Math.round(width * dpr) || hpCanvas.height !== Math.round(height * dpr)) {
      hpCanvas.width = Math.round(width * dpr);
      hpCanvas.height = Math.round(height * dpr);
    }

    const ctx = hpCtx;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = "#070b14";
    ctx.fillRect(0, 0, width, height);

    const pad = { l: 38, r: 40, t: 14, b: 22 };
    const cw = Math.max(60, width - pad.l - pad.r);
    const ch = Math.max(40, height - pad.t - pad.b);
    const maxT = Math.max(1, m.metadata.lengthSec);
    const xOf = (t) => pad.l + (t / maxT) * cw;
    const yOf = (val) => pad.t + ch - (Math.max(0, Math.min(100, val)) / 100) * ch;

    ctx.font = "10px JetBrains Mono, monospace";
    ctx.textAlign = "right";
    for (const v of [0, 25, 50, 75, 100]) {
      const y = yOf(v);
      ctx.strokeStyle = v === 0 || v === 100 ? "rgba(51, 65, 85, 0.7)" : "rgba(30, 41, 59, 0.55)";
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + cw, y); ctx.stroke();
      ctx.fillStyle = "#64748b";
      ctx.fillText(String(v), pad.l - 5, y + 3);
    }

    ctx.textAlign = "center";
    for (let ts = 0; ts <= maxT; ts += 180) {
      ctx.fillStyle = "#64748b";
      ctx.fillText(fmtTime(ts), xOf(ts), height - 5);
    }

    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.textAlign = "left";
    for (const sp of m.stormPhases) {
      const x = xOf(sp.startT);
      ctx.strokeStyle = "rgba(168, 85, 247, 0.45)";
      ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ch); ctx.stroke();
      ctx.fillStyle = "rgba(192, 132, 252, 0.85)";
      ctx.fillText(`Z${sp.idx + 1}`, x + 2, pad.t + 10);
    }
    ctx.restore();

    if (player && player.hp && player.hp.length > 0) {
      const drawStep = (idxVal, strokeColor, fillColor) => {
        ctx.save();
        ctx.beginPath();
        let prevY = yOf(player.hp[0][idxVal]);
        ctx.moveTo(xOf(player.hp[0][0]), prevY);
        for (let i = 1; i < player.hp.length; i++) {
          const x = xOf(player.hp[i][0]);
          const y = yOf(player.hp[i][idxVal]);
          ctx.lineTo(x, prevY);
          ctx.lineTo(x, y);
          prevY = y;
        }
        ctx.lineTo(xOf(maxT), prevY);
        ctx.strokeStyle = strokeColor; ctx.lineWidth = 2; ctx.stroke();
        ctx.lineTo(xOf(maxT), yOf(0));
        ctx.lineTo(xOf(player.hp[0][0]), yOf(0));
        ctx.closePath();
        ctx.fillStyle = fillColor; ctx.fill();
        ctx.restore();
      };
      drawStep(2, "#38bdf8", "rgba(56, 189, 248, 0.08)");
      drawStep(1, "#10b981", "rgba(16, 185, 129, 0.12)");

      ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 1.5;
      for (const de of player.dmgDealtEv || []) {
        const x = xOf(de.t);
        ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + 8); ctx.stroke();
      }
      ctx.strokeStyle = "#f43f5e";
      for (const dt of player.dmgTakenEv || []) {
        const x = xOf(dt.t);
        ctx.beginPath(); ctx.moveTo(x, pad.t + ch - 8); ctx.lineTo(x, pad.t + ch); ctx.stroke();
      }
    }

    const px = xOf(STATE.t);
    ctx.strokeStyle = "#f8fafc"; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(px, pad.t - 4); ctx.lineTo(px, pad.t + ch + 4); ctx.stroke();
    ctx.restore();
  }

  function renderLiveCards() {
    const m = currentMatch();
    if (!m) return;
    const teamPlayers = m.players.filter((p) => p.role === "owner" || p.role === "teammate");
    liveTeamCardsEl.innerHTML = teamPlayers.map((p) => {
      const s = sampleTrackAt(p.track, STATE.t);
      const hpObj = getHpAt(p.hp, STATE.t);
      const dead = p.deathTime !== null && STATE.t >= p.deathTime;
      const flags = s && s.flags ? s.flags.split(",").map((x) => x.trim()).filter(Boolean).slice(0, 2).join(" · ") : (dead ? "Eliminálva" : "—");
      return `<div class="live-unit">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:3px;">
          <strong style="color:${ROLE_COLORS[p.role]};">${esc(p.name)}</strong>
          <span class="num" style="color:var(--text-dim);">${s ? s.speed.toFixed(1) + " m/s" : "—"}</span>
        </div>
        <div style="font-size:10px; color:var(--text-muted); margin-bottom:4px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">${esc(flags)}</div>
        ${hpObj ? `
          <div style="display:flex; justify-content:space-between; font-size:10px;" class="num">
            <span style="color:#34d399;">HP ${hpObj.hp}</span>
            <span style="color:#7dd3fc;">Pajzs ${hpObj.sh}</span>
          </div>
          <div class="bar-track"><div class="bar-hp" style="width:${Math.min(100, hpObj.hp)}%"></div></div>
          <div class="bar-track"><div class="bar-sh" style="width:${Math.min(100, hpObj.sh)}%"></div></div>
        ` : `<div style="font-size:10px; color:var(--text-muted);">Killek: ${p.kills} · Sebzés: ${p.dmgDealt}</div>`}
      </div>`;
    }).join("");
  }

  function renderTab() {
    const m = currentMatch();
    if (!m) return;
    if (STATE.activeTab === "fights") renderFightsTab(m);
    else if (STATE.activeTab === "weapons") renderWeaponsTab(m);
    else if (STATE.activeTab === "players") renderPlayersTab(m);
    else if (STATE.activeTab === "deaths") renderDeathsTab(m);
    else if (STATE.activeTab === "schema") renderSchemaTab(m);
  }

  function renderFightsTab(m) {
    const filtered = m.fights.filter((f) => {
      if (STATE.fightFilter === "owner") return f.attackerRole === "owner";
      if (STATE.fightFilter === "team") return f.attackerRole === "owner" || f.attackerRole === "teammate";
      return true;
    });
    tabBodyEl.innerHTML = `
      <div class="filter-bar">
        <label style="color:var(--text-dim);">Szűrő:</label>
        <select class="ctrl-select" id="fightFilterSel">
          <option value="owner" ${STATE.fightFilter === "owner" ? "selected" : ""}>Csak Tulajdonos (${esc(m.metadata.ownerName)})</option>
          <option value="team" ${STATE.fightFilter === "team" ? "selected" : ""}>Saját Csapat</option>
          <option value="all" ${STATE.fightFilter === "all" ? "selected" : ""}>Minden Humán Harc (${m.fights.length})</option>
        </select>
        <span style="font-size:11px; color:var(--text-muted);">Kattints egy sorra a térkép és grafikon odaállításához</span>
      </div>
      <div class="table-scroll">
        <table>
          <thead><tr>
            <th>Kezdet</th><th>Időtartam</th><th>Támadó</th><th>Ellenfél</th><th>Eredmény</th>
            <th>Okozott</th><th>Kapott</th><th>Találat</th><th>TTK</th><th>TTK (Knock)</th>
          </tr></thead>
          <tbody>
            ${filtered.map((f) => {
              const bCls = f.outcome === "Won" ? "b-won" : f.outcome === "Lost" ? "b-lost" : "b-open";
              return `<tr class="clickable" data-seek="${f.start}" data-opp="${f.opponentId ?? ""}">
                <td class="num">${fmtTimeExact(f.start)}</td>
                <td class="num">${f.dur.toFixed(1)}s</td>
                <td>${esc(f.attacker)}</td>
                <td>${esc(f.opponent)} ${f.oppIsBot ? '<span class="badge b-open">Bot</span>' : ''}</td>
                <td><span class="badge ${bCls}">${esc(f.outcome)}</span></td>
                <td class="num" style="color:#34d399;">${f.dmgDealt}</td>
                <td class="num" style="color:#fda4af;">${f.dmgTaken}</td>
                <td class="num">${f.hitsDealt} / ${f.hitsTaken}</td>
                <td class="num">${f.ttk !== null ? f.ttk.toFixed(2) + "s" : "—"}</td>
                <td class="num">${f.ttkKnock !== null ? f.ttkKnock.toFixed(2) + "s" : "—"}</td>
              </tr>`;
            }).join("")}
          </tbody>
        </table>
      </div>
    `;
    document.getElementById("fightFilterSel").addEventListener("change", (e) => {
      STATE.fightFilter = e.target.value; renderFightsTab(m);
    });
    tabBodyEl.querySelectorAll("tr[data-seek]").forEach((tr) => {
      tr.addEventListener("click", () => {
        if (tr.dataset.opp) STATE.highlightedPlayerId = Number(tr.dataset.opp);
        seekTo(Number(tr.dataset.seek));
      });
    });
  }

  function renderWeaponsTab(m) {
    const humans = m.players.filter((p) => !p.isBot && ((p.weapons && p.weapons.length) || (p.dmgDealtEv && p.dmgDealtEv.length)));
    const selPlayer = humans.find((p) => p.id === STATE.weaponPlayerId) || humans[0];
    const weapons = selPlayer ? selPlayer.weapons : [];
    const dmgEvs = selPlayer ? selPlayer.dmgDealtEv : [];
    tabBodyEl.innerHTML = `
      <div class="filter-bar">
        <label style="color:var(--text-dim);">Játékos:</label>
        <select class="ctrl-select" id="weaponPlayerSel">
          ${humans.map((p) => `<option value="${p.id}" ${selPlayer && p.id === selPlayer.id ? "selected" : ""}>${esc(p.name)} (#${p.place} · ${p.kills} kill)</option>`).join("")}
        </select>
      </div>
      <div class="split-grid">
        <div>
          <div style="font-weight:700; font-size:12px; margin-bottom:6px; color:var(--text-dim);">Fegyverstatisztika (WeaponShots)</div>
          <div class="table-scroll">
            <table>
              <thead><tr><th>Fegyver</th><th>Ritkaság</th><th>Lövések</th><th>Találat</th><th>Pontosság</th></tr></thead>
              <tbody>
                ${weapons.length ? weapons.map((w) => `<tr>
                  <td><strong>${esc(w.name)}</strong></td>
                  <td><span class="rarity-${esc(w.rarity)}" style="font-weight:700;">${esc(w.rarity)}</span></td>
                  <td class="num">${w.shots}</td><td class="num">${w.hits}</td>
                  <td class="num" style="color:#67e8f9;">${w.acc}%</td>
                </tr>`).join("") : `<tr><td colspan="5" style="color:var(--text-muted);">Nincs fegyveradat.</td></tr>`}
              </tbody>
            </table>
          </div>
        </div>
        <div>
          <div style="font-weight:700; font-size:12px; margin-bottom:6px; color:var(--text-dim);">Okozott Sebzések (kattints az ugráshoz)</div>
          <div class="table-scroll">
            <table>
              <thead><tr><th>Idő</th><th>Célpont</th><th>Fegyver</th><th>Sebzés</th><th>Jelzők</th></tr></thead>
              <tbody>
                ${dmgEvs.length ? dmgEvs.map((d) => `<tr class="clickable" data-seek="${d.t}">
                  <td class="num">${fmtTimeExact(d.t)}</td>
                  <td>${esc(d.victim)} ${d.victimBot ? '<span class="badge b-open">Bot</span>' : ''}</td>
                  <td><span class="rarity-${esc(d.rarity)}">${esc(d.weapon)}</span></td>
                  <td class="num" style="font-weight:700;">${d.amt}</td>
                  <td>
                    ${d.crit ? '<span class="badge b-crit">Crit</span> ' : ''}
                    ${d.shield ? '<span class="badge b-shield">Shield</span> ' : ''}
                    ${d.fatal ? '<span class="badge b-fatal">Fatal</span> ' : ''}
                    ${d.downed ? '<span class="badge b-open">Downed</span>' : ''}
                  </td>
                </tr>`).join("") : `<tr><td colspan="5" style="color:var(--text-muted);">Nincs okozott sebzés esemény.</td></tr>`}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    `;
    const wSel = document.getElementById("weaponPlayerSel");
    if (wSel) wSel.addEventListener("change", (e) => { STATE.weaponPlayerId = Number(e.target.value); renderWeaponsTab(m); });
    tabBodyEl.querySelectorAll("tr[data-seek]").forEach((tr) => {
      tr.addEventListener("click", () => seekTo(Number(tr.dataset.seek)));
    });
  }

  function renderPlayersTab(m) {
    const humans = m.players.filter((p) => !p.isBot).slice();
    const { col, asc } = STATE.playerSort;
    humans.sort((a, b) => {
      const av = a[col] ?? 999999, bv = b[col] ?? 999999;
      if (typeof av === "string") return asc ? av.localeCompare(bv) : bv.localeCompare(av);
      return asc ? av - bv : bv - av;
    });
    const cols = [
      ["place", "Hely"], ["name", "Játékos"], ["team", "Csapat"], ["kills", "Kill"],
      ["timeAlive", "Életidő"], ["dmgDealt", "Okozott"], ["dmgTaken", "Kapott"],
      ["shotsFired", "Lövések"], ["acc", "Pontosság"], ["posCount", "Pozíció minta"],
    ];
    tabBodyEl.innerHTML = `
      <div style="font-size:11px; color:var(--text-muted); margin-bottom:8px;">Kattints a fejlécre rendezéshez, vagy egy játékosra a térképen való kiemeléshez.</div>
      <div class="table-scroll">
        <table>
          <thead><tr>${cols.map(([k, lbl]) => `<th data-sort="${k}">${lbl}${col === k ? (asc ? " ▲" : " ▼") : ""}</th>`).join("")}</tr></thead>
          <tbody>
            ${humans.map((p) => `
              <tr class="clickable ${STATE.highlightedPlayerId === p.id ? "selected" : ""}" data-pid="${p.id}">
                <td class="num">#${p.place ?? "—"}</td>
                <td><strong style="color:${ROLE_COLORS[p.role]};">${esc(p.name)}</strong></td>
                <td class="num">${p.team}</td><td class="num">${p.kills}</td>
                <td class="num">${p.timeAlive !== null ? fmtTime(p.timeAlive) : "—"}</td>
                <td class="num">${p.dmgDealt}</td><td class="num">${p.dmgTaken}</td>
                <td class="num">${p.shotsFired}</td><td class="num">${p.acc}%</td><td class="num">${p.posCount}</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    `;
    tabBodyEl.querySelectorAll("th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const k = th.dataset.sort;
        if (STATE.playerSort.col === k) STATE.playerSort.asc = !STATE.playerSort.asc;
        else { STATE.playerSort.col = k; STATE.playerSort.asc = k === "place" || k === "name" || k === "team"; }
        renderPlayersTab(m);
      });
    });
    tabBodyEl.querySelectorAll("tr[data-pid]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const pid = Number(tr.dataset.pid);
        STATE.highlightedPlayerId = STATE.highlightedPlayerId === pid ? null : pid;
        const pl = m.players.find((x) => x.id === pid);
        if (pl && pl.track && pl.track.length && (STATE.t < pl.track[0][0] || STATE.t > pl.track[pl.track.length - 1][0])) {
          seekTo(pl.track[0][0]);
        } else renderMap();
        renderPlayersTab(m);
      });
    });
  }

  function renderDeathsTab(m) {
    tabBodyEl.innerHTML = `
      <div style="font-size:11px; color:var(--text-muted); margin-bottom:8px;">Összes rögzített elimináció (${m.deaths.length}). Kattints egy sorra a térkép odaállításához.</div>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Idő</th><th>Áldozat</th><th>Típus</th><th>Elkövető</th></tr></thead>
          <tbody>
            ${m.deaths.map((d) => `<tr class="clickable" data-seek="${d.t}">
              <td class="num">${fmtTimeExact(d.t)}</td>
              <td>${esc(d.victim)}</td>
              <td><span class="badge ${d.isBot ? "b-open" : "b-lost"}">${d.isBot ? "Bot" : "Humán"}</span></td>
              <td style="color:var(--text-dim);">${esc(d.killer)}</td>
            </tr>`).join("")}
          </tbody>
        </table>
      </div>
    `;
    tabBodyEl.querySelectorAll("tr[data-seek]").forEach((tr) => {
      tr.addEventListener("click", () => seekTo(Number(tr.dataset.seek)));
    });
  }

  function renderSchemaTab(m) {
    const keys = Object.keys(m.rawSamples);
    if (!keys.includes(STATE.schemaKey)) STATE.schemaKey = keys[0];
    tabBodyEl.innerHTML = `
      <div class="schema-tabs">
        ${keys.map((k) => `<button class="tab-btn ${k === STATE.schemaKey ? "active" : ""}" data-skey="${k}">${esc(k)}</button>`).join("")}
      </div>
      <pre class="json-box">${esc(JSON.stringify(m.rawSamples[STATE.schemaKey], null, 2))}</pre>
    `;
    tabBodyEl.querySelectorAll("button[data-skey]").forEach((btn) => {
      btn.addEventListener("click", () => { STATE.schemaKey = btn.dataset.skey; renderSchemaTab(m); });
    });
  }

  function renderFrame() {
    const m = currentMatch();
    if (!m) return;
    clockDisplayEl.textContent = `${fmtTime(STATE.t)} / ${fmtTime(m.metadata.lengthSec)}`;
    renderMap();
    renderPredChart();
    renderHpChart();
    renderLiveDrivers(m);
    renderLiveCards();
  }

  function renderAll() {
    renderLayerToggles();
    renderFrame();
  }

  function updatePlayBtn() {
    btnPlay.textContent = STATE.playing ? "⏸ Szünet" : "▶ Lejátszás";
    btnPlay.className = "play-btn " + (STATE.playing ? "playing" : "");
  }

  function tick(nowMs) {
    const m = currentMatch();
    if (STATE.playing && m) {
      if (STATE.lastFrameMs) {
        const dt = (nowMs - STATE.lastFrameMs) / 1000;
        STATE.t += dt * STATE.speed;
        if (STATE.t >= m.metadata.lengthSec) {
          STATE.t = m.metadata.lengthSec;
          STATE.playing = false;
          updatePlayBtn();
        }
        timeScrubberEl.value = STATE.t;
        renderFrame();
      }
      STATE.lastFrameMs = nowMs;
    } else {
      STATE.lastFrameMs = 0;
    }
    requestAnimationFrame(tick);
  }

  // Event Listeners
  matchSelectEl.addEventListener("change", (e) => selectMatch(e.target.value));
  btnPrevMatch.addEventListener("click", () => {
    const list = getFilteredIndex();
    const idx = list.findIndex((x) => x.id === STATE.matchId);
    if (idx > 0) selectMatch(list[idx - 1].id);
  });
  btnNextMatch.addEventListener("click", () => {
    const list = getFilteredIndex();
    const idx = list.findIndex((x) => x.id === STATE.matchId);
    if (idx >= 0 && idx < list.length - 1) selectMatch(list[idx + 1].id);
  });

  btnPlay.addEventListener("click", () => {
    const m = currentMatch();
    if (!m) return;
    if (!STATE.playing && STATE.t >= m.metadata.lengthSec - 0.5) STATE.t = 0;
    STATE.playing = !STATE.playing;
    updatePlayBtn();
  });

  timeScrubberEl.addEventListener("input", (e) => seekTo(Number(e.target.value)));

  speedGroupEl.querySelectorAll(".spd-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.speed = Number(btn.dataset.speed);
      speedGroupEl.querySelectorAll(".spd-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
    });
  });

  hpPlayerSelectEl.addEventListener("change", (e) => {
    STATE.hpPlayerId = Number(e.target.value);
    renderHpChart();
  });

  coachFilterSelEl.addEventListener("change", (e) => {
    STATE.coachFilter = e.target.value;
    const m = currentMatch();
    if (m) renderCoachFeed(m);
  });

  document.getElementById("btnResetView").addEventListener("click", resetView);
  document.getElementById("btnZoomStorm").addEventListener("click", zoomToStorm);

  tabsHeaderEl.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.activeTab = btn.dataset.tab;
      tabsHeaderEl.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderTab();
    });
  });

  // Map Zoom/Pan/Hover
  mapCanvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const rect = mapCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    const cssSize = mapWrapEl.clientWidth;
    const factor = e.deltaY < 0 ? 1.2 : 1 / 1.2;
    const oldZoom = STATE.view.zoom;
    const newZoom = Math.max(1, Math.min(25, oldZoom * factor));
    if (newZoom === oldZoom) return;
    const ratio = newZoom / oldZoom;
    STATE.view.panX = mx - cssSize / 2 - (mx - cssSize / 2 - STATE.view.panX) * ratio;
    STATE.view.panY = my - cssSize / 2 - (my - cssSize / 2 - STATE.view.panY) * ratio;
    STATE.view.zoom = newZoom;
    if (newZoom === 1) { STATE.view.panX = 0; STATE.view.panY = 0; }
    zoomBadgeEl.textContent = `Zoom: ${newZoom.toFixed(1)}x`;
    renderMap();
  }, { passive: false });

  mapCanvas.addEventListener("mousedown", (e) => {
    STATE.view.dragging = true;
    STATE.view.lastX = e.clientX;
    STATE.view.lastY = e.clientY;
  });
  window.addEventListener("mousemove", (e) => {
    if (!STATE.view.dragging) return;
    STATE.view.panX += e.clientX - STATE.view.lastX;
    STATE.view.panY += e.clientY - STATE.view.lastY;
    STATE.view.lastX = e.clientX;
    STATE.view.lastY = e.clientY;
    renderMap();
  });
  window.addEventListener("mouseup", () => { STATE.view.dragging = false; });

  mapCanvas.addEventListener("mousemove", (e) => {
    if (STATE.view.dragging) { mapTooltipEl.style.display = "none"; return; }
    const rect = mapCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    let best = null, bestDist = 9999;
    for (let i = hoverTargets.length - 1; i >= 0; i--) {
      const ht = hoverTargets[i];
      const d = Math.hypot(mx - ht.sx, my - ht.sy);
      if (d <= ht.r && d < bestDist) { bestDist = d; best = ht; }
    }
    if (!best) { mapTooltipEl.style.display = "none"; return; }
    let html = "";
    if (best.kind === "player") {
      const { player: p, sample: s } = best.data;
      const flags = (s.flags || "").split(",").map((x) => x.trim()).filter(Boolean);
      const hpObj = p.hp && p.hp.length ? getHpAt(p.hp, STATE.t) : null;
      html = `
        <div style="font-weight:700; color:${ROLE_COLORS[p.role]};">${esc(p.name)}</div>
        <div style="color:var(--text-dim); margin-top:2px;">Csapat #${p.team} · Hely: #${p.place ?? "—"} · Kill: ${p.kills}</div>
        <div class="num" style="margin-top:2px;">Sebesség: ${s.speed.toFixed(1)} m/s${hpObj ? ` · HP ${hpObj.hp} / P ${hpObj.sh}` : ""}</div>
        ${flags.length ? `<div class="tt-flags">${flags.map((fl) => `<span class="flag-chip ${fl.includes("Downed") ? "warn" : fl.includes("InStorm") ? "storm" : ""}">${esc(fl)}</span>`).join("")}</div>` : ""}
      `;
    } else if (best.kind === "death") {
      const d = best.data;
      html = `<div style="font-weight:700; color:#fda4af;">☠ ${esc(d.victim)}</div>
              <div style="color:var(--text-dim);">Idő: <span class="num">${fmtTimeExact(d.t)}</span></div>
              <div style="color:var(--text-dim);">Elkövető: ${esc(d.killer)}</div>`;
    } else if (best.kind === "mapObject") {
      html = `<div style="font-weight:700; color:#e2e8f0;">${esc(best.data.label)}</div>
              <div style="color:var(--text-muted); font-size:10px;">${esc(best.data.archetype)}</div>`;
    }
    mapTooltipEl.innerHTML = html;
    mapTooltipEl.style.display = "block";
    mapTooltipEl.style.left = Math.min(rect.width - 210, Math.max(8, mx + 14)) + "px";
    mapTooltipEl.style.top = Math.min(rect.height - 95, Math.max(8, my + 14)) + "px";
  });
  mapCanvas.addEventListener("mouseleave", () => { mapTooltipEl.style.display = "none"; });

  // Synchronized Click/Drag & Hover on #predCanvas and #hpCanvas
  let chartDragging = false;
  function seekFromChartEvent(canvasEl, e) {
    const m = currentMatch();
    if (!m) return;
    const rect = canvasEl.getBoundingClientRect();
    const cw = Math.max(60, rect.width - 38 - 40);
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left - 38) / cw));
    seekTo(ratio * m.metadata.lengthSec);
  }
  function updateChartHover(canvasEl, e) {
    const m = currentMatch();
    if (!m) return;
    const rect = canvasEl.getBoundingClientRect();
    const cw = Math.max(60, rect.width - 38 - 40);
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left - 38) / cw));
    const tHover = ratio * m.metadata.lengthSec;
    const pred = getPredictionAt(m, tHover);
    const owner = m.players.find((p) => p.id === STATE.hpPlayerId) || m.players.find((p) => p.role === "owner");
    const hpObj = owner ? getHpAt(owner.hp, tHover) : null;
    chartTooltipEl.innerHTML = `
      <div class="num" style="color:#67e8f9; font-weight:700;">Idő: ${fmtTimeExact(tHover)}</div>
      ${pred ? `<div>Győzelmi esély: <strong style="color:#34d399;">${fmtDec(pred.winProb)}%</strong></div>
                <div>Várható helyezés: <strong style="color:#7dd3fc;">#${fmtDec(pred.expRank)} / ${pred.nTeams}</strong></div>` : ""}
      ${hpObj ? `<div>HP / Pajzs: <strong>${hpObj.hp} / ${hpObj.sh}</strong></div>` : ""}
    `;
    chartTooltipEl.style.display = "block";
    const wrapRect = canvasEl.parentElement.getBoundingClientRect();
    chartTooltipEl.style.left = Math.min(wrapRect.width - 185, Math.max(10, e.clientX - wrapRect.left + 12)) + "px";
    chartTooltipEl.style.top = Math.max(6, e.clientY - wrapRect.top - 52) + "px";
  }

  [predCanvas, hpCanvas].forEach((c) => {
    c.addEventListener("mousedown", (e) => { chartDragging = true; seekFromChartEvent(c, e); });
    c.addEventListener("mousemove", (e) => { updateChartHover(c, e); if (chartDragging) seekFromChartEvent(c, e); });
    c.addEventListener("mouseleave", () => { chartTooltipEl.style.display = "none"; });
  });
  window.addEventListener("mouseup", () => { chartDragging = false; });

  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.code === "Space") { e.preventDefault(); btnPlay.click(); }
    else if (e.code === "ArrowRight") seekTo(STATE.t + 5);
    else if (e.code === "ArrowLeft") seekTo(STATE.t - 5);
  });

  window.addEventListener("resize", () => { renderMap(); renderPredChart(); renderHpChart(); });

  initMatchUI();
  requestAnimationFrame(tick);
})();
</script>
</body>
</html>
"""


def build_visualizer(
    cache_dir: Path,
    predictions_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Read all Zero Build BR cache_json files + parquet predictions, emit match_data/*.js and HTML."""
    json_files = sorted(glob.glob(str(cache_dir / "*.json")))
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in {cache_dir}")

    pq = pd.read_parquet(predictions_path)
    pred_groups = {mid: grp for mid, grp in pq.groupby("match_id")}

    match_data_dir = output_path.parent / "match_data"
    match_data_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Clear stale match_data/*.js so counts match exact 96 BR files
    for old_js in match_data_dir.glob("*.js"):
        old_js.unlink()

    records: list[tuple[dict[str, Any], dict[str, Any]]] = []
    skipped_creative: list[str] = []

    for f_str in json_files:
        p = Path(f_str)
        with p.open("r", encoding="utf-8") as fh:
            probe = json.load(fh)
        if not (probe.get("Metadata") or {}).get("Playlist"):
            skipped_creative.append(p.name)
            continue

        mid = p.stem
        idx_entry, payload = extract_match_payload(p, pred_groups.get(mid))
        records.append((idx_entry, payload))

    # Sort newest-first by recordedAt
    records.sort(key=lambda pair: pair[0]["recordedAt"], reverse=True)

    match_index: list[dict[str, Any]] = []
    featured_payload: dict[str, Any] | None = None
    total_js_bytes = 0

    for idx_entry, payload in records:
        match_index.append(idx_entry)
        mid = payload["id"]
        if mid == FEATURED_MATCH_ID:
            featured_payload = payload

        js_body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
        js_text = f"window.__registerMatchData({json.dumps(mid)},{js_body});\n"
        js_file = match_data_dir / f"{mid}.js"
        js_file.write_text(js_text, encoding="utf-8")
        total_js_bytes += js_file.stat().st_size

    if featured_payload is None and records:
        featured_payload = records[0][1]

    featured_id = featured_payload["id"] if featured_payload else ""
    featured_js = (
        f"window.__registerMatchData({json.dumps(featured_id)},{json.dumps(featured_payload, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')});"
        if featured_payload
        else ""
    )
    index_json = json.dumps(match_index, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    html_out = (
        HTML_TEMPLATE.replace("__MATCH_INDEX_JSON__", index_json)
        .replace("__FEATURED_MATCH_REGISTER_JS__", featured_js)
        .replace("__FEATURED_MATCH_ID__", featured_id)
    )
    output_path.write_text(html_out, encoding="utf-8")

    return {
        "output_path": str(output_path),
        "output_bytes": output_path.stat().st_size,
        "match_data_dir": str(match_data_dir),
        "match_count": len(records),
        "skipped_creative": skipped_creative,
        "with_predictions": sum(1 for m in match_index if m["hasPredictions"]),
        "wins": sum(1 for m in match_index if m["isWin"]),
        "total_js_bytes": total_js_bytes,
        "featured_id": featured_id,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 96-match interactive Fortnite visualizer + AI Coach.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    summary = build_visualizer(args.cache_dir, args.predictions, args.output)
    html_kb = summary["output_bytes"] / 1024.0
    js_mb = summary["total_js_bytes"] / (1024.0 * 1024.0)
    print(f"Generated HTML: {summary['output_path']} ({html_kb:.1f} KB)")
    print(
        f"Match JS chunks: {summary['match_count']} files in {summary['match_data_dir']} "
        f"({js_mb:.2f} MB total), wins={summary['wins']}, withPredictions={summary['with_predictions']}"
    )
    print(f"Skipped Creative/UEFN: {summary['skipped_creative']}")
    print(f"Featured inline match: {summary['featured_id']}")


if __name__ == "__main__":
    main()
