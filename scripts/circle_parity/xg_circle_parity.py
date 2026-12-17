import csv
from collections import defaultdict
from datetime import datetime
from analyze_2026_2027 import find_hamilton_cycle


def load_xg_matches(csv_path):
    """Load unique played matches with both teams' ExpG paired by gameId."""
    by_game = defaultdict(dict)
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("gameStatus") and row["gameStatus"] != "Played":
                continue
            gid = row["gameId"]
            side = "home" if row["Home"] == "true" else "away"
            by_game[gid][side] = row

    matches = []
    for gid, pair in by_game.items():
        if "home" not in pair or "away" not in pair:
            continue
        h = pair["home"]
        a = pair["away"]
        date_str = h["Date"]
        matches.append({
            "gameId": gid,
            "week": int(h["Week"]),
            "date_str": date_str,
            "date": datetime.strptime(date_str, "%Y-%m-%d"),
            "home": h["teamFullName"],
            "away": a["teamFullName"],
            "home_score": int(h["score"]),
            "away_score": int(a["score"]),
            "home_xg": float(h["ExpG"]),
            "away_xg": float(a["ExpG"]),
        })

    matches.sort(key=lambda m: (m["date"], m["week"], m["home"]))
    return matches


def evaluate_threshold(matches, teams, delta, use_goals=False):
    """
    Evaluate Circle of Parity emergence for a given xG margin `delta`
    (or actual goals when `use_goals=True`).
    """
    graph = defaultdict(set)
    edge_info = defaultdict(dict)
    decisive = 0
    draws = 0

    for idx, m in enumerate(matches, start=1):
        if use_goals:
            diff = m["home_score"] - m["away_score"]
            cond = diff != 0
        else:
            diff = m["home_xg"] - m["away_xg"]
            cond = abs(diff) > delta

        if cond:
            decisive += 1
            if diff > 0:
                w, l = m["home"], m["away"]
            else:
                w, l = m["away"], m["home"]

            graph[w].add(l)
            if l not in edge_info[w]:
                edge_info[w][l] = (
                    m["date_str"],
                    m["week"],
                    f"{m['home_xg']:.2f}-{m['away_xg']:.2f}",
                    f"{m['home_score']}-{m['away_score']}",
                )

            if len(graph) >= len(teams):
                cycle = find_hamilton_cycle(teams, graph)
                if cycle:
                    return {
                        "found": True,
                        "played_matches": idx,
                        "decisive": decisive,
                        "draws": draws,
                        "unique_edges": sum(len(v) for v in graph.values()),
                        "week": m["week"],
                        "date_str": m["date_str"],
                        "trigger": m,
                        "cycle": cycle,
                        "edge_info": edge_info,
                    }
        else:
            draws += 1

    # Not found across all played matches; also report how many teams have >=1 in & out edge
    return {
        "found": False,
        "played_matches": len(matches),
        "decisive": decisive,
        "draws": draws,
        "unique_edges": sum(len(v) for v in graph.values()),
        "teams_with_win": len([t for t in teams if len(graph[t]) > 0]),
        "teams_with_loss": len({l for outs in graph.values() for l in outs}),
    }


def main():
    matches = load_xg_matches("nb1_2026-2027.csv")
    teams = sorted({m["home"] for m in matches} | {m["away"] for m in matches})

    print(f"NB I 2026-2027 | Csapatok: {len(teams)} | Lejatszott meccsek: {len(matches)}")
    print("=" * 94)
    header = (
        f"{'Mod / xG diff':16s} | {'Allapot':8s} | {'Week':>4s} | {'Datum':>10s} | "
        f"{'Meccs':>5s} | {'Dontott':>7s} | {'Dontetl':>7s} | {'El':>3s} | {'Zaro meccs'}"
    )
    print(header)
    print("-" * len(header))

    goal_res = evaluate_threshold(matches, teams, delta=0.0, use_goals=True)
    if goal_res["found"]:
        tr = goal_res["trigger"]
        print(
            f"{'Valos golok':16s} | {'OK':8s} | {goal_res['week']:4d} | {goal_res['date_str']:>10s} | "
            f"{goal_res['played_matches']:5d} | {goal_res['decisive']:7d} | {goal_res['draws']:7d} | "
            f"{goal_res['unique_edges']:3d} | {tr['home']} - {tr['away']} ({tr['home_score']}-{tr['away_score']})"
        )

    deltas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0]
    results_by_delta = {}

    for d in deltas:
        res = evaluate_threshold(matches, teams, delta=d, use_goals=False)
        results_by_delta[d] = res
        label = f"xG diff > {d:.2f}"
        if res["found"]:
            tr = res["trigger"]
            print(
                f"{label:16s} | {'OK':8s} | {res['week']:4d} | {res['date_str']:>10s} | "
                f"{res['played_matches']:5d} | {res['decisive']:7d} | {res['draws']:7d} | "
                f"{res['unique_edges']:3d} | {tr['home']} - {tr['away']} (xG {tr['home_xg']:.2f}-{tr['away_xg']:.2f})"
            )
        else:
            print(
                f"{label:16s} | {'NINCS':8s} | {'-':>4s} | {'-':>10s} | "
                f"{res['played_matches']:5d} | {res['decisive']:7d} | {res['draws']:7d} | "
                f"{res['unique_edges']:3d} | win:{res['teams_with_win']}/12, loss:{res['teams_with_loss']}/12"
            )

    # Print sample xG Circles of Parity (e.g., 0.30 and highest found)
    found_deltas = [d for d in deltas if results_by_delta[d]["found"]]
    to_show = []
    if 0.3 in found_deltas:
        to_show.append(0.3)
    if found_deltas and found_deltas[-1] not in to_show:
        to_show.append(found_deltas[-1])

    for d in to_show:
        res = results_by_delta[d]
        print(f"\n--- xG Circle of Parity (xG diff > {d:.2f}, {res['date_str']}, Week {res['week']}, {res['played_matches']}. meccs) ---")
        cyc = res["cycle"]
        for i in range(len(cyc) - 1):
            a, b = cyc[i], cyc[i + 1]
            dt, wk, xg_sc, g_sc = res["edge_info"][a][b]
            print(f"  {i + 1:2d}. {a:20s} -> {b:20s} | Week {wk:2d} | {dt} | xG {xg_sc} (gol {g_sc})")


if __name__ == "__main__":
    main()
