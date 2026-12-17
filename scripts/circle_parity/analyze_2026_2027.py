import csv
from collections import defaultdict
from datetime import datetime
import pandas as pd

GAMELOGS_XLSX = r"E:\Data\TSDP\datafiles\gamelogs_raw.xlsx"


def load_nb1_csv(csv_path):
    """Load unique played matches (Home == 'true') from an NB I CSV file."""
    matches = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["Home"] != "true":
                continue
            if row.get("gameStatus") and row["gameStatus"] != "Played":
                continue

            home = row["teamFullName"]
            away = row["opponentFullName"]
            result = row["Result"]
            week = int(row["Week"])
            date_str = row["Date"]
            date_obj = datetime.strptime(date_str, "%Y-%m-%d")
            score = f"{row['score']}-{row['finalScoreOpponent']}"

            winner, loser = None, None
            if result.startswith("W"):
                winner, loser = home, away
            elif result.startswith("L"):
                winner, loser = away, home

            matches.append({
                "week": week,
                "date_str": date_str,
                "date": date_obj,
                "home": home,
                "away": away,
                "score": score,
                "winner": winner,
                "loser": loser,
            })

    return matches


def load_xlsx_country_seasons(xlsx_path, countries=("HUN", "AUT")):
    """Load matches grouped by (Country, Season) from gamelogs_raw.xlsx."""
    df = pd.read_excel(xlsx_path)
    df = df[df["Country"].isin(countries)].copy()
    df["Date"] = pd.to_datetime(df["Date"])

    grouped = {}
    for (country, season), g in df.groupby(["Country", "Season"]):
        matches = []
        for _, row in g.iterrows():
            home = row["Home"]
            away = row["Away"]
            score_raw = str(row["Score"])
            sep = "–" if "–" in score_raw else "-"
            h_score, a_score = map(int, score_raw.split(sep))

            winner, loser = None, None
            if h_score > a_score:
                winner, loser = home, away
            elif a_score > h_score:
                winner, loser = away, home

            d = row["Date"].to_pydatetime()
            matches.append({
                "week": int(row["Wk"]),
                "date_str": d.strftime("%Y-%m-%d"),
                "date": d,
                "home": home,
                "away": away,
                "score": f"{h_score}-{a_score}",
                "winner": winner,
                "loser": loser,
            })
        grouped[(country, season)] = matches
    return grouped


def find_hamilton_cycle(teams, graph):
    """Find a directed Hamilton cycle covering all teams, or return None."""
    n = len(teams)
    if n < 3:
        return None

    def backtrack(path, visited):
        if len(path) == n:
            if path[0] in graph[path[-1]]:
                return path + [path[0]]
            return None

        last = path[-1]
        for nei in sorted(graph[last]):
            if nei not in visited:
                visited.add(nei)
                res = backtrack(path + [nei], visited)
                if res:
                    return res
                visited.remove(nei)
        return None

    for start in sorted(teams):
        res = backtrack([start], {start})
        if res:
            return res
    return None


def analyze_matches(name, matches):
    """Analyze Circle of Parity emergence by played matches, decisive matches, and Week."""
    teams = sorted({m["home"] for m in matches} | {m["away"] for m in matches})
    chrono_matches = sorted(matches, key=lambda m: (m["date"], m["week"], m["home"]))

    graph = defaultdict(set)
    edge_info = defaultdict(dict)

    chrono_cycle = None
    chrono_trigger = None
    decisive_so_far = 0
    draws_so_far = 0

    for idx, m in enumerate(chrono_matches, start=1):
        if m["winner"] is not None:
            decisive_so_far += 1
            w, l = m["winner"], m["loser"]
            graph[w].add(l)
            if l not in edge_info[w]:
                edge_info[w][l] = (m["date_str"], m["week"], m["score"], idx)

            if len(graph) >= len(teams):
                cycle = find_hamilton_cycle(teams, graph)
                if cycle:
                    chrono_cycle = cycle
                    unique_edges = sum(len(v) for v in graph.values())
                    chrono_trigger = {
                        "played_matches": idx,
                        "decisive_matches": decisive_so_far,
                        "draws": draws_so_far,
                        "unique_edges": unique_edges,
                        "match": m,
                    }
                    break
        else:
            draws_so_far += 1

    # Also compute Week-grouped emergence (as in multi_league.py)
    max_week = max(m["week"] for m in matches)
    week_graph = defaultdict(set)
    first_week = None
    week_played_matches = 0
    for wk in range(1, max_week + 1):
        wk_ms = [m for m in matches if m["week"] == wk]
        week_played_matches += len(wk_ms)
        for m in wk_ms:
            if m["winner"] is not None:
                week_graph[m["winner"]].add(m["loser"])
        if len(week_graph) >= len(teams):
            if find_hamilton_cycle(teams, week_graph):
                first_week = wk
                break

    return {
        "name": name,
        "teams": teams,
        "total_matches": len(matches),
        "max_week": max_week,
        "date_range": (chrono_matches[0]["date_str"], chrono_matches[-1]["date_str"]),
        "chrono_cycle": chrono_cycle,
        "chrono_trigger": chrono_trigger,
        "chrono_edge_info": edge_info,
        "first_week": first_week,
        "week_played_matches": week_played_matches if first_week else None,
    }


def main():
    xlsx_data = load_xlsx_country_seasons(GAMELOGS_XLSX, countries=("HUN", "AUT"))

    results = []
    for (country, season) in sorted(xlsx_data.keys()):
        results.append(analyze_matches(f"{country} {season}", xlsx_data[(country, season)]))

    results.append(analyze_matches("HUN 2025-2026", load_nb1_csv("nb1.csv")))
    results.append(analyze_matches("HUN 2026-2027 (eddig)", load_nb1_csv("nb1_2026-2027.csv")))

    print("\n" + "=" * 92)
    print("CIRCLE OF PARITY - FORDULO ES LEJATSZOTT MERKOZESEK SZERINT (12 csapatos ligak)")
    print("=" * 92)
    header = (
        f"{'Szezon':22s} | {'Csapat':>6s} | {'Week':>4s} | {'Kron. datum':>11s} | "
        f"{'Meccs':>5s} | {'Dontott':>7s} | {'Dontetl':>7s} | {'El':>3s} | {'Meccs/csapat':>12s}"
    )
    print(header)
    print("-" * len(header))

    hun_weeks = []
    hun_matches = []

    for r in results:
        n_teams = len(r["teams"])
        t = r["chrono_trigger"]
        if t:
            pm = t["played_matches"]
            dm = t["decisive_matches"]
            dr = t["draws"]
            ue = t["unique_edges"]
            dt = t["match"]["date_str"]
            mpt = (2 * pm) / n_teams
            print(
                f"{r['name']:22s} | {n_teams:6d} | {r['first_week']:4d} | {dt:>11s} | "
                f"{pm:5d} | {dm:7d} | {dr:7d} | {ue:3d} | {mpt:12.2f}"
            )
            if r["name"].startswith("HUN"):
                hun_weeks.append(r["first_week"])
                hun_matches.append(pm)
        else:
            print(f"{r['name']:22s} | {n_teams:6d} |  N/A |         N/A |   N/A |     N/A |     N/A | N/A |          N/A")

    print("\n" + "-" * 60)
    print(f"HUN (5 szezon) atlagos fordulo:          {sum(hun_weeks)/len(hun_weeks):.2f}")
    print(f"HUN (5 szezon) atlagos lejatszott meccs: {sum(hun_matches)/len(hun_matches):.2f}")
    print(f"HUN (5 szezon) median lejatszott meccs:  {sorted(hun_matches)[len(hun_matches)//2]}")


if __name__ == "__main__":
    main()
