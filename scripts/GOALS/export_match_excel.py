import json
from pathlib import Path
import pandas as pd

in_dir = Path("match_7fd9ce68")
out_xlsx = in_dir / "match_7fd9ce68.xlsx"

home_team = json.loads((in_dir / "home_team.json").read_text(encoding="utf-8"))
away_team = json.loads((in_dir / "away_team.json").read_text(encoding="utf-8"))
team_metrics = json.loads((in_dir / "teamMetrics.json").read_text(encoding="utf-8"))
match_events = json.loads((in_dir / "match_events.json").read_text(encoding="utf-8"))
event_stats = json.loads((in_dir / "eventStats.json").read_text(encoding="utf-8"))
player_heatmaps = json.loads((in_dir / "playerHeatmaps.json").read_text(encoding="utf-8"))

def flatten_dict(d, parent_key=""):
    items = {}
    for k, v in d.items():
        new_key = f"{parent_key}.{k}" if parent_key else k
        if isinstance(v, dict):
            # skip huge nested passing_network nodes/edges in summary
            if k in ("nodes", "edges"):
                items[new_key + "_count"] = len(v)
            else:
                items.update(flatten_dict(v, new_key))
        elif isinstance(v, list):
            items[new_key + "_count"] = len(v)
        else:
            items[new_key] = v
    return items

# 1. Summary sheet (Home vs Away)
home_flat = {"team": "home", **flatten_dict(home_team), **flatten_dict(team_metrics.get("home", {}))}
away_flat = {"team": "away", **flatten_dict(away_team), **flatten_dict(team_metrics.get("away", {}))}
all_metrics = list(dict.fromkeys(list(home_flat.keys()) + list(away_flat.keys())))
df_summary = pd.DataFrame({
    "metric": all_metrics,
    "home": [home_flat.get(m) for m in all_metrics],
    "away": [away_flat.get(m) for m in all_metrics],
})

# 2. Match Events
df_events = pd.json_normalize(match_events)

# 3. Event Stats
df_event_stats = pd.json_normalize(event_stats)

# 4. Passing Network Nodes & Edges
nodes_rows = []
edges_rows = []
for side in ("home", "away"):
    pn = team_metrics.get(side, {}).get("passing_network", {})
    for char_id, info in pn.get("nodes", {}).items():
        nodes_rows.append({"side": side, "character_id": char_id, **info})
    for edge in pn.get("edges", []):
        edges_rows.append({"side": side, **edge})

df_nodes = pd.DataFrame(nodes_rows)
df_edges = pd.DataFrame(edges_rows)

# 5. Player Heatmaps (summary per player)
hm_rows = []
for char_id, hm in player_heatmaps.items():
    if isinstance(hm, dict):
        hm_rows.append({"character_id": char_id, **flatten_dict(hm)})
    elif isinstance(hm, list):
        hm_rows.append({"character_id": char_id, "points_count": len(hm)})
    else:
        hm_rows.append({"character_id": char_id, "value": hm})
df_heatmaps = pd.DataFrame(hm_rows)

with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
    df_summary.to_excel(writer, sheet_name="Summary", index=False)
    df_events.to_excel(writer, sheet_name="Match_Events", index=False)
    df_event_stats.to_excel(writer, sheet_name="Event_Stats", index=False)
    df_nodes.to_excel(writer, sheet_name="Passing_Nodes", index=False)
    df_edges.to_excel(writer, sheet_name="Passing_Edges", index=False)
    df_heatmaps.to_excel(writer, sheet_name="Player_Heatmaps", index=False)

print(f"Saved Excel: {out_xlsx}")
print("Sheets:", ["Summary", "Match_Events", "Event_Stats", "Passing_Nodes", "Passing_Edges", "Player_Heatmaps"])
