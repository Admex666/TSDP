import urllib.request
import re
import json
from pathlib import Path

url = "https://playgoals.com/en/match-stat/7fd9ce68-b1c4-4a5f-b175-b713c78063a9"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=15) as resp:
    html = resp.read().decode("utf-8", "ignore")

chunks = re.findall(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)', html, re.DOTALL)
decoded = []
for c in chunks:
    try:
        decoded.append(json.loads(f'"{c}"'))
    except Exception:
        decoded.append(c)
data = "".join(decoded)

def extract_json_at(text, key):
    """Find key in text and extract the balanced JSON object or array following it."""
    idx = text.find(f'"{key}":')
    if idx == -1:
        return None
    start = idx + len(f'"{key}":')
    while start < len(text) and text[start] in " \t\r\n":
        start += 1
    if start >= len(text) or text[start] not in "{[":
        return None
    open_ch = text[start]
    close_ch = "}" if open_ch == "{" else "]"
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    raw = text[start:i+1]
                    try:
                        return json.loads(raw)
                    except Exception as e:
                        print(f"JSON parse error for {key}: {e}")
                        return None
    return None

out_dir = Path("match_7fd9ce68")
out_dir.mkdir(exist_ok=True)

keys_to_extract = [
    "home_team",
    "away_team",
    "teamMetrics",
    "match_events",
    "eventStats",
    "playerHeatmaps",
]

summary = {}
for k in keys_to_extract:
    obj = extract_json_at(data, k)
    if obj is not None:
        out_path = out_dir / f"{k}.json"
        out_path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
        if isinstance(obj, list):
            summary[k] = f"list ({len(obj)} items) -> {out_path}"
        elif isinstance(obj, dict):
            summary[k] = f"dict ({len(obj)} keys: {list(obj.keys())[:8]}) -> {out_path}"
        else:
            summary[k] = f"{type(obj).__name__} -> {out_path}"
    else:
        summary[k] = "NOT FOUND"

for k, v in summary.items():
    print(f"{k}: {v}")
