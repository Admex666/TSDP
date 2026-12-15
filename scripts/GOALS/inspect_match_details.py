import urllib.request
import re
import json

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

# Check specific advanced metrics keywords
for kw in ['"xT"', '"xt"', '"ppda"', '"PPDA"', '"passing_network"', '"events"', '"shots"', '"shot_map"', '"shotMap"', '"heatmap"']:
    cnt = data.count(kw)
    print(f"Keyword {kw}: {cnt} occurrences")
    if cnt > 0:
        idx = data.find(kw)
        print("  Sample:", data[idx:idx+250].replace("\n", " "))

# Find all top-level keys inside teamMetrics.home
tm_idx = data.find('"teamMetrics":{"home":{')
if tm_idx != -1:
    snippet = data[tm_idx:tm_idx+1500]
    keys = re.findall(r'"([a-zA-Z0-9_]+)":', snippet)
    print("\nteamMetrics.home keys (sample):", list(dict.fromkeys(keys))[:30])

all_keys = sorted(set(re.findall(r'"([a-zA-Z0-9_]+)":', data)))
analytics_keys = [k for k in all_keys if any(w in k.lower() for w in ['shot', 'xg', 'xt', 'ppda', 'event', 'press', 'pass', 'heat', 'zone', 'coord', 'pos', 'carry', 'prog', 'recover'])]
print("\nAll analytics-related keys:", analytics_keys)
