import urllib.request
import re
import json

def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read().decode("utf-8", "ignore")

def extract_next_f_text(html):
    chunks = re.findall(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)', html, re.DOTALL)
    decoded = []
    for c in chunks:
        try:
            decoded.append(json.loads(f'"{c}"'))
        except Exception:
            decoded.append(c)
    return "".join(decoded)

# 1. Profile page
profile_url = "https://playgoals.com/en/user-stats/c2f22bf2-6dcb-4ac5-b9cc-b7cd2594ab21/admex"
p_html = fetch(profile_url)
p_data = extract_next_f_text(p_html)

print("=== PROFILE __next_f ANALYSIS ===")
# Look for match IDs or API endpoints
uuids = sorted(set(re.findall(r"[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}", p_data)))
print(f"Total UUIDs in profile __next_f: {len(uuids)}")
for u in uuids[:10]:
    # find context around uuid
    idx = p_data.find(u)
    ctx = p_data[max(0, idx-40):min(len(p_data), idx+len(u)+40)].replace("\n", " ")
    print(f"  {u} -> ...{ctx}...")

api_matches = sorted(set(re.findall(r'https?://[^\s"\'<>]+', p_data)))
print("URLs in profile __next_f:", [u for u in api_matches if "api" in u or "goals" in u or "supabase" in u or "match" in u][:15])

# 2. Match page
match_url = "https://playgoals.com/en/match-stat/7fd9ce68-b1c4-4a5f-b175-b713c78063a9"
m_html = fetch(match_url)
m_data = extract_next_f_text(m_html)

print("\n=== MATCH __next_f ANALYSIS ===")
# Find JSON objects containing match stats
for key in ['"possession"', '"shots"', '"xg"', '"passes"', '"tackles"', '"homeTeam"', '"awayTeam"', '"score"']:
    idx = m_data.find(key)
    if idx != -1:
        snippet = m_data[max(0, idx-50):min(len(m_data), idx+150)].replace("\n", " ")
        print(f"Found {key}: ...{snippet}...")
    else:
        print(f"Not found: {key}")
