import urllib.request
import re

def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read().decode("utf-8", "ignore")

profile_url = "https://playgoals.com/en/user-stats/c2f22bf2-6dcb-4ac5-b9cc-b7cd2594ab21/admex"
match_url = "https://playgoals.com/en/match-stat/7fd9ce68-b1c4-4a5f-b175-b713c78063a9"

p_html = fetch(profile_url)
print("=== PROFILE PAGE ===")
print("Length:", len(p_html))
print("Has __next_f:", "__next_f" in p_html)
match_links = sorted(set(re.findall(r"/en/match-stat/[a-f0-9-]+", p_html)))
print(f"Match-stat links ({len(match_links)}):", match_links[:5])
sub_links = sorted(set(re.findall(r'href="(/en/[^"]+)"', p_html)))
print(f"Internal /en/ links ({len(sub_links)}):", sub_links[:15])
p_uuids = sorted(set(re.findall(r"[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}", p_html)))
print(f"UUIDs in profile ({len(p_uuids)}):", p_uuids[:10])
p_chunks = re.findall(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)', p_html)
print(f"Profile __next_f chunks: {len(p_chunks)}, total chars: {sum(len(c) for c in p_chunks)}")

m_html = fetch(match_url)
print("\n=== MATCH PAGE ===")
print("Length:", len(m_html))
print("Has __next_f:", "__next_f" in m_html)
user_links = sorted(set(re.findall(r"/en/user-stats/[^\"'<>\\]+", m_html)))
print(f"User-stats links ({len(user_links)}):", user_links[:10])
keywords = ["possession", "shots", "xg", "passes", "tackles", "interceptions", "goals", "heatmap", "events", "formation", "rating"]
print("Keywords:", {k: k in m_html.lower() for k in keywords})
m_chunks = re.findall(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)', m_html)
print(f"Match __next_f chunks: {len(m_chunks)}, total chars: {sum(len(c) for c in m_chunks)}")
