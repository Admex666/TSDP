import asyncio
import json
import re
import urllib.request
from playwright.async_api import async_playwright

async def check_profile_playwright():
    url = "https://playgoals.com/en/user-stats/c2f22bf2-6dcb-4ac5-b9cc-b7cd2594ab21/admex"
    api_calls = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()

        async def on_response(resp):
            ct = resp.headers.get("content-type", "")
            if "json" in ct or "api" in resp.url or "match" in resp.url or "user" in resp.url:
                if not resp.url.endswith((".js", ".css", ".woff2", ".png", ".svg", ".webp")):
                    api_calls.append((resp.status, resp.url, ct))

        page.on("response", on_response)
        await page.goto(url, wait_until="networkidle", timeout=30000)
        await page.wait_for_timeout(2000)

        links = await page.eval_on_selector_all("a[href]", "els => els.map(e => e.getAttribute('href'))")
        match_links = sorted(set(l for l in links if l and "match-stat" in l))
        await browser.close()

    print("=== PROFILE PLAYWRIGHT RESULT ===")
    print(f"Match links found in DOM ({len(match_links)}):")
    for l in match_links[:10]:
        print(" ", l)
    print(f"\nInteresting network responses ({len(api_calls)}):")
    for status, u, ct in api_calls[:15]:
        print(f"  [{status}] {u} ({ct})")

def parse_match_stats():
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

    print("\n=== CONCRETE MATCH STATS (7fd9ce68-b1c4-4a5f-b175-b713c78063a9) ===")
    # Extract match summary & teamMetrics
    m_res = re.search(r'"home_team":\{.*?\},"away_team":\{.*?\},"match_result":"([^"]+)"', data)
    if m_res:
        print("Match result block:", m_res.group(0))

    # Extract possession
    pos = re.findall(r'"possession":\{"seconds":([0-9.]+),"pct":([0-9.]+)\}', data)
    if len(pos) >= 2:
        print(f"Possession: Home {float(pos[0][1]):.1f}% ({float(pos[0][0]):.0f}s) | Away {float(pos[1][1]):.1f}% ({float(pos[1][0]):.0f}s)")

    # Aggregate player stats if present
    players = re.findall(r'"minutes_played":(\d+),"interceptions":(\d+),"tackles":(\d+),"tackles_successful":(\d+),"passes_attempted":(\d+),"passes_completed":(\d+)', data)
    print(f"Player stat records found: {len(players)}")
    if players:
        tot_int = sum(int(p[1]) for p in players)
        tot_tck = sum(int(p[2]) for p in players)
        tot_tck_ok = sum(int(p[3]) for p in players)
        tot_pass_att = sum(int(p[4]) for p in players)
        tot_pass_ok = sum(int(p[5]) for p in players)
        print(f"Aggregated (all {len(players)} player records): Passes {tot_pass_ok}/{tot_pass_att} ({100*tot_pass_ok/max(1,tot_pass_att):.1f}%), Tackles {tot_tck_ok}/{tot_tck}, Interceptions {tot_int}")

if __name__ == "__main__":
    asyncio.run(check_profile_playwright())
    parse_match_stats()
