import urllib.request, ssl, re

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

url = 'https://interactiveapps-soccer-live-vs001.akamaized.net/Live/f1a5bb86.60a9c6d8/iframes/vlmt-3d/app/vlmt-light.js'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req, context=ctx) as resp:
    js = resp.read().decode('utf-8', errors='ignore')

# Search for window exposures or global objects
print("--- Globals on window ---")
window_matches = re.findall(r'window\.([a-zA-Z0-9_$]+)\s*=', js)
print("Assigned to window:", set(window_matches))

# Search for player positions / ball positions
print("\n--- Player / Ball references ---")
for m in re.finditer(r'(getPlayers|playersList|playersManager|ballPosition|renderCanvas|createScene)', js):
    start = max(0, m.start() - 60)
    end = min(len(js), m.end() + 100)
    print(f"[{m.group(0)}]: {js[start:end]}\n")
