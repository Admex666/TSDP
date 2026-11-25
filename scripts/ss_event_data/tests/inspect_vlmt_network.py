import urllib.request, ssl, re

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

url = 'https://interactiveapps-soccer-live-vs001.akamaized.net/Live/f1a5bb86.60a9c6d8/iframes/vlmt-3d/app/vlmt-light.js'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req, context=ctx) as resp:
    js = resp.read().decode('utf-8', errors='ignore')

for term in ['WebSocket', 'wss://', 'match_timeline', 'Sportradar', 'sportsdata']:
    matches = list(re.finditer(re.escape(term), js, re.IGNORECASE))
    print(f"Term '{term}': {len(matches)} matches")
    for m in matches[:3]:
        snippet = js[max(0, m.start()-40):min(len(js), m.end()+80)]
        print(f"   -> {snippet}")
