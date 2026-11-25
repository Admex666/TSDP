import urllib.request, ssl, re

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

base = 'https://interactiveapps-soccer-live-vs001.akamaized.net/Live/f1a5bb86.60a9c6d8/iframes/vlmt-3d/'

for fname in ['js/vlmt-light.js', 'app/vlmt-light.js']:
    url = base + fname
    print(f"\n=================== {fname} ===================")
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        with urllib.request.urlopen(req, context=ctx) as resp:
            content = resp.read().decode('utf-8', errors='ignore')
            print(f"Length: {len(content)}")
            # search for keywords: player, ball, coordinates, tracking
            keywords = ['player', 'ball', 'coordinate', 'scene', 'mesh', 'position']
            for kw in keywords:
                matches = [m.start() for m in re.finditer(kw, content, re.IGNORECASE)]
                print(f"Keyword '{kw}': {len(matches)} occurrences")
            print("Preview first 500 chars:")
            print(content[:500])
    except Exception as e:
        print("Error:", e)
