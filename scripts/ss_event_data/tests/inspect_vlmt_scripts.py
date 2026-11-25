import urllib.request
import ssl
import re

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

base = 'https://interactiveapps-soccer-live-vs001.akamaized.net/Live/f1a5bb86.60a9c6d8/js/'

for fname in ['vlmt-init-from-url.js', 'main.js']:
    url = base + fname
    print(f"\n=================== {fname} ===================")
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        with urllib.request.urlopen(req, context=ctx) as resp:
            content = resp.read().decode('utf-8', errors='ignore')
            print(f"Length: {len(content)}")
            print(content[:2000])
    except Exception as e:
        print("Error:", e)
