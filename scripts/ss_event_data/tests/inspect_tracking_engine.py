import urllib.request, ssl, re

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

url = 'https://interactiveapps-soccer-live-vs001.akamaized.net/Live/f1a5bb86.60a9c6d8/iframes/vlmt-3d/app/vlmt-light.js'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req, context=ctx) as resp:
    js = resp.read().decode('utf-8', errors='ignore')

matches = list(re.finditer(r'_tracking[a-zA-Z0-9_]*', js))
print(f"Total _tracking occurrences: {len(matches)}")
for m in set(m.group(0) for m in matches):
    print(" -", m)

matches2 = list(re.finditer(r'HawkEye|trackingData|playerCoordinates|ballCoordinates', js, re.IGNORECASE))
print(f"\nOther tracking occurrences: {len(matches2)}")
for m in set(m.group(0) for m in matches2):
    print(" -", m)
