import urllib.request
import ssl
import re

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

base_url = 'https://interactiveapps-soccer-live-vs001.akamaized.net/Live/'
req = urllib.request.Request(
    base_url + 'index.html',
    headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36', 'Referer': 'https://www.sofascore.com/'}
)

with urllib.request.urlopen(req, context=ctx) as resp:
    html = resp.read().decode('utf-8', errors='ignore')

print("--- Index HTML ---")
print(html)

scripts = re.findall(r'src=["\']([^"\']+\.js[^"\']*)["\']', html)
print("\n--- Script Sources ---")
for s in scripts:
    print(s)
