import urllib.request, ssl

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

url = 'https://interactiveapps-soccer-live-vs001.akamaized.net/Live/f1a5bb86.60a9c6d8/iframes/vlmt-3d/index.html'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
try:
    with urllib.request.urlopen(req, context=ctx) as resp:
        content = resp.read().decode('utf-8', errors='ignore')
        print(f"Length: {len(content)}")
        print(content)
except Exception as e:
    print("Error:", e)
