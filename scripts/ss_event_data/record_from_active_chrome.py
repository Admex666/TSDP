import os
import sys
import time
import json
import urllib.request
import websocket
import pandas as pd

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

def attach_and_record_nested_vlmt(
    match_id: int = 16939014,
    duration_seconds: int = 30,
    interval_seconds: float = 0.5,
    cdp_port: int = 9222
):
    print(f"--- Csatlakozás a megnyitott Chrome-hoz (Port {cdp_port}) ---")
    
    # 1. Lekérjük a lapokat
    try:
        req = urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json")
        tabs = json.loads(req.read().decode())
    except Exception as e:
        print(f"\n❌ Nem sikerült elérni a Chrome-ot a {cdp_port}-es porton: {e}")
        print("Indítsd a Chrome-ot így: chrome.exe --remote-debugging-port=9222")
        return

    # Keressük az iframe-et vagy a meccslapot
    target_tab = None
    for t in tabs:
        url = t.get("url", "")
        if str(match_id) in url or "akamaized.net" in url or "sofascore.com" in url:
            target_tab = t
            break

    if not target_tab:
        print("❌ Nem található a meccs vagy az akamaized iframe fül!")
        return

    print(f"✅ Csatlakozva: {target_tab.get('title')} ({target_tab.get('url')[:60]}...)")
    
    ws = websocket.create_connection(target_tab["webSocketDebuggerUrl"], timeout=10)
    
    msg_id = 0
    def send(method, params=None):
        nonlocal msg_id
        msg_id += 1
        ws.send(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
        while True:
            raw = ws.recv()
            d = json.loads(raw)
            if d.get("id") == msg_id:
                return d

    # Bekapcsoljuk a Runtime és Page tartományokat
    send("Runtime.enable")
    send("Page.enable")

    # Kinyerő kód, ami automatikusan bejárja az összes keretet/iframe-et a DOM-ban
    crawler_js = """
    (() => {
        const snapshot = {
            timestamp: Date.now(),
            time_str: new Date().toLocaleTimeString(),
            ball: null,
            players: []
        };

        // Kereső függvény minden elérhető ablakban/keretben
        function searchWindow(w) {
            try {
                if (w.BABYLON && w.BABYLON.Engine && w.BABYLON.Engine.Instances.length > 0) {
                    const scene = w.BABYLON.Engine.Instances[0].scenes[0];
                    if (scene) {
                        const nodes = [...scene.meshes, ...(scene.transformNodes || [])];
                        for (const n of nodes) {
                            const name = (n.name || '').toLowerCase();
                            if (name.includes('ball') && n.position) {
                                snapshot.ball = { x: n.position.x, y: n.position.y, z: n.position.z };
                            }
                            if ((name.includes('player') || name.includes('jersey') || name.includes('team')) && n.position) {
                                snapshot.players.push({
                                    name: n.name,
                                    team: name.includes('away') ? 'away' : (name.includes('home') ? 'home' : 'unknown'),
                                    x: n.position.x,
                                    y: n.position.y,
                                    z: n.position.z
                                });
                            }
                        }
                        return true;
                    }
                }
            } catch(e) {}

            // Rekurzív keresés a child frame-ekben
            if (w.frames && w.frames.length > 0) {
                for (let i = 0; i < w.frames.length; i++) {
                    try {
                        if (searchWindow(w.frames[i])) return true;
                    } catch(e) {}
                }
            }
            return false;
        }

        searchWindow(window);
        return snapshot;
    })()
    """

    records = []
    start_time = time.time()
    step = 0
    print(f"\n📡 Rögzítés indul ({duration_seconds}s, {interval_seconds}s lépésekkel)...")

    while time.time() - start_time < duration_seconds:
        res = send("Runtime.evaluate", {"expression": crawler_js, "returnByValue": True})
        val = res.get("result", {}).get("result", {}).get("value")
        
        if val:
            ts = val.get("timestamp")
            t_str = val.get("time_str")
            ball = val.get("ball") or {}
            players = val.get("players", [])

            if not players:
                records.append({
                    "step": step, "timestamp": ts, "time_str": t_str,
                    "ball_x": ball.get("x"), "ball_y": ball.get("y"), "ball_z": ball.get("z"),
                    "player_name": None, "team": None, "player_x": None, "player_y": None, "player_z": None
                })
            else:
                for p in players:
                    records.append({
                        "step": step, "timestamp": ts, "time_str": t_str,
                        "ball_x": ball.get("x"), "ball_y": ball.get("y"), "ball_z": ball.get("z"),
                        "player_name": p.get("name"), "team": p.get("team"),
                        "player_x": p.get("x"), "player_y": p.get("y"), "player_z": p.get("z")
                    })

            if step % 5 == 0:
                print(f"[{t_str}] Step {step} | Labda: {'OK' if ball else 'N/A'} | Játékosok száma: {len(players)}")

        step += 1
        time.sleep(interval_seconds)

    ws.close()
    
    df = pd.DataFrame(records)
    out_file = os.path.join(DATA_DIR, "processed", f"live_players_ball_tracking_{match_id}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    df.to_csv(out_file, index=False)
    print(f"\n✅ SIKER! {len(df)} sor mentve ide: {out_file}")

if __name__ == "__main__":
    attach_and_record_nested_vlmt(match_id=16939014, duration_seconds=30, interval_seconds=0.5)
