import os
import sys
import json
import time
import urllib.request
import websocket
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_CSV = os.path.join(BASE_DIR, "data", "processed", "live_players_15534056.csv")
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

def record_22_players(duration_seconds: int = 30, interval: float = 1.0):
    print(f"Connecting to Chrome CDP to record 22 players for {duration_seconds}s...")
    resp = urllib.request.urlopen("http://127.0.0.1:9222/json")
    tabs = json.loads(resp.read().decode())
    
    widget_tab = None
    for t in tabs:
        if 'interactiveapps-soccer-live' in t.get('url', ''):
            widget_tab = t
            break
            
    if not widget_tab:
        raise RuntimeError("Widget iframe nem található a Chrome-ban!")

    ws = websocket.create_connection(widget_tab['webSocketDebuggerUrl'], timeout=10)
    ws.send(json.dumps({"id": 1, "method": "Runtime.enable"}))
    
    # Context 5 is the vlmt-2d iframe where Konva lives
    extract_script = """(() => {
        if (typeof Konva === 'undefined' || !Konva.stages || !Konva.stages[0]) {
            return [];
        }
        const st = Konva.stages[0];
        const players = [];
        
        function scan(node) {
            if (!node) return;
            if (node.getClassName() === 'Text') {
                const text = node.text();
                // Filter player names (longer than 2 characters and not numeric)
                if (text && text.length > 2 && isNaN(Number(text))) {
                    const pos = node.getAbsolutePosition();
                    players.push({
                        player_name: text,
                        canvas_x: pos.x,
                        canvas_y: pos.y
                    });
                }
            }
            if (node.getChildren) {
                node.getChildren().forEach(scan);
            }
        }
        scan(st);
        return {
            stage_width: st.width(),
            stage_height: st.height(),
            players: players
        };
    })()"""
    
    msg_id = 10
    start_time = time.time()
    records = []
    
    print("Collecting 22 player frames...")
    while time.time() - start_time < duration_seconds:
        msg_id += 1
        ws.send(json.dumps({
            "id": msg_id,
            "method": "Runtime.evaluate",
            "params": {
                "expression": extract_script,
                "contextId": 5,
                "returnByValue": True
            }
        }))
        
        while True:
            resp_raw = json.loads(ws.recv())
            if resp_raw.get("id") == msg_id:
                val = resp_raw.get("result", {}).get("result", {}).get("value")
                if val and "players" in val:
                    now_ts = time.time()
                    sw = val.get("stage_width", 328)
                    sh = val.get("stage_height", 186)
                    for p in val["players"]:
                        # Normalize to 0-100 pitch coordinates
                        # Pitch on 2D widget is scaled inside stage
                        norm_x = (p["canvas_x"] / sw) * 100.0
                        norm_y = (p["canvas_y"] / sh) * 100.0
                        records.append({
                            "timestamp": now_ts,
                            "time_offset": round(now_ts - start_time, 2),
                            "player_name": p["player_name"],
                            "canvas_x": p["canvas_x"],
                            "canvas_y": p["canvas_y"],
                            "pitch_x": round(norm_x, 2),
                            "pitch_y": round(norm_y, 2)
                        })
                break
        time.sleep(interval)
        
    ws.close()
    
    df = pd.DataFrame(records)
    print(f"Captured {len(df)} player position snapshots!")
    if not df.empty:
        df.to_csv(OUTPUT_CSV, index=False)
        print(f"Saved player positions to: {OUTPUT_CSV}")
        print("Unique players tracked:", df["player_name"].nunique())
        print(df["player_name"].unique())
    return df

if __name__ == "__main__":
    record_22_players(duration_seconds=30, interval=1.0)
