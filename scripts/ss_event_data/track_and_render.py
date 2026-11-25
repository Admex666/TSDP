import os
import sys
import json
import time
import urllib.request
import argparse
import websocket
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mplsoccer import Pitch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PROCESSED = os.path.join(BASE_DIR, "data", "processed")
DATA_OUTPUT = os.path.join(BASE_DIR, "data", "output")
for d in [DATA_PROCESSED, DATA_OUTPUT]:
    os.makedirs(d, exist_ok=True)

BALL_IMG_UUID = "11276652-1617-438d-99bb-8795ec1f2b08"


def get_active_widget_tab(cdp_port: int = 9222):
    cdp_url = f"http://127.0.0.1:{cdp_port}/json"
    try:
        resp = urllib.request.urlopen(cdp_url, timeout=3)
        tabs = json.loads(resp.read().decode())
    except Exception as e:
        raise RuntimeError(f"Nem sikerült csatlakozni a Chrome-hoz a {cdp_port}-es porton!\nHiba: {e}")
    
    widget_tab = None
    for t in tabs:
        if 'interactiveapps-soccer-live' in t.get('url', ''):
            widget_tab = t
            break
            
    if not widget_tab:
        raise RuntimeError("Nem található az aktív Sportradar widget iframe a megnyitott oldalon!")
    return widget_tab


def record_match_frame(duration: int = 30, interval: float = 1.0, cdp_port: int = 9222) -> str:
    """Capture live 22 player positions AND ball position directly from the Konva canvas."""
    widget_tab = get_active_widget_tab(cdp_port)
    ws_url = widget_tab['webSocketDebuggerUrl']
    print(f"📡 Kapcsolódva a Sportradar 2D/3D motorhoz ({ws_url})...")
    
    ws = websocket.create_connection(ws_url, timeout=10)
    ws.send(json.dumps({"id": 1, "method": "Runtime.enable"}))
    
    extract_script = f"""(() => {{
        if (typeof Konva === 'undefined' || !Konva.stages || !Konva.stages[0]) {{
            return null;
        }}
        const st = Konva.stages[0];
        const players = [];
        let ball = null;
        
        function scan(node) {{
            if (!node) return;
            const cls = node.getClassName();
            
            // Extract player names and positions
            if (cls === 'Text') {{
                const text = node.text();
                if (text && text.length > 2 && isNaN(Number(text))) {{
                    const pos = node.getAbsolutePosition();
                    players.push({{
                        name: text,
                        x: pos.x,
                        y: pos.y
                    }});
                }}
            }}
            
            // Extract ball position from image asset
            if (cls === 'Image') {{
                const img = node.image();
                if (img && (img.src || img.currentSrc)) {{
                    const src = img.src || img.currentSrc;
                    if (src.includes('{BALL_IMG_UUID}')) {{
                        const pos = node.getAbsolutePosition();
                        ball = {{
                            x: pos.x,
                            y: pos.y
                        }};
                    }}
                }}
            }}
            
            if (node.getChildren) {{
                node.getChildren().forEach(scan);
            }}
        }}
        scan(st);
        return {{
            sw: st.width(),
            sh: st.height(),
            players: players,
            ball: ball
        }};
    }})()"""
    
    msg_id = 10
    start_time = time.time()
    records = []
    
    print(f"⏳ Adatgyűjtés folyamatban ({duration} másodperc: 22 játékos + LABDA)...")
    while time.time() - start_time < duration:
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
                if val:
                    now_ts = time.time()
                    time_off = round(now_ts - start_time, 2)
                    
                    # Players
                    for p in val.get("players", []):
                        records.append({
                            "timestamp": now_ts,
                            "time_offset": time_off,
                            "entity_type": "player",
                            "name": p["name"],
                            "canvas_x": p["x"],
                            "canvas_y": p["y"]
                        })
                        
                    # Ball
                    ball = val.get("ball")
                    if ball:
                        records.append({
                            "timestamp": now_ts,
                            "time_offset": time_off,
                            "entity_type": "ball",
                            "name": "BALL",
                            "canvas_x": ball["x"],
                            "canvas_y": ball["y"]
                        })
                break
        time.sleep(interval)
        
    ws.close()
    
    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("Nem sikerült adatokat rögzíteni.")
        
    timestamp_str = time.strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(DATA_PROCESSED, f"match_full_tracking_{timestamp_str}.csv")
    df.to_csv(csv_path, index=False)
    print(f"✅ Rögzítés befejezve: {csv_path} ({len(df)} rekord)")
    return csv_path


def render_full_video(csv_path: str, output_mp4: str = None) -> str:
    """Render animated pitch video with BOTH 22 players and moving glowing ball."""
    df = pd.read_csv(csv_path)
    df_players = df[df["entity_type"] == "player"].copy()
    df_ball = df[df["entity_type"] == "ball"].copy()
    
    unique_players = sorted(df_players["name"].unique())
    
    # Normalization bounds based on players pitch span
    min_cx, max_cx = df_players["canvas_x"].min(), df_players["canvas_x"].max()
    min_cy, max_cy = df_players["canvas_y"].min(), df_players["canvas_y"].max()
    
    N_STEPS = 5
    fps = 20
    
    pitch = Pitch(
        pitch_type='opta',
        pitch_color='#0b1120',
        line_color='#334155',
        linewidth=1.6,
        goal_type='box'
    )
    
    fig, ax = pitch.draw(figsize=(13, 8))
    fig.set_facecolor('#0b1120')
    
    ax.text(
        50, 105, "SOFASCORE LIVE KINEMATICS: 22 PLAYERS + 3D BALL",
        fontsize=16, fontweight='bold', color='#f8fafc',
        ha='center', va='bottom'
    )
    
    time_box = ax.text(5, -4, "", fontsize=12, fontweight='bold', color='#38bdf8', ha='left', va='top')
    
    # Determine teams roughly by initial average X position
    initial_x = df_players.groupby("name")["canvas_x"].mean()
    team_a = set(initial_x[initial_x <= initial_x.median()].index)
    
    # Legend
    ax.text(72, -4, "● Home (White)", fontsize=11, fontweight='bold', color='#f1f5f9', ha='left', va='top')
    ax.text(86, -4, "● Away (Orange)", fontsize=11, fontweight='bold', color='#fb923c', ha='left', va='top')
    ax.text(98, -4, "⚽ Ball (Cyan)", fontsize=11, fontweight='bold', color='#00f5d4', ha='left', va='top')
    
    scatter_a = ax.scatter([], [], s=130, color='#f8fafc', edgecolors='#0b1120', linewidth=1.5, zorder=5)
    scatter_b = ax.scatter([], [], s=130, color='#ea580c', edgecolors='#ffffff', linewidth=1.5, zorder=5)
    
    # Ball visual elements (core + glow + trail)
    ball_glow = ax.scatter([], [], s=280, color='#00f5d4', alpha=0.35, zorder=7)
    ball_core = ax.scatter([], [], s=85, color='#ffffff', edgecolors='#00f5d4', linewidth=2.0, zorder=8)
    ball_trail, = ax.plot([], [], color='#00f5d4', linewidth=2.2, alpha=0.75, zorder=6)
    
    player_labels = {}
    for p_name in unique_players:
        color = '#cbd5e1' if p_name in team_a else '#fed7aa'
        short_name = p_name.split()[-1]
        t = ax.text(0, 0, short_name, fontsize=8, fontweight='bold', color=color, ha='center', va='bottom', zorder=6)
        player_labels[p_name] = t
        
    # Interpolate players
    player_trajectories = {}
    for p_name in unique_players:
        sub = df_players[df_players["name"] == p_name].sort_values("time_offset")
        norm_x = (sub["canvas_x"].values - min_cx) / (max_cx - min_cx + 1e-5) * 85 + 7.5
        norm_y = (sub["canvas_y"].values - min_cy) / (max_cy - min_cy + 1e-5) * 85 + 7.5
        
        interp_x, interp_y = [], []
        for i in range(len(norm_x) - 1):
            interp_x.extend(np.linspace(norm_x[i], norm_x[i+1], N_STEPS, endpoint=False))
            interp_y.extend(np.linspace(norm_y[i], norm_y[i+1], N_STEPS, endpoint=False))
        interp_x.append(norm_x[-1])
        interp_y.append(norm_y[-1])
        player_trajectories[p_name] = (interp_x, interp_y)
        
    total_frames = len(list(player_trajectories.values())[0][0])
    
    # Interpolate ball
    ball_interp_x, ball_interp_y = [], []
    if not df_ball.empty:
        df_ball_sorted = df_ball.sort_values("time_offset")
        bnorm_x = (df_ball_sorted["canvas_x"].values - min_cx) / (max_cx - min_cx + 1e-5) * 85 + 7.5
        bnorm_y = (df_ball_sorted["canvas_y"].values - min_cy) / (max_cy - min_cy + 1e-5) * 85 + 7.5
        
        for i in range(len(bnorm_x) - 1):
            ball_interp_x.extend(np.linspace(bnorm_x[i], bnorm_x[i+1], N_STEPS, endpoint=False))
            ball_interp_y.extend(np.linspace(bnorm_y[i], bnorm_y[i+1], N_STEPS, endpoint=False))
        ball_interp_x.append(bnorm_x[-1])
        ball_interp_y.append(bnorm_y[-1])
        
        # Match lengths if slightly different
        if len(ball_interp_x) < total_frames:
            ball_interp_x += [ball_interp_x[-1]] * (total_frames - len(ball_interp_x))
            ball_interp_y += [ball_interp_y[-1]] * (total_frames - len(ball_interp_y))
        else:
            ball_interp_x = ball_interp_x[:total_frames]
            ball_interp_y = ball_interp_y[:total_frames]
            
    print(f"🎬 Komplett videó renderelése (22 Játékos + Labda, {total_frames} képkocka)...")
    
    def init():
        scatter_a.set_offsets(np.empty((0, 2)))
        scatter_b.set_offsets(np.empty((0, 2)))
        ball_glow.set_offsets(np.empty((0, 2)))
        ball_core.set_offsets(np.empty((0, 2)))
        ball_trail.set_data([], [])
        time_box.set_text("")
        return [scatter_a, scatter_b, ball_glow, ball_core, ball_trail, time_box] + list(player_labels.values())

    def animate(frame_idx):
        a_coords = []
        b_coords = []
        for p_name in unique_players:
            px = player_trajectories[p_name][0][frame_idx]
            py = player_trajectories[p_name][1][frame_idx]
            if p_name in team_a:
                a_coords.append([px, py])
            else:
                b_coords.append([px, py])
            player_labels[p_name].set_position((px, py + 1.8))
            
        scatter_a.set_offsets(a_coords if a_coords else np.empty((0, 2)))
        scatter_b.set_offsets(b_coords if b_coords else np.empty((0, 2)))
        
        # Ball animation
        if ball_interp_x:
            bx = ball_interp_x[frame_idx]
            by = ball_interp_y[frame_idx]
            ball_glow.set_offsets([[bx, by]])
            ball_core.set_offsets([[bx, by]])
            
            # Trail past 15 frames
            start_t = max(0, frame_idx - 15)
            ball_trail.set_data(ball_interp_x[start_t:frame_idx+1], ball_interp_y[start_t:frame_idx+1])
            
        current_sec = frame_idx / (N_STEPS * 1.0)
        time_box.set_text(f"⏱️ +{current_sec:04.1f}s | 22 Játékos + Élő Labda")
        return [scatter_a, scatter_b, ball_glow, ball_core, ball_trail, time_box] + list(player_labels.values())

    anim = animation.FuncAnimation(fig, animate, init_func=init, frames=total_frames, interval=50, blit=True)
    
    if not output_mp4:
        output_mp4 = os.path.join(DATA_OUTPUT, f"match_full_22players_and_ball_{int(time.time())}.mp4")
        
    writer = animation.FFMpegWriter(fps=fps, bitrate=3200)
    anim.save(output_mp4, writer=writer)
    plt.close(fig)
    print(f"🎉 Teljes videó elkészült: {output_mp4}")
    return output_mp4


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="22 Players + Ball Live Match Video Generator")
    parser.add_argument("--duration", type=int, default=30, help="Rögzítési idő mp-ben (alapértelmezett: 30)")
    parser.add_argument("--interval", type=float, default=1.0, help="Mintavételi gyakoriság (alapértelmezett: 1.0s)")
    parser.add_argument("--csv", type=str, default=None, help="Meglévő CSV renderelése")
    args = parser.parse_args()

    if args.csv:
        render_full_video(args.csv)
    else:
        csv_file = record_match_frame(duration=args.duration, interval=args.interval)
        render_full_video(csv_file)
