import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mplsoccer import Pitch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLAYERS_CSV = os.path.join(BASE_DIR, "data", "processed", "live_players_15534056.csv")
BALL_CSV = os.path.join(BASE_DIR, "data", "processed", "live_events_15534056.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
VIDEO_PATH = os.path.join(OUTPUT_DIR, "live_22_players_tracking_15534056.mp4")

# Load player data
df_p = pd.read_csv(PLAYERS_CSV)
unique_times = sorted(df_p["time_offset"].unique())
unique_players = sorted(df_p["player_name"].unique())

print(f"Total time steps: {len(unique_times)}, Total unique players: {len(unique_players)}")

# Team assignments (Germany vs Netherlands)
GERMANY_PLAYERS = {
    'Marc-Andre ter Stegen', 'J. Kimmich', 'J. Tah', 'N. Schlotterbeck', 
    'N. Brown', 'A. Pavlovic', 'P. Treu', 'F. Wirtz', 'B. Gruda', 
    'D. Scherhant', 'K. Havertz'
}

# Determine pitch coordinate bounds and normalize properly to Opta (0-100 x, 0-100 y)
min_cx, max_cx = df_p["canvas_x"].min(), df_p["canvas_x"].max()
min_cy, max_cy = df_p["canvas_y"].min(), df_p["canvas_y"].max()

# Interpolate player positions for 25 FPS video
# 30 seconds * 25 FPS = ~750 frames
N_STEPS = 5  # between each 1-second sample
fps = 20

# Setup Pitch
pitch = Pitch(
    pitch_type='opta',
    pitch_color='#0f172a',
    line_color='#334155',
    linewidth=1.6,
    goal_type='box'
)

fig, ax = pitch.draw(figsize=(13, 8))
fig.set_facecolor('#0f172a')

# Title / Header
ax.text(
    50, 105, "GERMANY vs NETHERLANDS - 22 PLAYERS LIVE TRACKING",
    fontsize=16, fontweight='bold', color='#f8fafc',
    ha='center', va='bottom'
)

ax.text(
    50, 101, "Full 22-Player Field Kinematics & Spatial Formation | Sportradar 2D/3D Engine",
    fontsize=10, color='#94a3b8',
    ha='center', va='bottom'
)

time_box = ax.text(
    5, -4, "",
    fontsize=12, fontweight='bold', color='#38bdf8',
    ha='left', va='top'
)

legend_ger = ax.text(
    80, -4, "● Germany (White)",
    fontsize=11, fontweight='bold', color='#f1f5f9',
    ha='left', va='top'
)
legend_ned = ax.text(
    95, -4, "● Netherlands (Orange)",
    fontsize=11, fontweight='bold', color='#fb923c',
    ha='left', va='top'
)

# Scatter collections for players
scatter_ger = ax.scatter([], [], s=140, color='#f8fafc', edgecolors='#0f172a', linewidth=1.5, zorder=5)
scatter_ned = ax.scatter([], [], s=140, color='#ea580c', edgecolors='#ffffff', linewidth=1.5, zorder=5)

# Text labels for players
player_labels = {}
for p_name in unique_players:
    color = '#cbd5e1' if p_name in GERMANY_PLAYERS else '#fed7aa'
    short_name = p_name.split()[-1]
    t = ax.text(0, 0, short_name, fontsize=8, fontweight='bold', color=color, ha='center', va='bottom', zorder=6)
    player_labels[p_name] = t

# Prepare interpolated matrix per player
player_trajectories = {}
for p_name in unique_players:
    sub = df_p[df_p["player_name"] == p_name].sort_values("time_offset")
    # map canvas_x/y to Opta pitch 0-100
    # X ranges from ~80 to ~290 on canvas
    # Y ranges from ~50 to ~150 on canvas
    norm_x = (sub["canvas_x"].values - min_cx) / (max_cx - min_cx + 1e-5) * 85 + 7.5
    norm_y = (sub["canvas_y"].values - min_cy) / (max_cy - min_cy + 1e-5) * 85 + 7.5
    
    # Smooth interpolate
    interp_x = []
    interp_y = []
    for i in range(len(norm_x) - 1):
        interp_x.extend(np.linspace(norm_x[i], norm_x[i+1], N_STEPS, endpoint=False))
        interp_y.extend(np.linspace(norm_y[i], norm_y[i+1], N_STEPS, endpoint=False))
    interp_x.append(norm_x[-1])
    interp_y.append(norm_y[-1])
    player_trajectories[p_name] = (interp_x, interp_y)

total_anim_frames = len(list(player_trajectories.values())[0][0])
print(f"Total video animation frames: {total_anim_frames}")

def init():
    scatter_ger.set_offsets(np.empty((0, 2)))
    scatter_ned.set_offsets(np.empty((0, 2)))
    time_box.set_text("")
    return [scatter_ger, scatter_ned, time_box] + list(player_labels.values())

def animate(frame_idx):
    ger_coords = []
    ned_coords = []
    
    for p_name in unique_players:
        px = player_trajectories[p_name][0][frame_idx]
        py = player_trajectories[p_name][1][frame_idx]
        
        if p_name in GERMANY_PLAYERS:
            ger_coords.append([px, py])
        else:
            ned_coords.append([px, py])
            
        t = player_labels[p_name]
        t.set_position((px, py + 1.8))
        
    scatter_ger.set_offsets(ger_coords if ger_coords else np.empty((0, 2)))
    scatter_ned.set_offsets(ned_coords if ned_coords else np.empty((0, 2)))
    
    current_sec = frame_idx / (N_STEPS * 1.0)
    time_box.set_text(f"⏱️ Live Tracking Elapsed: +{current_sec:04.1f}s | 22 Players Active")
    
    return [scatter_ger, scatter_ned, time_box] + list(player_labels.values())

anim = animation.FuncAnimation(
    fig, animate, init_func=init,
    frames=total_anim_frames, interval=50, blit=True
)

writer = animation.FFMpegWriter(fps=fps, bitrate=3000)
anim.save(VIDEO_PATH, writer=writer)
plt.close(fig)

print(f"22-Player video successfully saved to: {VIDEO_PATH}")
