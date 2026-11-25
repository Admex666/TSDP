import os
import sys
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mplsoccer import Pitch

# Path configs
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "data", "processed", "live_events_15534056.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
VIDEO_PATH = os.path.join(OUTPUT_DIR, "live_tracking_15534056.mp4")

# Load and clean data
df = pd.read_csv(CSV_PATH)
df_coords = df.dropna(subset=['x', 'y']).copy()

# Sort and filter duplicate consecutive coordinates
df_coords = df_coords.drop_duplicates(subset=['match_seconds', 'x', 'y'])
if df_coords.empty:
    print("No coordinate events to animate!")
    sys.exit(1)

# Ensure coordinates are scaled to mplsoccer Opta pitch (0-100 x, 0-100 y)
# In Opta: X is 0-100 (left to right), Y is 0-100 (top to bottom)
xs = df_coords['x'].values
ys = df_coords['y'].values
types = df_coords['type'].values
names = df_coords['name'].values
minutes = df_coords['match_minute'].fillna(25).values
seconds = df_coords['match_seconds'].fillna(1440).values
teams = df_coords['team'].fillna('away').values

# Interpolate frames to create smooth motion (60 fps / smooth interpolation)
# We have discrete keyframes, let's interpolate ~30 steps between each keyframe
INTERP_STEPS = 25
interp_x = []
interp_y = []
interp_info = []

for i in range(len(xs) - 1):
    x_seg = np.linspace(xs[i], xs[i+1], INTERP_STEPS, endpoint=False)
    y_seg = np.linspace(ys[i], ys[i+1], INTERP_STEPS, endpoint=False)
    for j in range(INTERP_STEPS):
        interp_x.append(x_seg[j])
        interp_y.append(y_seg[j])
        m = int(minutes[i])
        s = int(seconds[i] % 60)
        action_name = f"{names[i]} ({teams[i].upper()})"
        interp_info.append((m, s, action_name))

# Append final point
interp_x.append(xs[-1])
interp_y.append(ys[-1])
interp_info.append((int(minutes[-1]), int(seconds[-1] % 60), f"{names[-1]} ({teams[-1].upper()})"))

total_frames = len(interp_x)
print(f"Generating video with {total_frames} frames...")

# Setup dark aesthetic mplsoccer pitch
pitch = Pitch(
    pitch_type='opta',
    pitch_color='#0b0e14',
    line_color='#2d3748',
    linewidth=1.8,
    goal_type='box'
)

fig, ax = pitch.draw(figsize=(12, 7.5))
fig.set_facecolor('#0b0e14')

# Title / Header
title_text = ax.text(
    50, 105, "GERMANY vs NETHERLANDS - LIVE 3D BALL TRACKING",
    fontsize=16, fontweight='bold', color='#f7fafc',
    ha='center', va='bottom'
)

sub_text = ax.text(
    50, 101, "Reconstructed from SofaScore & Sportradar WebSocket Telemetry Stream",
    fontsize=10, color='#a0aec0',
    ha='center', va='bottom'
)

time_box = ax.text(
    5, -4, "",
    fontsize=12, fontweight='bold', color='#4fd1c5',
    ha='left', va='top'
)

event_box = ax.text(
    95, -4, "",
    fontsize=12, fontweight='bold', color='#f6ad55',
    ha='right', va='top'
)

# Plot elements
trail_line, = ax.plot([], [], color='#00f5d4', linewidth=2.5, alpha=0.7, linestyle='-')
ball_glow = ax.scatter([], [], s=260, color='#00f5d4', alpha=0.25)
ball_core = ax.scatter([], [], s=90, color='#ffffff', edgecolors='#00f5d4', linewidth=1.5, zorder=5)

def init():
    trail_line.set_data([], [])
    ball_glow.set_offsets(np.empty((0, 2)))
    ball_core.set_offsets(np.empty((0, 2)))
    time_box.set_text("")
    event_box.set_text("")
    return trail_line, ball_glow, ball_core, time_box, event_box

def animate(frame_idx):
    cur_x = interp_x[frame_idx]
    cur_y = interp_y[frame_idx]
    m, s, action = interp_info[frame_idx]
    
    # Trailing effect (past 35 steps)
    start_trail = max(0, frame_idx - 35)
    tx = interp_x[start_trail:frame_idx+1]
    ty = interp_y[start_trail:frame_idx+1]
    
    trail_line.set_data(tx, ty)
    ball_glow.set_offsets([[cur_x, cur_y]])
    ball_core.set_offsets([[cur_x, cur_y]])
    
    time_box.set_text(f"⏱️ Match Time: {m:02d}:{s:02d}")
    event_box.set_text(f"⚡ Event: {action}")
    
    return trail_line, ball_glow, ball_core, time_box, event_box

anim = animation.FuncAnimation(
    fig, animate, init_func=init,
    frames=total_frames, interval=40, blit=True
)

# Save as MP4 using ffmpeg writer
writer = animation.FFMpegWriter(fps=25, metadata=dict(artist='Antigravity'), bitrate=2500)
anim.save(VIDEO_PATH, writer=writer)
plt.close(fig)

print(f"Video successfully generated and saved to: {VIDEO_PATH}")
