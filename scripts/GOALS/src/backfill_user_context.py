"""Backfill match timestamps (created_at) and user career stats from /api/game-sessions
into data/goals_analytics.db without re-scraping match pages.
"""

from __future__ import annotations

import json
import sqlite3
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "goals_analytics.db"


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8", "ignore"))


def main():
    conn = sqlite3.connect(DB_PATH)

    # Ensure created_at column exists on matches
    cols = [r[1] for r in conn.execute("PRAGMA table_info(matches)").fetchall()]
    if "created_at" not in cols:
        conn.execute("ALTER TABLE matches ADD COLUMN created_at INTEGER")

    conn.executescript("""
    CREATE TABLE IF NOT EXISTS user_stats (
        user_id TEXT PRIMARY KEY,
        username TEXT,
        matches_played INTEGER,
        wins INTEGER,
        losses INTEGER,
        goals_scored INTEGER,
        skill_rating INTEGER,
        avg_ovr_rating INTEGER,
        rank INTEGER,
        scraped_at TEXT
    );

    CREATE TABLE IF NOT EXISTS user_match_history (
        user_id TEXT,
        match_id TEXT,
        created_at INTEGER,
        is_win INTEGER,
        PRIMARY KEY (user_id, match_id)
    );
    """)

    users = [
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT user_id FROM team_match_stats WHERE user_id IS NOT NULL"
        ).fetchall()
    ]
    print(f"Found {len(users)} unique users in DB", flush=True)

    for i, uid in enumerate(users, 1):
        page = 1
        while page <= 5:
            try:
                data = fetch_json(
                    f"https://playgoals.com/api/game-sessions?userId={uid}&page={page}&pageSize=20"
                )
            except Exception as e:
                print(f"[{i}/{len(users)}] Error for {uid} p{page}: {e}", flush=True)
                break

            # Save user_stats & username on page 1
            if page == 1:
                u_info = data.get("users", {}).get(uid, {})
                username = u_info.get("goals_username")
                for st in data.get("userStats", []):
                    s = st.get("stats", {})
                    if s.get("user_id") == uid and s.get("game_mode") == "GAME_MODE_RANKED":
                        conn.execute("""
                            INSERT OR REPLACE INTO user_stats
                            (user_id, username, matches_played, wins, losses, goals_scored,
                             skill_rating, avg_ovr_rating, rank, scraped_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """, (
                            uid, username, s.get("matches_played"), s.get("wins"),
                            s.get("losses"), s.get("goals_scored"), s.get("skill_rating"),
                            s.get("avg_ovr_rating"), s.get("rank"),
                            datetime.now(timezone.utc).isoformat()
                        ))
                        break

            sessions = data.get("sessions", [])
            if not sessions:
                break

            for sess in sessions:
                gs = sess.get("game_session") or sess
                mid = gs.get("id")
                created_sec = gs.get("metadata", {}).get("created_at", {}).get("seconds")
                if mid and created_sec:
                    conn.execute(
                        "UPDATE matches SET created_at = COALESCE(created_at, ?) WHERE match_id = ?",
                        (int(created_sec), mid),
                    )
                # Record user's match history for pre-match experience calculation
                one_v_one = (gs.get("lobby_state") or {}).get("one_vs_one") or {}
                h = one_v_one.get("home") or {}
                a = one_v_one.get("away") or {}
                h_uid, a_uid = h.get("user_id"), a.get("user_id")
                h_sc, a_sc = h.get("score") or 0, a.get("score") or 0
                if mid and created_sec and uid in (h_uid, a_uid):
                    is_w = 1 if ((uid == h_uid and h_sc > a_sc) or (uid == a_uid and a_sc > h_sc)) else 0
                    conn.execute("""
                        INSERT OR REPLACE INTO user_match_history (user_id, match_id, created_at, is_win)
                        VALUES (?, ?, ?, ?)
                    """, (uid, mid, int(created_sec), is_w))

            if not data.get("hasNext"):
                break
            page += 1

        if i % 10 == 0 or i == len(users):
            conn.commit()
            print(f"[{i}/{len(users)}] Backfilled user context", flush=True)

    m_with_ts = conn.execute("SELECT COUNT(*) FROM matches WHERE created_at IS NOT NULL").fetchone()[0]
    u_cnt = conn.execute("SELECT COUNT(*) FROM user_stats").fetchone()[0]
    h_cnt = conn.execute("SELECT COUNT(*) FROM user_match_history").fetchone()[0]
    print(f"Done! matches with created_at: {m_with_ts}, user_stats: {u_cnt}, user_match_history: {h_cnt}")
    conn.close()


if __name__ == "__main__":
    main()
