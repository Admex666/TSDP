import asyncio
import json
import re
import sqlite3
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from playwright.async_api import async_playwright

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "goals_analytics.db"

def init_db(conn: sqlite3.Connection):
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS matches (
        match_id TEXT PRIMARY KEY,
        home_user_id TEXT,
        away_user_id TEXT,
        home_score INTEGER,
        away_score INTEGER,
        match_result TEXT,
        home_formation TEXT,
        away_formation TEXT,
        home_defensive_depth INTEGER,
        away_defensive_depth INTEGER,
        home_build_up TEXT,
        away_build_up TEXT,
        scraped_at TEXT
    );

    CREATE TABLE IF NOT EXISTS team_match_stats (
        match_id TEXT,
        side TEXT, -- 'home' or 'away'
        user_id TEXT,
        score INTEGER,
        is_win INTEGER, -- 1=win, 0=draw/loss
        goal_diff INTEGER,
        possession_pct REAL,
        xg REAL,
        xt_pass REAL,
        xt_carry REAL,
        ppda REAL,
        passes_attempted INTEGER,
        passes_completed INTEGER,
        pass_completion_pct REAL,
        progressive_passes_completed INTEGER,
        shots_total INTEGER,
        shots_on_target INTEGER,
        shots_inside_box INTEGER,
        tackles_successful INTEGER,
        interceptions INTEGER,
        counterpress_recoveries INTEGER,
        avg_recovery_time_seconds REAL,
        raw_metrics_json TEXT,
        PRIMARY KEY (match_id, side)
    );

    CREATE TABLE IF NOT EXISTS match_events (
        match_id TEXT,
        event_idx INTEGER,
        event_type TEXT,
        action_type TEXT,
        match_state TEXT,
        segment TEXT,
        game_clock REAL,
        team TEXT,
        user_id TEXT,
        source_character_id TEXT,
        target_character_id TEXT,
        outcome TEXT,
        x REAL,
        y REAL,
        extra_json TEXT,
        PRIMARY KEY (match_id, event_idx)
    );

    CREATE TABLE IF NOT EXISTS match_lineups (
        match_id TEXT,
        side TEXT, -- 'home' or 'away'
        slot_idx INTEGER,
        is_starter INTEGER, -- 1=starter, 0=sub
        character_id TEXT,
        player_name TEXT,
        position TEXT,
        ovr INTEGER,
        rating REAL,
        age INTEGER,
        PRIMARY KEY (match_id, side, is_starter, slot_idx)
    );

    CREATE TABLE IF NOT EXISTS players (
        character_id TEXT PRIMARY KEY,
        player_name TEXT,
        ovr INTEGER,
        rarity TEXT,
        height_cm INTEGER,
        weight_kg INTEGER,
        nationality TEXT,
        issued_date TEXT,
        pac INTEGER,
        sho INTEGER,
        pas INTEGER,
        dri INTEGER,
        def INTEGER,
        phy INTEGER,
        scraped_at TEXT
    );
    """)
    conn.commit()

def fetch_html(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read().decode("utf-8", "ignore")

def extract_next_f_text(html: str) -> str:
    chunks = re.findall(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)', html, re.DOTALL)
    decoded = []
    for c in chunks:
        try:
            decoded.append(json.loads(f'"{c}"'))
        except Exception:
            decoded.append(c)
    return "".join(decoded)

def extract_json_at(text: str, key: str):
    idx = text.find(f'"{key}":')
    if idx == -1:
        return None
    start = idx + len(f'"{key}":')
    while start < len(text) and text[start] in " \t\r\n":
        start += 1
    if start >= len(text) or text[start] not in "{[":
        return None
    open_ch = text[start]
    close_ch = "}" if open_ch == "{" else "]"
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i+1])
                    except Exception:
                        return None
    return None

async def fetch_lineups_with_page(page, match_id: str):
    url = f"https://playgoals.com/en/match-stat/{match_id}"
    await page.goto(url, wait_until="networkidle", timeout=30000)
    tab = page.get_by_text("Line-ups", exact=False).first
    formations, depths, build_ups, lineups = [], [], [], []
    if await tab.count() > 0:
        await tab.click()
        await page.wait_for_timeout(900)
        txt = await page.inner_text("body")
        html_dom = await page.content()
        formations = re.findall(r"\b[345]-[12345]-[12345](?:-[123])?\b", txt)
        depths = [int(d) for d in re.findall(r"Defensive depth:\s*(\d+)", txt)]
        build_ups = re.findall(r"Build up:\s*(\w+)", txt)

        # Extract character_id and player_name in DOM order from character portrait <img> tags
        char_imgs = re.findall(
            r'/character/prod/([a-f0-9-]{36})[^"]*"[^>]*alt="([^"]*)"',
            html_dom
        )
        char_idx = 0

        # Parse HOME and AWAY sections for starters & subs
        for side in ("HOME", "AWAY"):
            m_side = re.search(rf"\b{side}\b(.*?)(?:\bAWAY\b|NO EXCUSES|$)", txt, re.DOTALL)
            if not m_side:
                continue
            block = m_side.group(1)
            parts = block.split("SUBSTITUTES")
            starters_txt = parts[0]
            subs_txt = parts[1] if len(parts) > 1 else ""

            # Starters: rating (float), ovr (int), pos (2-3 uppercase)
            starter_matches = re.findall(r"(\d+\.\d+)\s+(\d+)\s+([A-Z]{2,3})\b", starters_txt)
            for idx, (rat, ovr, pos) in enumerate(starter_matches):
                cid, cname = char_imgs[char_idx] if char_idx < len(char_imgs) else (None, None)
                char_idx += 1
                lineups.append((side.lower(), idx, 1, cid, cname, pos, int(ovr), float(rat), None))

            # Subs: ovr (int), pos (2-3 uppercase), age (int)
            sub_matches = re.findall(r"(\d+)\s+([A-Z]{2,3})\s+(\d+)\b", subs_txt)
            for idx, (ovr, pos, age) in enumerate(sub_matches):
                cid, cname = char_imgs[char_idx] if char_idx < len(char_imgs) else (None, None)
                char_idx += 1
                lineups.append((side.lower(), idx, 0, cid, cname, pos, int(ovr), None, int(age)))
    return (
        formations[0] if len(formations) > 0 else None,
        formations[1] if len(formations) > 1 else None,
        depths[0] if len(depths) > 0 else None,
        depths[1] if len(depths) > 0 else None,
        build_ups[0] if len(build_ups) > 0 else None,
        build_ups[1] if len(build_ups) > 1 else None,
        lineups,
    )

async def fetch_lineups_playwright(match_id: str):
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()
        res = await fetch_lineups_with_page(page, match_id)
        await browser.close()
    return res

def fetch_user_match_ids(user_id: str, page: int = 1, page_size: int = 10) -> list[str]:
    url = f"https://playgoals.com/api/game-sessions?userId={user_id}&page={page}&pageSize={page_size}"
    raw = fetch_html(url)
    data = json.loads(raw)
    sessions = data if isinstance(data, list) else data.get("data") or data.get("sessions") or data.get("items") or []
    ids = []
    for s in sessions:
        gs = s.get("game_session") or s
        mid = gs.get("id") or gs.get("match_id") or gs.get("game_session_id")
        if mid:
            ids.append(mid)
    return ids

def ingest_player(conn: sqlite3.Connection, character_id: str, player_name: str):
    if not character_id or not player_name:
        return
    exists = conn.execute("SELECT 1 FROM players WHERE character_id = ?", (character_id,)).fetchone()
    if exists:
        return
    slug = re.sub(r"[^a-zA-Z0-9-]+", "-", player_name.strip()).strip("-")
    url = f"https://playgoals.com/en/player/{character_id}/{slug}"
    try:
        html = fetch_html(url)
    except Exception:
        return

    m_title = re.search(r'<meta property="og:title" content="([^"]+)"', html)
    m_desc = re.search(r'<meta property="og:description" content="([^"]+)"', html, re.DOTALL)
    title_str = m_title.group(1) if m_title else ""
    desc_str = m_desc.group(1) if m_desc else ""

    m_ovr = re.search(r"OVR\s+(\d+)\s*-\s*([A-Z]+)", title_str)
    ovr = int(m_ovr.group(1)) if m_ovr else None
    rarity = m_ovr.group(2) if m_ovr else None

    m_hw = re.search(r"(\d+)\s*Cm\.\s*(\d+)\s*Kg\.", desc_str)
    height_cm = int(m_hw.group(1)) if m_hw else None
    weight_kg = int(m_hw.group(2)) if m_hw else None

    m_nat = re.search(r"Nationality:\s*([A-Z]+)\.", desc_str)
    nationality = m_nat.group(1) if m_nat else None

    m_iss = re.search(r"Issued:\s*([^\n]+)", desc_str)
    issued_date = m_iss.group(1).strip() if m_iss else None

    m_stats = re.search(
        r"(\d+)\s*PAC\s*\|\s*(\d+)\s*SHO\s*\|\s*(\d+)\s*PAS\s*\|\s*(\d+)\s*DRI\s*\|\s*(\d+)\s*DEF\s*\|\s*(\d+)\s*PHY",
        desc_str,
    )
    pac, sho, pas, dri, deff, phy = (int(x) for x in m_stats.groups()) if m_stats else (None,)*6

    conn.execute("""
        INSERT OR REPLACE INTO players
        (character_id, player_name, ovr, rarity, height_cm, weight_kg, nationality, issued_date,
         pac, sho, pas, dri, def, phy, scraped_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        character_id, player_name, ovr, rarity, height_cm, weight_kg, nationality, issued_date,
        pac, sho, pas, dri, deff, phy, datetime.now(timezone.utc).isoformat()
    ))

def ingest_match(conn: sqlite3.Connection, match_id: str, fetch_lineups: bool = True, fetch_players: bool = True, lineup_tuple=None):
    url = f"https://playgoals.com/en/match-stat/{match_id}"
    html = fetch_html(url)
    data = extract_next_f_text(html)

    home_team = extract_json_at(data, "home_team") or {}
    away_team = extract_json_at(data, "away_team") or {}
    team_metrics = extract_json_at(data, "teamMetrics") or {}
    match_events = extract_json_at(data, "match_events") or []

    m_res = re.search(r'"match_result":"([^"]+)"', data)
    match_result = m_res.group(1) if m_res else None

    if lineup_tuple is not None:
        h_form, a_form, h_depth, a_depth, h_buildup, a_buildup, lineups = lineup_tuple
    elif fetch_lineups:
        h_form, a_form, h_depth, a_depth, h_buildup, a_buildup, lineups = asyncio.run(fetch_lineups_playwright(match_id))
    else:
        h_form, a_form, h_depth, a_depth, h_buildup, a_buildup, lineups = (None, None, None, None, None, None, [])

    h_score = home_team.get("score") or 0
    a_score = away_team.get("score") or 0

    conn.execute("""
        INSERT OR REPLACE INTO matches
        (match_id, home_user_id, away_user_id, home_score, away_score, match_result,
         home_formation, away_formation, home_defensive_depth, away_defensive_depth,
         home_build_up, away_build_up, scraped_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        match_id, home_team.get("user_id"), away_team.get("user_id"),
        h_score, a_score, match_result,
        h_form, a_form, h_depth, a_depth, h_buildup, a_buildup,
        datetime.now(timezone.utc).isoformat()
    ))

    for side, slot_idx, is_starter, cid, cname, pos, ovr, rat, age in lineups:
        conn.execute("""
            INSERT OR REPLACE INTO match_lineups
            (match_id, side, slot_idx, is_starter, character_id, player_name, position, ovr, rating, age)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (match_id, side, slot_idx, is_starter, cid, cname, pos, ovr, rat, age))
        if fetch_players and cid and cname:
            ingest_player(conn, cid, cname)

    for side, team_info in [("home", home_team), ("away", away_team)]:
        tm = team_metrics.get(side, {})
        score = team_info.get("score") or 0
        opp_score = (a_score if side == "home" else h_score) or 0
        is_win = 1 if score > opp_score else 0
        goal_diff = score - opp_score

        shooting = tm.get("shooting", {})
        passing = tm.get("passing", {})
        defending = tm.get("defending", {})
        threat = tm.get("threat", {})
        territory = tm.get("territory", {})
        transition = tm.get("transition", {})

        conn.execute("""
            INSERT OR REPLACE INTO team_match_stats
            (match_id, side, user_id, score, is_win, goal_diff, possession_pct,
             xg, xt_pass, xt_carry, ppda, passes_attempted, passes_completed,
             pass_completion_pct, progressive_passes_completed, shots_total,
             shots_on_target, shots_inside_box, tackles_successful, interceptions,
             counterpress_recoveries, avg_recovery_time_seconds, raw_metrics_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            match_id, side, team_info.get("user_id"), score, is_win, goal_diff,
            tm.get("possession", {}).get("pct"),
            shooting.get("xg"),
            threat.get("expected_threat_pass") or threat.get("xtPass"),
            threat.get("expected_threat_carrying") or threat.get("xtCarry"),
            defending.get("ppda") or territory.get("ppda"),
            passing.get("passes_attempted"),
            passing.get("passes_completed"),
            passing.get("pass_completion_pct"),
            passing.get("progressive_passes_completed"),
            shooting.get("shots_total"),
            shooting.get("shots_on_target"),
            shooting.get("shots_inside_box"),
            defending.get("tackles_successful"),
            defending.get("interceptions"),
            transition.get("counterpress_recoveries"),
            transition.get("avg_recovery_time_seconds"),
            json.dumps(tm, ensure_ascii=False)
        ))

    for idx, ev in enumerate(match_events):
        ev_type = None
        payload = {}
        for k, v in ev.items():
            if v is not None:
                ev_type = k
                payload = v if isinstance(v, dict) else {"value": v}
                break
        loc = payload.get("scoring_attempt_location") or payload.get("location") or {}
        source_char = (
            payload.get("character_id")
            or payload.get("passer_character_id")
            or payload.get("tackler_character_id")
            or payload.get("tackling_character")
            or payload.get("tackling_character_id")
            or payload.get("shooter_character_id")
        )
        target_char = (
            payload.get("receiver_character_id")
            or payload.get("target_character_id")
            or payload.get("tackled_character_id")
            or payload.get("tackled_character")
        )
        outcome = (
            payload.get("outcome")
            or payload.get("pass_outcome")
            or payload.get("tackling_outcome")
            or payload.get("tackle_outcome")
            or payload.get("card_type")
            or payload.get("scoring_attempt_variation")
            or ("GOAL" if ev_type == "goal_scored" else None)
        )
        action_type = (
            payload.get("pass_type")
            or payload.get("tackle_type")
            or payload.get("scoring_attempt_type")
            or payload.get("foul_type")
        )
        match_state = payload.get("match_state")
        segment = payload.get("segment")
        # Remove keys already stored in dedicated columns to avoid duplication
        extracted_keys = {
            "game_clock", "team", "user_id",
            "character_id", "passer_character_id", "tackler_character_id", "tackling_character", "tackling_character_id", "shooter_character_id",
            "receiver_character_id", "target_character_id", "tackled_character_id", "tackled_character",
            "outcome", "pass_outcome", "tackling_outcome", "tackle_outcome", "card_type", "scoring_attempt_variation",
            "pass_type", "tackle_type", "scoring_attempt_type", "foul_type",
            "match_state", "segment",
            "scoring_attempt_location", "location"
        }
        extra_payload = {k: v for k, v in payload.items() if k not in extracted_keys and v is not None}
        extra_str = json.dumps(extra_payload, ensure_ascii=False) if extra_payload else None

        conn.execute("""
            INSERT OR REPLACE INTO match_events
            (match_id, event_idx, event_type, action_type, match_state, segment,
             game_clock, team, user_id, source_character_id, target_character_id,
             outcome, x, y, extra_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            match_id, idx, ev_type, action_type, match_state, segment,
            payload.get("game_clock"), payload.get("team"), payload.get("user_id"),
            source_char, target_char, outcome,
            loc.get("x"), loc.get("y"), extra_str
        ))

    conn.commit()
    print(f"Ingested match {match_id}: {h_score}-{a_score} | {h_form} (depth {h_depth}) vs {a_form} (depth {a_depth}) | {len(match_events)} events")

async def collect_matches(target_count: int = 100, seed_user_id: str = "c2f22bf2-6dcb-4ac5-b9cc-b7cd2594ab21"):
    conn = sqlite3.connect(DB_PATH)
    init_db(conn)

    existing = {r[0] for r in conn.execute("SELECT match_id FROM matches").fetchall()}
    user_queue = [seed_user_id]
    seen_users = set()
    match_queue = []
    seen_matches = set(existing)

    # Gather up to target_count match IDs via BFS over user_ids
    while (len(existing) + len(match_queue)) < target_count and user_queue:
        uid = user_queue.pop(0)
        if uid in seen_users:
            continue
        seen_users.add(uid)
        page = 1
        while (len(existing) + len(match_queue)) < target_count and page <= 10:
            try:
                url = f"https://playgoals.com/api/game-sessions?userId={uid}&page={page}&pageSize=20"
                data = json.loads(fetch_html(url))
            except Exception as e:
                print(f"API error for {uid} page {page}: {e}", flush=True)
                break
            sessions = data.get("sessions", [])
            if not sessions:
                break
            for s in sessions:
                gs = s.get("game_session") or s
                mid = gs.get("id")
                if mid and mid not in seen_matches:
                    seen_matches.add(mid)
                    match_queue.append(mid)
                # Enqueue opponent user_ids for BFS if needed
                one_v_one = gs.get("lobby_state", {}).get("one_vs_one", {})
                for side in ("home", "away"):
                    opp_uid = one_v_one.get(side, {}).get("user_id")
                    if opp_uid and opp_uid not in seen_users:
                        user_queue.append(opp_uid)
            if not data.get("hasNext"):
                break
            page += 1

    to_scrape = match_queue[:max(0, target_count - len(existing))]
    print(f"Already in DB: {len(existing)} | Queued to scrape: {len(to_scrape)}", flush=True)

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        pw_page = await browser.new_page()
        for i, mid in enumerate(to_scrape, 1):
            try:
                lineup_tuple = await fetch_lineups_with_page(pw_page, mid)
                ingest_match(conn, mid, fetch_lineups=True, fetch_players=True, lineup_tuple=lineup_tuple)
                print(f"[{i}/{len(to_scrape)}] Done {mid}", flush=True)
            except Exception as e:
                print(f"[{i}/{len(to_scrape)}] Error {mid}: {e}", flush=True)
        await browser.close()

    counts = {
        tbl: conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        for tbl in ("matches", "team_match_stats", "match_events", "match_lineups", "players")
    }
    print("Final DB row counts:", counts, flush=True)
    conn.close()

if __name__ == "__main__":
    asyncio.run(collect_matches(target_count=100))
