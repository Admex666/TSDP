import os
import sys
import time
import json
import pandas as pd
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

def capture_live_vlmt_tracking(
    match_id: int = 16939014,
    duration_seconds: int = 30,
    interval_seconds: float = 0.5,
    output_csv: str = None
):
    match_url = f"https://www.sofascore.com/hu/football/match/sabah-fk-fc-barcelona/rgbsDghc#id:{match_id}"
    if output_csv is None:
        output_csv = os.path.join(DATA_DIR, "processed", f"live_players_ball_tracking_{match_id}.csv")

    print(f"--- Indul a 22 játékos + labda tracking scraper (#{match_id}) ---")
    
    options = Options()
    # User-data-dir a sütik megőrzéséhez
    user_data = os.path.join(os.environ.get("LOCALAPPDATA", "C:\\temp"), "ChromeSeleniumTracking")
    options.add_argument(f"--user-data-dir={user_data}")
    options.add_argument("--disable-gpu")
    options.add_argument("--window-size=1920,1080")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option("useAutomationExtension", False)
    options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36")

    driver = webdriver.Chrome(options=options)
    
    try:
        print(f"Betöltés: {match_url}")
        driver.get(match_url)
        
        print("Várakozás az 1. szintű VLMT iframe-re ('sr-vlmt-state__iframe')...")
        # 1. szintű külső iframe (akamaized.net)
        wait = WebDriverWait(driver, 25)
        lvl1_iframe = wait.until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "iframe.sr-vlmt-state__iframe, iframe[title*='Virtualized']"))
        )
        print("✅ 1. szintű külső iframe megtalálva! Váltás a keretbe...")
        driver.switch_to.frame(lvl1_iframe)
        
        print("Várakozás a 2. szintű belső 3D iframe-re ('vlmt-3d-iframe')...")
        # 2. szintű belső iframe (vlmt-3d)
        lvl2_iframe = wait.until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "#vlmt-3d-iframe, iframe.vlmt-3d"))
        )
        print("✅ 2. szintű belső 3D iframe megtalálva! Váltás a 3D motorba...")
        driver.switch_to.frame(lvl2_iframe)

        # Ellenőrizzük a renderCanvas-t a 3D iframe-ben
        canvas = wait.until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "#renderCanvas, canvas"))
        )
        print("✅ renderCanvas (Babylon.js 3D pálya) sikeresen betöltődött!")

        # Kinyerő JS snippet a belső iframe-ben futtatva
        extract_js = """
        const snapshot = {
            timestamp: Date.now(),
            time_str: new Date().toLocaleTimeString(),
            ball: null,
            players: []
        };

        let scene = null;
        if (typeof BABYLON !== 'undefined' && BABYLON.Engine && BABYLON.Engine.Instances.length > 0) {
            scene = BABYLON.Engine.Instances[0].scenes[0];
        }

        if (scene) {
            const allNodes = [...scene.meshes, ...(scene.transformNodes || [])];
            for (const node of allNodes) {
                const name = (node.name || '').toLowerCase();
                if (name.includes('ball') && node.position) {
                    snapshot.ball = { x: node.position.x, y: node.position.y, z: node.position.z };
                }
                if ((name.includes('player') || name.includes('jersey') || name.includes('team')) && node.position) {
                    snapshot.players.push({
                        name: node.name,
                        team: name.includes('away') ? 'away' : (name.includes('home') ? 'home' : 'unknown'),
                        x: node.position.x,
                        y: node.position.y,
                        z: node.position.z
                    });
                }
            }
        }
        return snapshot;
        """

        records = []
        start_time = time.time()
        step = 0
        print(f"\n📡 Rögzítés indul: {duration_seconds} másodpercig ({interval_seconds} mp mintavételezés)...")

        while time.time() - start_time < duration_seconds:
            snap = driver.execute_script(extract_js)
            if snap:
                t_str = snap.get("time_str", "")
                ts = snap.get("timestamp", time.time())
                ball = snap.get("ball") or {}
                players = snap.get("players", [])

                if not players:
                    records.append({
                        "step": step,
                        "timestamp": ts,
                        "time_str": t_str,
                        "ball_x": ball.get("x"),
                        "ball_y": ball.get("y"),
                        "ball_z": ball.get("z"),
                        "player_name": None,
                        "team": None,
                        "player_x": None,
                        "player_y": None,
                        "player_z": None
                    })
                else:
                    for p in players:
                        records.append({
                            "step": step,
                            "timestamp": ts,
                            "time_str": t_str,
                            "ball_x": ball.get("x"),
                            "ball_y": ball.get("y"),
                            "ball_z": ball.get("z"),
                            "player_name": p.get("name"),
                            "team": p.get("team"),
                            "player_x": p.get("x"),
                            "player_y": p.get("y"),
                            "player_z": p.get("z")
                        })

                if step % 5 == 0:
                    print(f"[{t_str}] Step {step} | Labda: {'OK' if ball else 'N/A'} | Játékosok: {len(players)}")

            step += 1
            time.sleep(interval_seconds)

        df = pd.DataFrame(records)
        os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
        df.to_csv(output_csv, index=False)
        print(f"\n✅ SIKER! {len(df)} sor kimentve: {output_csv}")
        return df

    except Exception as e:
        print(f"Hiba a futtatás során: {e}")
    finally:
        driver.quit()

if __name__ == "__main__":
    match_id = 16939014
    capture_live_vlmt_tracking(match_id=match_id, duration_seconds=30, interval_seconds=0.5)
