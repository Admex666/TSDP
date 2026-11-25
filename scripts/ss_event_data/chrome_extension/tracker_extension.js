console.log("=== SofaScore 3D Tracking Extension Betöltve az iframe-ben ===");

// Létrehozunk egy lebegő gombot a 3D pálya sarkában
function createRecordButton() {
    if (document.getElementById("btn-track-record")) return;

    const btn = document.createElement("button");
    btn.id = "btn-track-record";
    btn.innerText = "🔴 3D Tracking Rögzítése (30s)";
    btn.style.position = "fixed";
    btn.style.bottom = "20px";
    btn.style.right = "20px";
    btn.style.zIndex = "999999";
    btn.style.padding = "12px 18px";
    btn.style.backgroundColor = "#ef4444";
    btn.style.color = "#ffffff";
    btn.style.border = "2px solid #ffffff";
    btn.style.borderRadius = "8px";
    btn.style.fontSize = "14px";
    btn.style.fontWeight = "bold";
    btn.style.cursor = "pointer";
    btn.style.boxShadow = "0 4px 12px rgba(0,0,0,0.5)";

    btn.onclick = () => {
        startRecording(btn);
    };

    document.body.appendChild(btn);
}

function startRecording(btn) {
    btn.innerText = "⏳ Rögzítés folyamatban (30 mp)...";
    btn.style.backgroundColor = "#f59e0b";
    btn.disabled = true;

    // Megkeressük a Babylon scene-t
    let scene = null;
    if (window.BABYLON && window.BABYLON.Engine && window.BABYLON.Engine.Instances.length > 0) {
        scene = window.BABYLON.Engine.Instances[0].scenes[0];
    }

    const records = [];
    let frame = 0;
    const maxFrames = 60; // 60 * 500ms = 30 mp

    const interval = setInterval(() => {
        const timestamp = Date.now();
        const timeStr = new Date().toLocaleTimeString();
        let ball = null;
        const players = [];

        if (scene) {
            const allNodes = [...scene.meshes, ...(scene.transformNodes || [])];
            for (const n of allNodes) {
                const name = (n.name || '').toLowerCase();
                if (name.includes('ball') && n.position) {
                    ball = { x: n.position.x, y: n.position.y, z: n.position.z };
                }
                if ((name.includes('player') || name.includes('jersey') || name.includes('team')) && n.position) {
                    players.push({
                        name: n.name,
                        team: name.includes('away') ? 'away' : (name.includes('home') ? 'home' : 'unknown'),
                        x: n.position.x,
                        y: n.position.y,
                        z: n.position.z
                    });
                }
            }
        }

        records.push({ frame, timestamp, timeStr, ball, players });
        frame++;
        btn.innerText = `⏳ Rögzítés: ${Math.round((frame/maxFrames)*100)}% (${players.length} játékos)`;

        if (frame >= maxFrames) {
            clearInterval(interval);
            btn.innerText = "💾 Mentés folyamatban...";
            downloadCSV(records);
            btn.innerText = "✅ Letöltve! Újraindítás";
            btn.style.backgroundColor = "#10b981";
            btn.disabled = false;
        }
    }, 500);
}

function downloadCSV(data) {
    let csv = "frame,timestamp,time_str,ball_x,ball_y,ball_z,player_name,team,player_x,player_y,player_z\n";
    data.forEach(d => {
        const bx = d.ball ? d.ball.x.toFixed(2) : "";
        const by = d.ball ? d.ball.y.toFixed(2) : "";
        const bz = d.ball ? d.ball.z.toFixed(2) : "";
        if (!d.players || d.players.length === 0) {
            csv += `${d.frame},${d.timestamp},${d.timeStr},${bx},${by},${bz},,,,, \n`;
        } else {
            d.players.forEach(p => {
                csv += `${d.frame},${d.timestamp},${d.timeStr},${bx},${by},${bz},"${p.name}","${p.team}",${p.x.toFixed(2)},${p.y.toFixed(2)},${p.z.toFixed(2)}\n`;
            });
        }
    });

    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'live_players_ball_tracking_16939014.csv';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
}

// Folyamatosan figyeljük, mikor jelenik meg a 3D pálya
setInterval(createRecordButton, 2000);
