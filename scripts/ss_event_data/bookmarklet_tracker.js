javascript:(function(){
    console.log("=== 3D VLMT TRACKER RECORDER INDUL ===");
    
    // Keressük a 3D canvast és babylon engine-t a jelenlegi ablakban és az összes iframe-ben
    function findBabylonScene(w) {
        try {
            if (w.BABYLON && w.BABYLON.Engine && w.BABYLON.Engine.Instances.length > 0) {
                return w.BABYLON.Engine.Instances[0].scenes[0];
            }
        } catch(e) {}
        if (w.frames && w.frames.length > 0) {
            for (let i = 0; i < w.frames.length; i++) {
                try {
                    const s = findBabylonScene(w.frames[i]);
                    if (s) return s;
                } catch(e) {}
            }
        }
        return null;
    }

    const scene = findBabylonScene(window);
    if (!scene) {
        alert("A 3D pálya (Babylon.js) még nem töltődött be teljesen, vagy még a loading képernyő fut. Várj pár másodpercet és próbáld újra!");
        return;
    }

    alert("✅ 3D pálya megtalálva! A rögzítés elindult a háttérben (30 másodpercig). Utána a böngésző automatikusan letölti a CSV fájlt!");

    const records = [];
    let frame = 0;
    const maxFrames = 60; // 60 * 500ms = 30 mp

    const interval = setInterval(() => {
        const timestamp = Date.now();
        const timeStr = new Date().toLocaleTimeString();
        let ball = null;
        const players = [];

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

        records.push({ frame, timestamp, timeStr, ball, players });
        frame++;

        if (frame >= maxFrames) {
            clearInterval(interval);
            downloadCSV(records);
        }
    }, 500);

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
        alert("✅ A CSV letöltése befejeződött!");
    }
})();
