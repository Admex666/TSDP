# Darts Betting & Analytics – Projekt Handover

> **Cél:** Körönkénti (3-nyilas) `DartConnect` adatokra épülő valószínűségi darts-modell (leg/szett szimuláció + kontextuális kalibráció), valamint `OddsPortal` historikus closing odds alapú backtest és value-betting pipeline létrehozása.

---

## 1. Miért erős irány a Darts?

- **Alacsonyabb zaj, tisztább matematika:** Nincs 22 játékos közötti kémia, nincs bírói tévedés/les/piros lap, és az alapegység (egy leg megnyerése) szigorúan modellezhető a két játékos dobáseloszlásából.
- **Körönkénti (visit-by-visit) adat előnye:** A sima meccsátlag (`3-dart average / PPR`) elfedi a konzisztenciát. A körönkénti adatokból kinyerhető:
  - A játékos teljes **ponteloszlása és szórása** (`180`, `140+`, `100+`, `60`, alacsony körök, `BUST`).
  - **Kiszálló-hatékonyság** (külön alacsony vs. 100+ kiszállók, és hányadik nyílra zárta le a leget: `DO (1|2|3)`).
  - **Kezdés vs. fogadás (`With Throw` vs. `Against Throw`):** saját kezdés tartásának valószínűsége (`p_hold`).
  - **Nyomás alatti teljesítmény** (döntő leg, ellenfél kiszállóközelben).
- **Másodlagos piacok előnye:** Ha a leg-szintű modell pontos, egyszerre ad valószínűséget a **Meccsgyőztesre (`1 / 2`)**, a **Hendikepre (`-1.5`, `-2.5`)**, az **Összes legre (`Over/Under`)** és a **180-ak számára** — ahol a bukmékerek gyakran kevésbé élesek, mint a fő győztes piacon.

---

## 2. Adatforrás 1: DartConnect (`tv.dartconnect.com` & `recap.dartconnect.com`)

### Technikai verdikt: **100% tiszta HTTP JSON (NEM kell Playwright / böngésző)**
Mind a `tv.dartconnect.com`, mind a `recap.dartconnect.com` Laravel + Inertia.js alapú alkalmazás Cloudflare mögött, amely **autentikáció és CAPTCHA nélkül** visszaadja a teljes strukturált JSON-t.

### Felfedezési (Discovery) végpontok (`tv.dartconnect.com`)
1. **XSRF token lekérése:**
   - `GET https://tv.dartconnect.com/events/{category}` → eltárolja a `XSRF-TOKEN` sütit.
   - Ellenőrzött érvényes kategóriák (`200 OK`): `pdc`, `wdf`, `wsdt`, `dartconnect`.
2. **Versenyek listázása és számossága:**
   - `POST https://tv.dartconnect.com/api/events/{category}/archive/count` (fejlécben `X-XSRF-TOKEN`) → visszaadja az évenkénti versenyszámokat (`{years, count, year}`).
   - `POST https://tv.dartconnect.com/api/events/{category}/archive` JSON törzzsel `{"year": 2025, "offset": 0, "limit": 20}` → visszaadja a versenyobjektumokat (`id`, `dctv_title`, `start_date`, `expiration_date`, `country_code`, `avg_ppr`, `champions`).
   - Elérhető továbbá: `POST /api/events/{category}/scheduled` és `POST /api/events/{category}/soon`.
3. **Egy verseny összes meccsének lekérése (XSRF sem szükséges):**
   - `GET https://tv.dartconnect.com/event/{tournament_id}/state/matches` (`Accept: application/json`) → `matches_completed` és `matches_live`.
   - Alternatív API végpont: `/api/event/{id}/matches` (`payload.completed`).
   - Minden meccsnél megvan az `mi` mező (pl. `"6b12abe5607ac872ee12a599"`), a forduló (`r` / `ro`), játékosnevek (`hc` / `ac`), játékos-azonosítók (`hmi` / `ami`, `hci` / `aci`) és eredmények (`hs` / `as` / `ms`).

### Meccs Recap végpont (`recap.dartconnect.com`)
- **URL:** `https://recap.dartconnect.com/games/{mi}`
- **Ajánlott kinyerés:** Sima `GET` kérés után a HTML-ben lévő `<script data-page="app" type="application/json">...</script>` blokk kiolvasása (így elkerülhető az `X-Inertia-Version` hash változásából adódó `409`-es hiba).
- **Fő JSON struktúra (`component: "Games/Show"`):**
  - `props.matchInfo`: verseny címe (`competition_title`, `event_title`), `tournament_id`, dátumok (`match_start_date`, `match_end_date`), összesített `ppr_01`, `total_01_darts_thrown`, `match_winner`, `tournament_match` (forduló, `match_score`, `competitor_home_id`, `competitor_away_id`), valamint `opponents` (2 játékos: `name`, `ppr`, `darts_thrown_ppr`, `leg_wins`, `set_wins`, `score`).
  - `props.segments[""]`: szettek listája → legekre bontva:
    - Leg mezők: `set_index`, `set_game_number`, `winner_index`, `starting_opponent_index`, `cork_winner`, `duration`, `out_format`, `is_nine_darter`, `home`/`away` összesítők (`ppr`, `darts_thrown`, `ending_points`), és `turns`.
    - Kör (`turns[i].home` / `turns[i].away`): `opponent_index`, `is_starting_opponent`, `won_cork`, `turn_score` (3-nyilas pontszám, vagy `null` ha az ellenfél már kiszállt), `current_score` (maradék pont, `0` a kiszállónál), `notable` (`"100"`, `"120"`, `"180"`, illetve a nyertes kiszálló nyila: `"DO (1)"`, `"DO (2)"`, `"DO (3)"`), `color` (`"TON"`, `"TON 20"`, `"BUST"`, stb.).
- **Fontos adatkorlát:** A nem-nyertes körökön belüli rontott duplák száma nincs külön rögzítve a `turns`-ben — csak a 3-nyilas körösszeg, a nyertes kiszálló nyilának sorszáma (`DO (1|2|3)`), és a leg pontos `darts_thrown` értéke.

### DartConnect volumen & összetétel (`pdc` archívum)
- **PDC összes esemény:** 2024: `290`, 2025: `471`, 2026: `565` (ebből sok a regionális/selejtező/ifjúsági torna):
  - **Players Championship (floor):** `30` (2024) / `34` (2025) torna, tornánként **`127` meccs**.
  - **Challenge Tour:** `24` (2024) / `33` (2025) torna, tornánként **`~153` meccs**.
  - **UK Open:** évi `1` torna, **`159` meccs** (`pdcuko24`, `pdcuko25`).
  - **Development Tour / Women's Series / Qualifiers / Regionális sorozatok** (DPA, CDC, Asian Tour, stb.).
- **WDF:** 2024: `74`, 2025: `81`, 2026: `79` torna (pl. `wdflakeside26`: `82` meccs).
- **WSDT (Senior):** 2024: `25`, 2025: `2` torna.

---

## 3. Adatforrás 2: OddsPortal (`oddsportal.com/darts/...`) és az átfedés kérdése

### Mit tartalmaz az OddsPortal?
Az OddsPortal kliens-oldali renderelésű (Playwright/XHR szükséges), és a következő versenyek historikus **closing odds** eredményei érhetők el rajta:
- **8 nagy PDC TV Major (16–17 szezon, 2009–2025):**
  - `PDC World Championship`, `Premier League`, `World Matchplay`, `World Grand Prix`, `Grand Slam of Darts`, `UK Open`, `European Championship` (17 szezon), `Players Championship Finals` (16 szezon).
- **WDF World Championship:** `4` szezon (2022–2025).
- **Modus Super Series:** `3` szezon (2023–2025).
- **Hiányzik az OddsPortalról:** a floor `Players Championship` (`PC 1..34`) és a `European Tour` (`0` szezon).

### Kritikus különbség és a megoldás!
- A legtöbb nagy PDC TV Major **nincs** benne a DartConnect archívumban, míg a floor `Players Championship` **nincs** fenn az OddsPortalon.
- **Közvetlen 1-az-1 átfedés:** `UK Open` és `WDF World Championship` (mindkét helyen megvan).
- **Hogyan kötjük össze őket mégis?**
  1. **Játékos-erősség és dobáseloszlás tanítása a DartConnectről:** a TV-s PDC sztárok döntő többsége rendszeresen játszik a `Players Championship` (`~3 800–4 300` meccs/év) és a `UK Open` tornákon, így a DartConnectről felépíthető a teljes profi mezőny naprakész, körönkénti modellje!
  2. **Backtest az OddsPortal closing oddson:** a `UK Open` + `WDF World Championship` mellett a többi **PDC TV Major** meccsen is kiértékelhető a DartConnectből számolt játékos-erősség! *(Ha a modell hosszú távon megveri a záró oddsot, a korai/nyitó oddson szinte biztosan még nagyobb az előnye.)*
  3. **Jövőbeli élő adatgyűjtés:** a meglévő `tippmix_api.py` mintájára saját napi odds-gyűjtővel gyűjthetők a nyitó és záró oddsok a floor tornákra is.

---

## 4. Párhuzamosítás és Gyűjtési Időigény (Tiltás nélkül)

- **DartConnect (`asyncio` + `httpx`, böngésző nélkül):**
  - `5–8` párhuzamos szál (`~5–8 req/s`, udvarias jitterrel) biztonságos 1 IP-ről a Cloudflare mögött.
  - **Ajánlott induló adatcsomag (pl. 2022–2025, 4 év):**
    - `~125` Players Championship (`~15 800` meccs) + `4` UK Open (`~640` meccs) + WDF (`~200–300` meccs) = **`~16 700` meccs** (`~17 000` kérés).
    - **Időigény:** **`~35–60 perc`**. (Ha a 4 évnyi `Challenge Tour` is kell: `+15 000` meccs, `+35–50 perc`.)
- **OddsPortal (Playwright):**
  - A TV Majorök + UK Open + WDF (`~1 500–2 500` meccs) lapozva **`~10–20 perc`** alatt legyűjthető.
- **Tárolás:** Helyi SQLite/DuckDB vagy Parquet táblák (`tournaments`, `matches`, `opponents`, `legs`, `turns`, `odds`), checkpointolva, hogy újrafuttatáskor csak a hiányzó `mi` ID-kat húzza le.

---

## 5. Javasolt Modellezési Architektúra

1. **Szint 1 – Játékos-profil (szigorúan meccs előtti, idővel súlyozott / EMA):**
   - Körönkénti ponteloszlás (hisztogram / empirikus eloszlás vagy `180/140+/100+/<60` arányok),
   - Kiszálló-hatékonyság (külön alacsony kiszállók `≤40`, `41–100`, `101+` és átlagos záró nyíl),
   - Színhely-hatás (floor vs. TV színpad korrekció), fáradtság (aznapi korábbi meccsek száma floor tornán).
2. **Szint 2 – Leg- és Meccs-szimulátor (Monte Carlo / Markov-lánc):**
   - Két játékos profiljából leszimulálunk `10 000` leget (mindkét kezdési irányban: `p_hold_A`, `p_hold_B`), majd a verseny pontos formátuma (`First to K legs` vagy `Best of S sets`) alapján megkapjuk a szimulált nyerési, hendikep és over/under leg valószínűségeket.
3. **Szint 3 – Kalibráció és Value Bet szűrő:**
   - Egy egyszerű L2 regularizált **Logisztikus Regresszió** (ahol a fő bemenet a szimulált valószínűség logitja + kontextuális feature-ök, pl. TV vs. floor, piaci implied prob) finomhangolja a kalibrációt.
   - **Walk-Forward validáció** (időrendi bontás, nincs random K-Fold!), és `LogLoss` + `Calibration` + `ROI` / `Z-score` kiértékelés az OddsPortal closing oddsokon.

---

## 6. Javasolt Projektstruktúra (`TipForge/darts/`)

```text
TipForge/darts/
├── handover.md                  # Ez a dokumentum
├── config.py                    # Kategóriák, útvonalak, rate-limit és modell beállítások
├── data/
│   ├── raw/                     # Nyers JSON mentések / SQLite checkpoint DB
│   └── processed/               # Normalizált Parquet táblák (matches, legs, turns, odds)
├── scrapers/
│   ├── dartconnect_discovery.py # tv.dartconnect.com XSRF + archívum + meccslista
│   ├── dartconnect_recap.py     # Async httpx gyűjtő recap.dartconnect.com-hoz
│   └── oddsportal_darts.py      # Playwright scraper az OddsPortal closing oddsokhoz
├── features/
│   └── player_profiles.py       # Leakage-mentes gördülő / EMA dobás- és kiszálló-profilok
├── models/
│   ├── leg_simulator.py         # Monte Carlo / Markov leg- és meccsszimulátor
│   └── calibrate_and_bet.py     # Walk-forward LogReg kalibráció + ROI / Z-score backtest
└── app.py                       # Streamlit elemző és backtest dashboard
```

---

## 7. Következő Lépés (Indulás)

1. `scrapers/dartconnect_discovery.py` + `dartconnect_recap.py` megírása és tesztelése 1–2 versenyen (`wdflakeside26`, `pdcuko25`, `pdcpc25e34`).
2. `2022–2025` közötti `Players Championship` + `UK Open` + `WDF` meccsek legyűjtése helyi SQLite/Parquet adatbázisba.
3. `oddsportal_darts.py` megírása a `UK Open`, `WDF World Championship` és `PDC TV Major` closing oddsokhoz, majd a játékosnevek összepárosítása.
4. Alap `leg_simulator.py` + walk-forward backtest futtatása.
