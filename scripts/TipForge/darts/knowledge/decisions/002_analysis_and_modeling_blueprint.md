# ADR-002: Darts Elemzési & Modellezési Blueprint

- **Státusz:** Elfogadva
- **Dátum:** 2026-12-10
- **Források:** `handover.md`, `knowledge/facts/canonical_sources.md`, `knowledge/decisions/001_data_and_modeling_architecture.md`

---

## 1. Áttekintés és Teljes Pipeline

Ez a dokumentum rögzíti a `TipForge/darts` projekt **5 fázisú elemzési és validációs tervét**: a körönkénti (`visit-by-visit`) `DartConnect` adatok feltárásától kezdve a szigorúan meccs előtti feature-ökön és leg-szintű szimuláción át az `OddsPortal` záró oddsokon mért walk-forward backtestig.

```mermaid
flowchart TD
    F1["1. Fázis: Feltáró Elemzés (EDA)"] --> F2["2. Fázis: Meccs Előtti Feature Engineering"]
    F2 --> F3["3. Fázis: Leg- és Meccs-szimulátor"]
    F3 --> F4["4. Fázis: Piac-összevetés & Kalibráció"]
    F4 --> F5["5. Fázis: Go / No-Go Döntési Küszöbök"]

    D1["DartConnect DB (matches, legs, turns)"] --> F1
    D2["OddsPortal DB (closing odds)"] --> F4
```

---

## 2. Adatmodell és Forrás-összekapcsolás

A két adatforrás (`DartConnect` és `OddsPortal`) a `matches` ↔ `odds` párosításon keresztül kapcsolódik össze (játékosnevek normalizálása + eredmény + dátum).

```mermaid
erDiagram
    TOURNAMENTS ||--o{ MATCHES : contains
    MATCHES ||--o{ LEGS : has
    LEGS ||--o{ TURNS : has
    MATCHES ||--o| ODDS : matched_by_player_score

    TOURNAMENTS {
        text tournament_id PK
        text category
        text title
        text start_date
    }
    MATCHES {
        text mi PK
        text tournament_id FK
        text home_name
        text away_name
        int home_score
        int away_score
        real home_ppr
        real away_ppr
        text match_start_date
    }
    LEGS {
        int id PK
        text mi FK
        int set_index
        int leg_index
        int winner_index
        int starting_opponent_index
        int home_darts_thrown
        int away_darts_thrown
    }
    TURNS {
        int id PK
        int leg_id FK
        text side
        int turn_number
        int turn_score
        int current_score
        text notable
        text color
    }
    ODDS {
        int id PK
        text tournament_slug
        text match_date
        text home_player
        text away_player
        int home_score
        int away_score
        real home_odds
        real away_odds
    }
```

---

## 3. Fázisok Részletes Terve

### 1. Fázis – Feltáró Adat- és Minőségelemzés (EDA)
*Cél: a körönkénti eloszlások megértése és az adathibák/korlátok kiszűrése modellépítés előtt.*

- **Pontszerzési profil (`turn_score`, amikor `current_score > 170`):**
  - Mennyire tér el két azonos `PPR`-ű játékos kör-eloszlása (`180`, `140+`, `100+`, `60`, alacsony körök, `BUST`)?
  - Mennyire stabil a játékosok körönkénti szórása meccsről meccsre?
- **Kezdési előny (`p_hold`):**
  - Valós `starting_opponent_index == winner_index` arány (`With Throw` vs. `Against Throw`).
  - Floor (`Players Championship`) vs. TV (`UK Open` / Major) eltérések.
- **Kiszálló-hatékonyság (`current_score <= 170`):**
  - Zónák szerinti sikerráta és szükséges körök száma: `<= 40`, `41-100`, `101-170`.
  - A nyertes kiszálló nyíl eloszlása (`notable`: `DO (1)`, `DO (2)`, `DO (3)`).
  - *Ismert adatkorlát:* a nem-nyertes körökön belüli rontott duplák száma nincs külön rögzítve a `turns` táblában.
- **Leg-hossz eloszlás:**
  - Nyertes `home_darts_thrown` / `away_darts_thrown` hisztogram (12, 15, 18 nyilas legek aránya).

### 2. Fázis – Szigorúan Meccs Előtti Feature Engineering
*Cél: nulla jövőbeli adatszivárgás (data leakage) — minden feature csak a célmeccs `match_start_date` előtti meccsekből számolható.*

- **Idősúlyozott (EMA) támadó és kiszálló profil:** friss forma vs. hosszú távú baseline.
- **Kontextuális változók:**
  - **Színhely-hatás:** Floor (`Players Championship`) vs. TV színpad (`UK Open`, TV Majorök).
  - **Fáradtság:** aznapi korábbi lejátszott meccsek és legek száma floor tornákon.
  - **Nyomás alatti teljesítmény:** körök minősége, amikor az ellenfél már `<= 170`-en áll, illetve döntő legekben.

### 3. Fázis – Leg- és Meccs-szimulátor Validáció
*Cél: Monte Carlo / Markov-lánc szimulátorral (`10 000` leg mindkét kezdési irányban) visszaadni a valós leg- és meccsdinamikát.*

```mermaid
flowchart LR
    S["Start Leg (501)"] --> P1["Pontszerző Fázis (>170)"]
    P1 -->|"mintavételezett turn_score"| P1
    P1 -->|"current_score <= 170"| P2["Kiszálló Fázis (<=170)"]
    P2 -->|"nem sikerül / BUST"| P2
    P2 -->|"DO (1), DO (2) vagy DO (3)"| W["Leg Megnyerve (p_hold_A / p_hold_B)"]
    W --> M["Meccs Aggregáció (First to K legs / Best of S sets)"]
    M --> OUT1["Meccsgyőztes (1 / 2)"]
    M --> OUT2["Hendikep (-1.5 / -2.5)"]
    M --> OUT3["Összes Leg (Over / Under)"]
    M --> OUT4["180-ak száma"]
```

### 4. Fázis – Piac-összevetés & Kalibráció (`OddsPortal` closing odds)
*Cél: az eltérések azonosítása a bukmékeri záró oddsokhoz képest, majd szigorú időrendi kalibráció.*

- **Baseline összevetés:** margin-tisztított closing odds (`implied_prob`) vs. nyers szimulált valószínűség.
- **Hibaanalízis:** mely meccstípusokon (nagy favoritok, nagy szórású vs. stabil játékosok, floor → TV átmenet) tér el a modell a piactól.
- **Kalibráció:** L2 regularizált Logisztikus Regresszió + kötelező időrendi **Walk-Forward** validáció (random K-Fold tilos).
- **Két validációs ág:**
  1. Közvetlen 1-az-1 átfedés (`UK Open`, `WDF World Championship`).
  2. Híd-validáció (`Players Championship` profilokból `PDC TV Major` closing oddsokra).

### 5. Fázis – Döntési Küszöbök (Go / No-Go Kritériumok)

| Dimenzió | Metrika | Elvárás / Vizsgálat |
| :--- | :--- | :--- |
| **Valószínűségi pontosság** | `LogLoss`, `Brier-score` | Javulás a margin-tisztított closing odds baseline-hoz képest |
| **Kalibráció** | Reliability diagram | A becsült valószínűségek illeszkedése a valós találati arányokhoz |
| **Gazdasági validáció** | `ROI`, `Yield`, `Z-score` | Pozitív, statisztikailag vizsgált teljesítmény `+2%` / `+5%` edge küszöbökön (flat vs. töredék Kelly) |
