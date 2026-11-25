# 💾 Fact: Adatkészlet Séma és Standardizálás

Ez a dokumentum a Champion Model kanonikus adatforrásainak, tábláinak és sémáinak pontos leírását tartalmazza.

---

## 1. Adatfájlok és Elérési Utak

A mérkőzés- és oddsszintű kanonikus fájlok a `data/` könyvtárban helyezkednek el:

| Fájlnév | Típus | Sorok száma | Időszak | Leírás |
| :--- | :--- | :--- | :--- | :--- |
| `nbi_canonical_matches_2015_2025.csv` | Történelmi meccsek | 2178 | 2015/16 – 2024/25 | 11 lezárt szezon, szezononként 198 mérkőzés |
| `nbi_matches_2026_current.csv` | Aktuális szezon | 198 | 2025/26 (2026-07-24 .. 2027-05-22) | 34 lejátszott + 164 hátralévő meccs |
| `nbi_historical_odds_2015_2026.csv` | Történelmi oddsok | 2170 | 2015 – 2026 | Oddsportal záró oddsok (1X2) |
| `nbi_elo_predictions_2015_2025.csv` | Modell kimenet | 2178 | 2015/16 – 2024/25 | Dinamikus Elo out-of-sample előrejelzések |
| `nbi_dixon_coles_test_predictions.csv` | Modell kimenet | 792 | 2022/23 – 2024/25 | Dixon-Coles out-of-sample teszt előrejelzések |
| `nbi_full_scoreline_predictions_2015_2025.csv` | Modell kimenet | 2178 | 2015/16 – 2024/25 | Teljes 11x11 scoreline mátrix kimenetek és piacok |
| `nbi_2024_matchday_probabilities.csv` | Szimuláció | 396 | 2024/25 | Fordulónkénti bajnoki, kiesési és Top 4 valószínűségek |

---

## 2. Táblasémák és Meződefiníciók

### 2.1 `nbi_canonical_matches_2015_2025.csv`
- `season_id` *(int)*: A szezon kezdőéve (pl. 2015 = 2015/2016-os szezon, 2025 = 2024/2025-ös szezon).
- `matchday` *(int)*: Forduló sorszáma (1-33).
- `date` *(string / YYYY-MM-DD)*: Mérkőzés dátuma.
- `time` *(string / HH:MM)*: Kezdési időpont.
- `home_team` *(string)*: Standardizált hazai csapatnév.
- `away_team` *(string)*: Standardizált vendég csapatnév.
- `home_score` *(int)*: Hazai gólok száma rendes játékidőben.
- `away_score` *(int)*: Vendég gólok száma rendes játékidőben.
- `result` *(string)*: Végeredmény kód (`H`: Hazai győzelem, `D`: Döntetlen, `A`: Vendég győzelem).
- `goal_diff` *(int)*: Gólkülönbség ($home\_score - away\_score$).
- `match_id` *(string)*: Egyedi mérkőzés-azonosító (`can_SZEZON_FORDULO_HAZAI_VENDEG`).

### 2.2 `nbi_matches_2026_current.csv`
- Tartalmazza a fentiek mellett a következő szűrőmezőt:
- `is_played` *(boolean)*: `True` a már lejátszott mérkőzésekre (34 db), `False` a hátralévő sorsolási meccsekre (164 db).
- Hátralévő meccsek esetén `home_score` és `away_score` értéke `None` / üres.

### 2.3 `nbi_historical_odds_2015_2026.csv`
- `season` *(string)*: Szezon azonosító (pl. "2015-2016" vagy "current").
- `date` *(string / YYYY-MM-DD)*: Mérkőzés dátuma.
- `home_team` *(string)*: Hazai csapat.
- `away_team` *(string)*: Vendég csapat.
- `home_score` *(float/int)*: Hazai gólok.
- `away_score` *(float/int)*: Vendég gólok.
- `result` *(string)*: Kimenetel (`H`, `D`, `A`).
- `odds_1` *(float)*: Hazai győzelem záró szorzója (decimális).
- `odds_x` *(float)*: Döntetlen záró szorzója (decimális).
- `odds_2` *(float)*: Vendég győzelem záró szorzója (decimális).

---

## 3. Csapatnév-Standardizálási Szabályok

Az NB I-ben a klubok szponzori és névváltásai miatt az adatgyűjtés során kötelező az alábbi kanonikus névtérképezést alkalmazni:

| Nyers / Korábbi név | Kanonikus Név | Megjegyzés |
| :--- | :--- | :--- |
| `Videoton`, `Videoton FC`, `MOL Vidi FC`, `MOL Fehérvár FC` | **`Fehérvár FC`** | A fehérvári klub egységesített neve |
| `ETO FC Győr`, `ETO FC Györ`, `Gyor` | **`ETO FC`** | Győri ETO standardizált alakja |
| `Puskas Academy`, `Puskas Akademia` | **`Puskás Akadémia FC`** | Hivatalos megnevezés |
| `Honved`, `Kispest–Honvéd FC` | **`Budapest Honvéd FC`** | Budapesti klub egységes neve |
| `Debrecen` | **`Debreceni VSC`** | DVSC kanonikus alak |
| `Ferencvaros` | **`Ferencvárosi TC`** | FTC kanonikus alak |
| `Ujpest` | **`Újpest FC`** | Újpest kanonikus alak |
| `DVTK`, `Diosgyor` | **`Diósgyőri VTK`** | Diósgyőr kanonikus alak |
| `Zalaegerszegi`, `Zalaegerszeg` | **`Zalaegerszegi TE FC`** | ZTE FC kanonikus alak |
| `Kecskemet`, `Kecskemeti TE` | **`Kecskeméti TE`** | KTE kanonikus alak |
| `Mezokovesd`, `Mezokovesd-Zsory` | **`Mezőkövesd Zsóry FC`** | Mezőkövesd kanonikus alak |
| `Nyiregyhaza` | **`Nyíregyháza Spartacus`** | Nyíregyháza kanonikus alak |
| `Paks` | **`Paksi FC`** | Paks kanonikus alak |
