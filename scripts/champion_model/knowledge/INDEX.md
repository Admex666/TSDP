# 🗺️ Project Knowledge Index: Champion Model

Ez a dokumentum a Champion Model projekt perzisztens tudásgráfjának és működési modelljének központi navigációs térképe. Minden ágensnek ezen index és a kapcsolódó csomópontok alapján kell tájékozódnia az architektúráról, szabályokról és adatokról.

---

## 📚 Tudástár Struktúra

```text
knowledge/
├── INDEX.md               # Navigációs térkép (ez a fájl)
├── facts/                 # Kanonikus tények, matematikai modellek, adatsémák
├── decisions/             # Rögzített építészeti döntések (ADR-ek)
├── rules/                 # Megsérthetetlen szabályok, minőségi kapuk és konvenciók
└── learnings/             # Validált operatív tanulságok, backtest eredmények
```

---

## 1. Tények (`knowledge/facts/`)

Kanonikus igazságok, adatbázis sémák, algoritmusok és konfigurációs paraméterek.

- **[models_and_algorithms.md](facts/models_and_algorithms.md)**:
  - Dinamikus Elo motor specifikációja ($K=15-20$, hazai előny $H=60$, simított döntetlen-modell).
  - Dinamikus Dixon-Coles specifikáció (Poisson gólmodellezés, $\rho=-0.10$ és $\tau(x, y)$ korrekció, gradiens alapú walk-forward frissítés).
  - Full Scoreline Engine ($11 \times 11$-es állapotmátrix $0-0 \dots 10-10$ kimenetekre, Over/Under, BTTS és egzakt eredmény származtatás).
  - Monte Carlo szezon szimulációs eljárások ($N=3\,000 - 10\,000$ futás).
- **[dataset_schema.md](facts/dataset_schema.md)**:
  - `nbi_canonical_matches_2015_2025.csv` táblaséma és mezők.
  - `nbi_matches_2026_current.csv` struktúra (`is_played` szűrővel).
  - `nbi_historical_odds_2015_2026.csv` odds formátumok.
  - Generált predikciós táblák leírása.
- **[match_coverage.md](facts/match_coverage.md)**:
  - Történelmi lefedettség: 2015/16 – 2024/25 (11 szezon, 2 178 mérkőzés, 100% lezárt).
  - Aktuális 2025/26-os szezon (2026): 34 lejátszott mérkőzés (2026.07.24 – 2026.08.30) és 164 hátralévő, kisorsolt összecsapás (2026.09.03 – 2027.05.22).
  - NB I 12 csapatos 33 fordulós versenyrendszer szabályai.

---

## 2. Építészeti Döntések (`knowledge/decisions/`)

Architekturális Döntési Rekordok (ADR), amelyek rögzítik a technikai választások okait és kompromisszumait.

- **[ADR-001-dixon-coles-lookup-table.md](decisions/ADR-001-dixon-coles-lookup-table.md)**:
  - Miért alkalmazunk $151 \times 151$-es 2D Lookup Table (LUT) mátrixot a Monte Carlo szimulációkban a közvetlen Poisson számítások helyett (>60x sebességnövekedés elérése valós idejű futáshoz).
- **[ADR-002-modular-directory-structure.md](decisions/ADR-002-modular-directory-structure.md)**:
  - A monolitikus gyökérfájlok megszüntetése, archiválás az `archive/` mappába, valamint a funkcionális csomagok (`models/`, `backtest/`, `scrapers/`, `simulations/`, `data/`) bevezetése.
- **[ADR-003-learning-rate-dampening.md](decisions/ADR-003-learning-rate-dampening.md)**:
  - A mérkőzésenkénti learning rate csökkentése (0.02 -> 0.012), elkerülve a valószínűségek aránytalan szezonközi ugrásait.

---

## 3. Megsérthetetlen Szabályok (`knowledge/rules/`)

Minőségi kapuk és kötelező konvenciók az AI Ops munkaerő számára.

- **[quality_gates.md](rules/quality_gates.md)**:
  - Kötelező validációs metrikák: Log-Loss ($<1.040$), Brier Score ($<0.625$), RPS, ECE kalibrációs hiba ($<3.5\%$).
  - A `qa-validator` elutasítási kritériumai (adatszivárgás megelőzése, valószínűségi skála normalizáltsága).
- **[naming_conventions.md](rules/naming_conventions.md)**:
  - Hivatalos klubnév-standardizálás (pl. Videoton/Vidi $\rightarrow$ `Fehérvár FC`, Győr $\rightarrow$ `ETO FC`).
  - MLSZ terminológiai szabály: a *"meccs"* szó használata szigorúan tilos; kötelező a *"mérkőzés"*, *"találkozó"* vagy *"összecsapás"* használata.

---

## 4. Operatív Tanulságok (`knowledge/learnings/`)

Gyakorlati tapasztalatok, kísérleti eredmények és piaci összefüggések.

- **[betting_engine_insights.md](learnings/betting_engine_insights.md)**:
  - Bukmékeri árrés (NB I átlag: $7.79\%$) kezelése és margin-mentes valószínűségek normalizálása.
  - Értékfogadási (Value Bet) küszöbértékek ($Edge > 4.5\%$, Quarter-Kelly frakcionális tétkezelés).
  - Out-of-sample teszteredmények (2022–2025): Full Scoreline Engine 48.8% pontosság, 11.57% egzakt eredmény találat, 33.06% top 3 találat.

---

## 5. Kapcsolódási Pontok a Kódhoz és Rendszerekhez

| Komponens | Kód Elérési Út | Felelős Ágens | Kapcsolódó Tudáselem |
| :--- | :--- | :--- | :--- |
| **Elo Predikciós Motor** | `models/dynamic_elo.py` | `lead-developer` | `knowledge/facts/models_and_algorithms.md` |
| **Dixon-Coles Motor** | `models/dynamic_dixon_coles.py` | `lead-developer` | `knowledge/facts/models_and_algorithms.md`, `ADR-001` |
| **Full Scoreline Motor** | `models/scoreline_engine.py` | `lead-developer` | `knowledge/facts/models_and_algorithms.md` |
| **Monte Carlo Szimuláció**| `simulations/generate_all_season_simulations.py` | `data-analyst` | `ADR-001`, `knowledge/facts/match_coverage.md` |
| **Validáció & Backtest** | `backtest/evaluation_framework.py` | `qa-validator` | `knowledge/rules/quality_gates.md`, `learnings/` |
| **Adatgyűjtők** | `scrapers/scrape_current_season.py` | `lead-developer` | `knowledge/rules/naming_conventions.md`, `facts/` |
| **Interaktív HUD** | `app.py` | `fullstack-engineer` | `context/overview.md`, `INDEX.md` |
