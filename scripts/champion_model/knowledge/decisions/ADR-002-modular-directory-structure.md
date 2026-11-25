# 🏛️ ADR-002: Duplikált Fájlok Tisztítása és Moduláris Könyvtárarchitektúra

- **Státusz:** Elfogadva (Accepted)
- **Dátum:** 2026-08-30
- **Döntéshozó:** Lead Developer & Lead Orchestrator

---

## 1. Kontextus és Problémafelvetés

A Champion Model projekt kezdeti fázisában kísérleti szkriptek sora jött létre a gyökérkönyvtárban:
- `dynamic_elo.py`, `dynamic_dixon_coles.py`, `scoreline_engine.py` (modellek)
- `backtest_nb1.py`, `backtest_dixon_coles.py`, `v1_validation.py`, `v2_ablation_and_season_sim.py` (backtesztek)
- `scrape_current_season.py`, `scrape_oddsportal_nb1.py`, `scrape_last11_nb1.py` (adatgyűjtés)
- `generate_all_season_simulations.py`, `matchday_by_matchday_simulation.py` (szimulációk)
- Különböző CSV fájlok mind a gyökérben, mind alkönyvtárakban.

Ez a monolitikus, lapos mappa-struktúra:
1. Nehezítette az automatizált importálást és a csomagként való kezelést.
2. Megnövelte a verziókezelési konfliktusok és véletlen felülírások kockázatát.
3. Megsértette a felelősségi körök szétválasztásának (Separation of Concerns) elvét.

---

## 2. Megfontolt Alternatívák

1. **Lapos könyvtárstruktúra megtartása:**
   - *Előny:* Nem kell import útvonalakat módosítani.
   - *Hátrány:* Fenntarthatatlan káosz a fájlok és kimenetek számának növekedésével; az AI ágensek kontextus-túlcsordulása.
2. **Standard Moduláris Architektúra Archiválással (Kiválasztott megoldás):**
   - Létrehozzuk a tiszta funkcionális alkönyvtárakat:
     - `models/`: Matematikai algoritmusok és predikciós motorok.
     - `backtest/`: Validációs keretrendszerek, ablációs tesztek, metrikák.
     - `scrapers/`: Adatkinyerő és frissítő modulok.
     - `simulations/`: Monte Carlo és szezonális szimulációs motorok.
     - `data/`: Kanonikus CSV adatkészletek és előrejelzések.
     - `archive/`: Elavult, egyszeri teszt- és debug szkriptek biztonsági másolata.
   - A gyökérben csak az alkalmazás belépési pontjai (`app.py`, `AGENTS.md`, `README.md`) maradnak.

---

## 3. Döntés

Átállunk a szigorú moduláris architektúrára, a gyökérkönyvtári duplikátumok archiválásával és referencia-frissítésével:
1. Minden modul `__init__.py` fájllal önálló Python csomaggá válik.
2. Az elavult, korábbi kísérleti szkriptek az `archive/` mappába kerülnek.
3. A kanonikus adatfájlok kizárólag a `data/` könyvtárból hivatkozhatók.

---

## 4. Következmények és Eredmények

- **Tiszta felelősségi határok:** A `data-analyst`, `lead-developer` és `qa-validator` ágensek pontosan elkülönített területeken dolgozhatnak anélkül, hogy egymás kódját felülírnák.
- **Megbízhatóbb tesztelés:** A tesztek standardizált `backtest/` útvonalon futnak.
- **Egyszerűbb telepítés és CLI használat:** Az AI Ops hub zökkenőmentesen tudja vezérelni a modulokat.
