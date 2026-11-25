# ADR-003: Learning Rate Csillapítás a Dixon-Coles Motorban (0.02 -> 0.012)

- **Dátum:** 2026-11-25
- **Státusz:** Elfogadva (Accepted)
- **Érintett komponensek:** `models/scoreline_engine.py`, `app.py`, `simulations/generate_all_season_simulations.py`, `simulations/matchday_by_matchday_simulation.py`, `simulations/generate_multi_model_dataset.py`

---

## 1. Kontextus és Problémafelvetés
A 2026-os szezon 14. fordulóját követően a Ferencvárosi TC hazai pályán 1–3-as vereséget szenvedett a Debreceni VSC-től. A korábbi `lr = 0.02` (learning rate) beállítás mellett a modell azonnal drasztikusan lecsökkentette a csapat $\alpha$ (támadó) és növelte $\beta$ (kapott gól hajlam) paraméterét.

Ennek következtében a Monte Carlo szimulációkban a bajnoki esély egyetlen forduló alatt ~70%-ról ~48%-ra zuhant vissza, annak ellenére, hogy a csapatnak még 20 lejátszandó mérkőzése volt hátra (egy elmaradt, 5. fordulóbeli meccsel együtt). Egy 33 fordulós bajnokság féltávjánál egy ilyen hirtelen 22 százalékpontos ugrás nem reális formahanyatlást, hanem a sztochasztikus gradiens lépésköz (SGD) túlérzékenységét tükrözte.

---

## 2. Döntés
A Dixon-Coles és Full Scoreline modellekben az alapértelmezett mérkőzésenkénti learning rate-et **0.02-ről 0.012-re** csökkentjük:
- `lr_att = 0.012`
- `lr_def = 0.012`
- Szezon eleji szorzó: az első 5 fordulóban korábbi 2.5× helyett 2.0× szorzó (`0.012 * 2.0 = 0.024`).

---

## 3. Következmények és Eredmények
- **Stabilitás**: Megszűnnek az egyetlen mérkőzés (különösen egyedi rangadó vagy meglepetés vereség) által kiváltott aránytalan ugrások a bajnoki valószínűségekben.
- **Dinamizmus megőrzése**: A modell továbbra is követi a tartós trendeket és formajavulást/-romlást, de több mérkőzés konzekvens eredménye szükséges a ratingek eltolásához.
- **Teljesítmény és pontosság**: A backtest és fogadási kiértékelés (2 170 meccs) hibátlanul, stabilabb varianciával fut le.
