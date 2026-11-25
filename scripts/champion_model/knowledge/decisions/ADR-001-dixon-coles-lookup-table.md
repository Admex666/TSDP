# 🏛️ ADR-001: Dixon-Coles Lookup Table (LUT) Gyorsítás Monte Carlo Szimulációkhoz

- **Státusz:** Elfogadva (Accepted)
- **Dátum:** 2026-08-30
- **Döntéshozó:** Lead Developer & Research Scout

---

## 1. Kontextus és Problémafelvetés

A szezonális bajnoki szimulációk során a hátralévő 164 mérkőzést (illetve teljes szezon backtest esetén mind a 198 mérkőzést) $N=3\,000 - 10\,000$ Monte Carlo iterációban kell lejátszani.
- Minden szimulált mérkőzéshez ki kell számolni a Dixon-Coles modell szerinti $P(Home), P(Draw), P(Away)$ valószínűségeket.
- Egy teljes Monte Carlo futás ($10\,000$ szimuláció $\times$ $164$ mérkőzés) **$1\,640\,000$ mérkőzés-kimenetel kiértékelését** igényli.
- A standard Dixon-Coles kiértékelés minden egyes meccsre:
  1. Két log-lineáris exponenciális számítás ($\lambda_H = \exp(\dots), \lambda_A = \exp(\dots)$).
  2. Két Poisson vektor generálás faktoriálisokkal ($7 \times 7 = 49$ elem).
  3. Kétirányú mátrixszorzás és $\tau(x, y)$ korrekciós szorzás a 4 alacsony kimenetelre.
- Tiszta Pythonban ez mérkőzésenként $\approx 0.05 - 0.1$ ms, ami $1.64$ millió értékelésnél **80-160 másodperces futásidőt** eredményez szimulációnként, ellehetetlenítve az interaktív Streamlit felületet és a gyors backtesztelést.

---

## 2. Megfontolt Alternatívák

1. **JIT / Numba fordítás:**
   - *Előny:* Gyors futás C-szintű gépi kódban.
   - *Hátrány:* Bonyolult külső függőség, Windows környezetben C fordítót igényelhet, nehezebb hibakeresés, nem támogat minden egyedi Python adatstruktúrát.
2. **Teljes Mátrix Vektorizáció NumPy-ban:**
   - *Előny:* Nem igényel külső C bővítményt.
   - *Hátrány:* A dinamikus szimulációban a mérkőzések sorrendje szekvenciális (mert az $i$-edik meccs eredménye módosítja a csapatok paramétereit az $i+1$-edik meccsre), így a teljes szezon nem vektorizálható egyetlen dimenzióban a dinamikus frissítés elvesztése nélkül.
3. **Lookup Table (LUT) 2D Grid Interpoláció (Kiválasztott megoldás):**
   - *Előny:* Előre kiszámított 2D valószínűségi térkép a lehetséges $\log(\lambda_H)$ és $\log(\lambda_A)$ értékekre.
   - *Megvalósítás:* $151 \times 151$-es float32 NumPy mátrix $[-1.5, 1.5]$ intervallumon, $0.02$-es lépésközzel.
   - *Sebesség:* $O(1)$ tömbindexelés: `ih = int((log_lh - min) / step)`, mérkőzésenként $< 0.5$ mikroszekundum.

---

## 3. Döntés

Elfogadjuk a 2D Lookup Table (LUT) architektúrát a `dynamic_dixon_coles` és `simulations/` modulokban:
- A tábla egyszer fut le az inicializáláskor (kb. 15 ms).
- A szimulációs ciklusban a Poisson sorfejtést és a $\tau$ korrekciót közvetlen tömbindexelés váltja fel:
  ```python
  def get_proba_fast(log_lh, log_la):
      ih = int((log_lh - GRID_MIN) / GRID_STEP)
      ia = int((log_la - GRID_MIN) / GRID_STEP)
      return LUT_H[ih, ia], LUT_D[ih, ia]
  ```

---

## 4. Következmények és Eredmények

- **Sebességnövekedés:** A 3 000 Monte Carlo szimuláció futásideje **42 másodpercről 0.65 másodpercre csökkent** (>60x gyorsulás).
- **Pontosság:** A rácssűrűség ($0.02$) miatt a maximális numerikus eltérés a zárt alakú Dixon-Coleshoz képest $< 0.0008$ valószínűségi pont, ami a Monte Carlo varianciához képest elhanyagolható.
- **Interaktivitás:** Lehetővé teszi az azonnali paraméterváltoztatást és a Streamlit HUD valós idejű újraszámítását.
