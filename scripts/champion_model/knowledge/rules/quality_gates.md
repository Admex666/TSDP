# 📏 Rule: Minőségi Kapuk, Metrikák és Validációs Előírások

Ez a dokumentum a Champion Model fejlesztése és módosítása során kötelezően betartandó minőségi kapukat (Quality Gates), hibamutatókat és validációs protokollokat definiálja.

---

## 1. Kötelező Validációs Metrikák

Minden új modellváltozat vagy hiperparaméter-módosítás esetén kötelező az alábbi három metrika kiszámítása és naplózása a tesztkészleten:

### 1.1 Log-Loss (Többosztályos Keresztentrópia)
A valószínűségi előrejelzések legszigorúbb büntetőfüggvénye:
$$\text{Log-Loss} = -\frac{1}{N} \sum_{i=1}^N \sum_{c \in \{H, D, A\}} y_{i, c} \cdot \ln(p_{i, c})$$
- **Elvárt küszöbérték NB I esetén:** $\text{Log-Loss} < 1.040$.
- **Kanonikus baseline (Naive Expanding):** $1.066$.
- **Kanonikus Elo referencia:** $1.0318$.
- **Kanonikus Dixon-Coles referencia:** $1.0366$.

### 1.2 Brier Score (Többkimeneteles Négyzetes Hiba)
A predikált valószínűségek és az indikátorvektor négyzetes eltérése:
$$\text{Brier Score} = \frac{1}{N} \sum_{i=1}^N \sum_{c \in \{H, D, A\}} (p_{i, c} - y_{i, c})^2$$
- **Elvárt küszöbérték NB I esetén:** $\text{Brier Score} < 0.625$.
- **Kanonikus referencia:** $0.619 - 0.622$.

### 1.3 RPS (Ranked Probability Score)
A labdarúgási kimenetelek ordinális sorrendjét ($H > D > A$) figyelembe vevő metrika, amely jobban bünteti, ha a modell egy hazai győzelemre vendég esélyt adott, mint ha döntetlent várt volna:
$$\text{RPS} = \frac{1}{N} \sum_{i=1}^N \frac{1}{K-1} \sum_{r=1}^{K-1} \left( \sum_{j=1}^r p_{i, j} - \sum_{j=1}^r y_{i, j} \right)^2$$
ahol $K=3$ a kimenetelek száma.

---

## 2. Kalibrációs Audit (Calibration Audit)

A modell megbízhatóságának alapfeltétele, hogy jól kalibrált valószínűségeket adjon:
1. **Decilis bontású audit:** A tesztadatokat a predikált valószínűségek alapján 10 kosárba (bin) kell sorolni.
2. **Megengedett kalibrációs hiba:** A jósolt valószínűségek átlaga és a tényleges gyakoriság közötti abszolút eltérés (ECE - Expected Calibration Error) nem haladhatja meg a **$3.5\%$**-ot.
3. **Szélsőségek vágása:** A kimeneti valószínűségek soha nem lehetnek $0.001$-nél alacsonyabbak vagy $0.998$-nál magasabbak, megelőzve az extrém log-loss büntetéseket váratlan meglepetések (black swan) esetén.

---

## 3. Minőségi Kapuk (Quality Gates) Eljárásrendje

A `qa-validator` ágensnek el kell utasítania bármely kódmódosítást vagy modellt, amely:
1. **Adatszivárgást (Data Leakage) tartalmaz:** Olyan mérkőzések előrejelzésénél, ahol az adott forduló jövőbeli statisztikáit felhasználták a paraméterek frissítésére (szigorú walk-forward követelmény).
2. **Regressziót mutat:** A modell log-loss értéke a korábbi referenciaértékhez képest $> 0.005$-tel romlik a teszt perióduson (2022–2025).
3. **Mátrix-normalizálatlanság:** A `FullScorelineEngine` kimeneti valószínűségeinek összege eltér az $1.0000 \pm 0.0001$ intervallumtól.
4. **Negatív Valószínűségek:** A Dixon-Coles $\tau$ korrekció miatt negatív állapot jönne létre $\rho > 0$ vagy extrém $\lambda$ esetén ($\max(0, \text{prob})$ kényszerítése kötelező).
