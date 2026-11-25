# 🔬 Fact: Matematikai Modellek és Előrejelző Algoritmusok

Ez a dokumentum a Champion Model előrejelző motorjának matematikai és statisztikai specifikációját, valamint algoritmusait tartalmazza.

---

## 1. Dinamikus Elo Modell (`DynamicEloEngine`)

A modell az 1X2 (Háromesélyes) kimeneteleket becsüli folyamatos walk-forward idősoros frissítéssel.

### 1.1 Várható Pontszám és Hazai Előny
A hazai csapat effektív értékszáma a hazai előny ($H$) hozzáadásával:
$$R_{H, eff} = R_H + H$$
$$R_{A, eff} = R_A$$
$$\Delta R = R_{H, eff} - R_A$$

A klasszikus logisztikus Elo várható hazai pontszám ($E_H \in [0, 1]$):
$$E_H = \frac{1}{1 + 10^{-\frac{\Delta R}{400}}}$$

### 1.2 Döntetlen Valószínűségi Modell
A labdarúgásban a döntetlenek aránya nem konstans, hanem kiegyenlített mérkőzéseknél a legmagasabb ($\sim 26-28\%$), és exponenciálisan lecseng a rating-különbség abszolút értékének növekedésével:
$$P(Draw) = d_{param} \cdot \exp\left( -\left(\frac{\Delta R}{350}\right)^2 \right)$$
ahol $d_{param} = 0.26 - 0.28$ (NB I-re hangolt alapparaméter).

### 1.3 Háromesélyes Valószínűségek Partícionálása
Mivel $E_H = P(Home) + 0.5 \cdot P(Draw)$, a valószínűségek zárt alakban kifejezhetők:
$$P(Home) = E_H - 0.5 \cdot P(Draw)$$
$$P(Away) = (1 - E_H) - 0.5 \cdot P(Draw)$$
Numerikus stabilitás miatt a valószínűségeket $[0.001, 0.998]$ intervallumra vágjuk, majd normalizáljuk: $\sum P = 1$.

### 1.4 Post-Match Rating Frissítés és Szezonközi Regresszió
$$R_H \leftarrow R_H + K \cdot (S_H - E_H)$$
$$R_A \leftarrow R_A - K \cdot (S_H - E_H)$$
ahol $S_H \in \{1.0, 0.5, 0.0\}$ a tényleges kimenetel, és $K \approx 15.0 - 20.0$.
A szezonok közötti átmenetnél a minőségcsere és átigazolások kezelésére átlaghoz húzást alkalmazunk:
$$R_i \leftarrow 1500 + \lambda_{reg} \cdot (R_i - 1500)$$
ahol $\lambda_{reg} = 0.85 - 1.00$.

---

## 2. Dinamikus Dixon-Coles Modell (`DynamicDixonColesEngine`)

A Dixon-Coles modell Poisson folyamatokon alapul, figyelembe véve a csapatok támadóerejét ($\alpha$), védelmi sebezhetőségét ($\beta$), az átlagos ligagól-szintet ($\mu$) és a hazai pálya előnyét ($\gamma_{home}$).

### 2.1 Várható Gólszámok ($\lambda_H, \lambda_A$)
$$\log(\lambda_H) = \mu + \alpha_H + \beta_A + \gamma_{home}$$
$$\log(\lambda_A) = \mu + \alpha_A + \beta_H$$
ahol $\lambda_H, \lambda_A \in [0.10, 4.50]$ biztonsági határok között mozog. NB I optimális paraméterek: $\mu = 0.25 - 0.30$, $\gamma_{home} = 0.22 - 0.25$.

### 2.2 Független Poisson Alapeloszlás
$$P_0(X=x) = \frac{\lambda_H^x e^{-\lambda_H}}{x!}, \quad P_0(Y=y) = \frac{\lambda_A^y e^{-\lambda_A}}{y!}$$

### 2.3 Dixon-Coles $\tau(x, y)$ Korrekció és $\rho$ Paraméter
A valóságban a futballban az alacsony gólszámú kimenetelek (különösen a döntetlenek) korreláltak. Dixon és Coles (1997) bevezette a $\tau(x, y)$ korrekciós szorzót a $\{0, 1\} \times \{0, 1\}$ cellákra:
$$\tau(x, y) = \begin{cases}
1 - \lambda_H \lambda_A \rho & \text{ha } x=0, y=0 \\
1 + \lambda_H \rho & \text{ha } x=0, y=1 \\
1 + \lambda_A \rho & \text{ha } x=1, y=0 \\
1 - \rho & \text{ha } x=1, y=1 \\
1 & \text{egyébként}
\end{cases}$$
A korrigált együttes valószínűség:
$$P(X=x, Y=y) = \tau(x, y) \cdot P_0(X=x) \cdot P_0(Y=y)$$

> **Kanonikus NB I $\rho$ érték:** $\rho = -0.10$ (a train/test rácskeresés alapján ez maximalizálta a valószínűségi pontosságot a magyar bajnokságban).

### 2.4 Idősoros Gradiens Frissítés (Walk-Forward SGD)
Minden lejátszott mérkőzés után ($S_H$ lőtt, $S_A$ kapott gól):
$$\Delta_H = S_H - \lambda_H, \quad \Delta_A = S_A - \lambda_A$$
$$\alpha_H \leftarrow \alpha_H + \eta_{att} \cdot \Delta_H, \quad \beta_A \leftarrow \beta_A + \eta_{def} \cdot \Delta_H$$
$$\alpha_A \leftarrow \alpha_A + \eta_{att} \cdot \Delta_A, \quad \beta_H \leftarrow \beta_H + \eta_{def} \cdot \Delta_A$$
ahol $\eta_{att} = \eta_{def} = 0.02 - 0.06$ a tanulási ráta.

---

## 3. Full Scoreline Engine (`FullScorelineEngine`)

A kiterjesztett mátrix motor $0 \le x \le 10$ és $0 \le y \le 10$ ($11 \times 11$-es diszkrét valószínűségi állapotmátrixot) számol ki minden párharcra.

### 3.1 Származtatott Piacok Zárt Alakú Integrációja
A normalizált $M_{x, y} = P(X=x, Y=y)$ mátrixból az összes releváns fogadási piac determinisztikusan származtatható:
1. **1X2 Piac:**
   $$P(Home) = \sum_{x > y} M_{x, y}, \quad P(Draw) = \sum_{x = y} M_{x, y}, \quad P(Away) = \sum_{x < y} M_{x, y}$$
2. **Gólszám Piacok (Over / Under):**
   $$P(\text{Under } K.5) = \sum_{x+y \le K} M_{x, y}, \quad P(\text{Over } K.5) = 1 - P(\text{Under } K.5)$$
   Kiemelt figyelemmel: Over/Under 1.5, 2.5, 3.5.
3. **Mindkét Csapat Szerez Gólt (BTTS):**
   $$P(\text{BTTS Yes}) = \sum_{x \ge 1, y \ge 1} M_{x, y} = 1 - \sum_{x=0} M_{x, y} - \sum_{y=0} M_{x, y} + M_{0, 0}$$
   $$P(\text{BTTS No}) = 1 - P(\text{BTTS Yes})$$
4. **Exact Scoreline Piacok:**
   A legvalószínűbb egzakt eredmény és a top 3 legvalószínűbb kimenetel rangsora.

---

## 4. Monte Carlo Szezon Szimuláció

A bajnokság végső helyezéseinek és pontszámainak becslése sztochasztikus úton történik.

### 4.1 Szimulációs Architektúra
1. **Iterációk száma:** $N_{sim} = 2\,000 - 10\,000$ futás szezononként.
2. **Sorsolási tábla generálás:** 33 forduló, 198 mérkőzés (NB I 12 csapatos körverseny, 3 kör).
3. **Dinamikus / Statikus mód:**
   - *Statikus mód:* A csapatok ereje rögzített a szimulált szezon elején mért értékeken.
   - *Dinamikus mód:* A szimuláción belül minden virtuális meccs után a modell lefutatja a Dixon-Coles gradiens frissítést (korai forduló szorzóval: $\eta \times 2.5$).
4. **Gyorsítás:** Lookup Table (LUT) mátrix gyorsítótár a Poisson és Dixon-Coles integrálok kikerülésére (részletezve: `knowledge/decisions/ADR-001-dixon-coles-lookup-table.md`).
5. **Kimenetek:**
   - $P(\text{Bajnoki cím})$
   - $P(\text{Nemzetközi kupa / Top 4})$
   - $P(\text{Kiesés / 11-12. hely})$
   - Várható pontszám (Expected Points, xPts) és szórás ($\sigma$).
