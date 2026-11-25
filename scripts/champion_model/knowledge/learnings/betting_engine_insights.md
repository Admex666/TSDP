# 💡 Learning: Fogadási Motor Elemzések és Out-of-Sample Backtest Eredmények

Ez a dokumentum a Champion Model valószínűségeire épített piac- és értékfogadási (Value Betting) kísérletek, a bukmékeri árrés (overround) hatásának és a valós out-of-sample tesztek tanulságait rögzíti.

---

## 1. Bukmékeri Árrés (Overround / Margin) Kezelése

A magyar élvonalbeli mérkőzésekre (NB I) kínált oddsok statisztikai elemzése az `nbi_historical_odds_2015_2026.csv` adatkészlet (2 170 mérkőzés) alapján:

- **Átlagos bukmékeri árrés (Overround):** **$7.79\%$** ($\pm 0.82\%$).
- **Minimális árrés:** $5.82\%$ (kiemelt derbik, pl. Ferencváros – Újpest).
- **Maximális árrés:** $11.82\%$ (alacsony likviditású, kora délutáni összecsapások).
- **Margin-mentes (Fair) valószínűségek kinyerése:**
  Az implicit bukmékeri valószínűség normalizálása:
  $$S = \frac{1}{O_1} + \frac{1}{O_X} + \frac{1}{O_2}$$
  $$P_{fair}(k) = \frac{1}{O_k \cdot S}$$
  Ez a lépés elengedhetetlen, mivel a nyers $\frac{1}{O}$ valószínűségek összege $\approx 1.078$, ami torzítaná az elméleti várható érték számítását.

---

## 2. Értékfogadási (Value Bet) Stratégia és Edge Küszöbök

A modell várható értéke egy fogadási kimenetelre:
$$\text{Expected Value (EV)} = P_{model} \cdot O_{bookmaker} - 1.0$$
$$\text{Edge} = P_{model} - P_{fair}$$

### Legfőbb Tapasztalatok az NB I-en:
1. **Minimális Edge Küszöb ($Edge > 4.5\%$):**
   A bukmékeri $\sim 7.8\%$-os árrés miatt az $EV > 0$ feltétel nem elegendő a pozitív ROI eléréséhez a magas tranzakciós költségek és mintavételi szórás miatt. Kizárólag olyan kimenetelekre szabad pozíciót nyitni, ahol a modell által becsült valószínűség legalább $4.5\%$-ponttal meghaladja a bukméker margin-mentes esélyét.
2. **A döntetlen (Draw) piac sajátosságai:**
   A bukmékerek hajlamosak a döntetlen szorzókat mesterségesen magasan tartani (3.30–3.80 közötti sávban), miközben a modell kiegyenlített erők esetén akár 30-32%-os döntetlen esélyt is jelez. Ez a piaci anomália biztosította a legnagyobb elméleti értéket az out-of-sample periódusban.
3. **Kelly-Kritérium Frakcionális Alkalmazása:**
   A tiszta Kelly-tétméretezés ($f^* = \frac{p \cdot b - q}{b}$) túl agresszív tőkeringást (drawdown $> 35\%$) okozott. A robusztus stratégia a **Quarter-Kelly ($0.25 \times f^*$)** vagy fixed-stake ($1-2\%$) alkalmazása.

---

## 3. Out-of-Sample Backtest Eredmények (2022–2025)

A modellt 2015–2021 közötti adatokon tanítottuk, és 3 lezárt teljes szezonon (2022/23, 2023/24, 2024/25 - összesen 594 mérkőzés) teszteltük szigorú walk-forward validációval:

| Modell | Out-of-Sample Log-Loss | Brier Score | Accuracy |
| :--- | :--- | :--- | :--- |
| **Naive Baseline (Expanding)** | 1.0664 | 0.6432 | 41.2% |
| **Dinamikus Elo ($K=15, H=60$)** | **1.0318** | **0.6191** | **48.6%** |
| **Dinamikus Dixon-Coles ($\rho=-0.10$)** | **1.0366** | **0.6227** | **48.1%** |
| **Full Scoreline Engine (1X2)** | **1.0308** | **0.6185** | **48.8%** |

### Származtatott Piacok Találati Arányai (Full Scoreline Engine):
- **Egzakt eredmény eltalálása (Exact Score):** **$11.57\%$** (a véletlen 1-2% ellenében).
- **Top 3 legvalószínűbb kimenetel találati aránya:** **$33.06\%$** (minden harmadik mérkőzés a modell top 3 tippjének valamelyikével zárult).
- **Over/Under 2.5 Log-Loss:** **$0.6913$** (nagyon kiegyensúlyozott, jól kalibrált valószínűségi sűrűség).
- **Mindkét csapat szerez gólt (BTTS) Log-Loss:** **$0.6873$**.

---

## 4. Stratégiai Következtetések a Champion Model Építéséhez

1. **A gól-eloszlások és a pontszám-szimuláció kapcsolata:** A Dixon-Coles modellből származtatott gólmátrix pontosabb hosszú távú gólkülönbség-becslést ad a Monte Carlo szezon-szimulációban, mint az egyszerű Elo pontszámok.
2. **Korai fordulók bizonytalansága:** Az első 5-6 fordulóban a tanulási ráta megnövelése ($2.5 \times \eta$) elengedhetetlen, mert a nyári átigazolások és edzőváltások miatti eltolódásokat a standard ráta túl lassan reagálná le.
