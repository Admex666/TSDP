# HANDOVER DOCUMENT
# NB I – Havi formaváltozás, teljesítményvolatilitás és trendelemzés

## 1. A projekt célja

A projekt célja az NB I-es labdarúgócsapatok idényen belüli teljesítményváltozásának komplex vizsgálata.

A kiinduló ötlet egy olyan elemzés, amely megmutatja, hogy az egyes csapatok teljesítménye hogyan változik hónapról hónapra. Például egy csapat egyik hónapban a bajnokság legeredményesebb együttese, a következőben viszont az egyik leggyengébb, majd ismét javulás következik.

A projekt nem állhat meg a teljesítményváltozások leírásánál. Fel kell tárni azok lehetséges okait, valamint meg kell vizsgálni, hogy a megfigyelt változások átmeneti kilengések vagy tartós trendfordulók.

A projekt három fő fejezetből áll:

1. Havi teljesítmény és formaingadozás.
2. A teljesítményváltozások magyarázó tényezői.
3. Trendek, fordulópontok és előrejelzés.

A volatilitás mindhárom fejezetben fontos szerepet kap. Nem kizárólag leíró mutatóként kezelendő, hanem potenciális magyarázó változóként és az előrejelezhetőség vizsgálatának egyik tényezőjeként is.

---

## 2. Adatstruktúra és változók

### 2.1. Alapvető adatstruktúra

Az adatbázis mérkőzésszintű.

Egy sor egy csapat egy adott mérkőzésen nyújtott teljesítményét jelenti.

Egy mérkőzés tehát két megfigyelésből áll:
- Hazai csapat.
- Vendégcsapat.

Minden mutató a vizsgált csapat szemszögéből értendő.

### 2.2. Alapadatok

- Date
- Season
- Round
- Team
- Opponent
- Venue (Home/Away)
- Goals For
- Goals Against
- Points

A Points változó:
- Győzelem: 3.
- Döntetlen: 1.
- Vereség: 0.

### 2.3. Eredményességi és játékminőségi mutatók

- xG For
- xG Against
- xGOT For
- xGOT Against
- xPV For
- xPV Against

Az xPTS nem áll rendelkezésre az eredeti adatforrásban, ezért azt a következő módon kell előállítani.

### 2.4. xPTS számítása Poisson-eloszlással

A csapat és ellenfele várható gólszámát az xG For és xG Against értékek adják.

Feltételezzük, hogy a két csapat gólszáma egymástól független Poisson-eloszlást követ:

- Lambda_home = hazai csapat xG-je.
- Lambda_away = vendégcsapat xG-je.

A lehetséges eredmények valószínűségeiből számítandó:

- P(Home Win)
- P(Draw)
- P(Away Win)

A várható pontszám:

xPTS = 3 × P(Win) + 1 × P(Draw)

Mindkét csapat xPTS-ét ki kell számítani.

Fontos:
- A számítást mérkőzésenként kell elvégezni.
- A két csapat várható pontszámának összege mérkőzésenként 3.
- Megfelelően nagy gólszám-tartományt kell használni a Poisson-valószínűségek összegzéséhez.
- Az eredeti xG-adatok változatlanul megőrzendők.
- A számított változó neve legyen xPTS_Poisson.
- A modell egyszerűsített, független Poisson-feltevésen alapul. Nem szabad valódi mérkőzésenkénti xPTS-adatként feltüntetni.

### 2.5. Hatékonysági mutatók

Az alábbi változókat számítani kell:

- Goals - xG
- Goals Against - xGA
- xGOT - xG

A pozitív Goals - xG jobb befejezési hatékonyságot jelez.

A pozitív Goals Against - xGA több kapott gólt jelent a vártnál, tehát kedvezőtlenebb eredményt.

Az xGOT - xG a kaput eltaláló lövések minőségének eltérését mutatja az összesített helyzetminőséghez képest.

### 2.6. Taktikai mutatók

- Shots
- Shots on Target
- Big Chances
- Possession %
- Direct Speed
- Passes per Sequence
- Field Tilt
- Touches in Opposition Box
- Touches in Opposition Box %
- PPDA

Defensive Line Height nem áll rendelkezésre, ezért nem része a projektnek.

A szolgáltatói definíciókat egységesen kell kezelni.

### 2.7. Terhelési mutatók

A meglévő mérkőzésadatokból számítandók:

- Rest Days: az előző mérkőzés óta eltelt napok.
- Matches Last 14 Days: az adott mérkőzést megelőző 14 napban lejátszott mérkőzések száma.

---

## 3. Ellenfélerősség definiálása

Az ellenfélerősség meghatározása kiemelten fontos, mert a havi teljesítményváltozást jelentősen befolyásolhatja a sorsolás nehézsége.

Az ellenfél erejét három dimenzióban kell mérni.

### 3.1. Eredményességi erősség

Opponent PPM:

Az ellenfél adott mérkőzést megelőző összes mérkőzésén szerzett pontjainak átlaga.

Opponent PPM Difference:

Opponent PPM - League Average PPM

Pozitív érték: az átlagosnál eredményesebb ellenfél.

### 3.2. Támadóerő

Opponent Attack Index:

Opponent GF per Match / League GF per Match

Értelmezés:
- 1 felett: átlag feletti támadóerő.
- 1 alatt: átlag alatti támadóerő.

Opponent Attack Difference:

Opponent GF per Match - League GF per Match

### 3.3. Védekezőerő

Opponent Defense Index:

Opponent GA per Match / League GA per Match

Értelmezés:
- 1 alatt: az átlagosnál kevesebb gólt kap, tehát erősebb védekezés.
- 1 felett: az átlagosnál több gólt kap, tehát gyengébb védekezés.

Opponent Defense Difference:

Opponent GA per Match - League GA per Match

A három dimenziót első körben külön kell kezelni. Ne készüljön önkényes, súlyozott összesített ellenfélerősségi index.

### 3.4. Kétféle időablak

Mindhárom mutatót kétféleképpen kell számítani:

1. Season-to-date: az idény kezdete óta, az adott mérkőzés előtt lejátszott összes találkozó alapján.
2. Rolling 5: az adott mérkőzést megelőző öt találkozó alapján.

Minden számítás kizárólag a mérkőzés előtti információkat használhatja.

Az első fordulóban hiányzó előzmények esetén nullát vagy mesterséges átlagot nem szabad használni. A változó legyen NA.

A ligaátlagot is az adott mérkőzést megelőző időszakból kell számítani.

---

# 4. VOLATILITÁS

A projekt egyik központi eleme a teljesítmény volatilitásának vizsgálata.

A cél annak meghatározása, hogy az egyes csapatok teljesítménye mennyire ingadozik az idény során.

### 4.1. Vizsgált volatilitási mutatók

1. Points Volatility: pont/meccs szórása.
2. xG Diff Volatility: xG-diff szórása.
3. Goals Diff Volatility: gólkülönbség szórása.

A szórásokat két időablakban kell kiszámítani:

- Havi volatilitás: adott naptári hónap mérkőzései.
- Rolling 5 Volatility: az adott mérkőzést megelőző öt mérkőzés, illetve az aktuális mérkőzésből képzett utolsó öt mérkőzéses ablak.

A havi volatilitás esetében a kis elemszámot mindig jelezni kell. Egy-két mérkőzés alapján nem értelmezhető megbízhatóan a szórás.

### 4.2. Átlagteljesítmény és volatilitás elkülönítése

Fontos különbség:

- Egy csapat lehet gyenge, de stabil.
- Egy csapat lehet erős, de volatilis.
- Egy csapat lehet erős és stabil.
- Egy csapat lehet gyenge és volatilis.

Ezt scatterplotokon kell bemutatni.

X tengely: átlagos teljesítmény.

Y tengely: volatilitás.

### 4.3. Kompozit volatilitási index

Kiegészítő jelleggel készülhet egy összetett Performance Volatility Index.

A három volatilitási mutató standardizálása után ezek átlagából számítható.

Az index azonban csak kiegészítő mutató. Az egyedi volatilitási dimenziókat minden esetben külön is be kell mutatni.

---

# 5. ELEMZÉSI FEJEZETEK

# I. FEJEZET – Havi teljesítmény és formaingadozás

## Alapkérdés

Hogyan változik az NB I-es csapatok teljesítménye az idény során, és mely csapatok teljesítménye a legstabilabb, illetve legvolatilisebb?

### 1.1. Havi eredményesség

Vizsgált változók:

- Points per Match
- Points %
- Goals For per Match
- Goals Against per Match
- Goal Difference per Match
- xG Difference per Match
- xGOT Difference per Match
- xPV Difference per Match
- xPTS_Poisson per Match

Kutatási kérdések:

- Melyik csapat mely hónapban volt a legeredményesebb?
- Melyik csapat mely hónapban volt a leggyengébb?
- Mely csapatoknál figyelhető meg a legnagyobb havi változás?
- A tényleges eredményesség és a játékminőség azonos irányba változik?
- Mely csapatok javulnak vagy romlanak tartósan?

Vizualizációk:

- Csapat × hónap heatmap.
- Havi teljesítményrangsor.
- Csapatonkénti vonaldiagramok.
- Havi pontszám és xPTS összehasonlítása.
- Havi xG-diff és gólkülönbség összehasonlítása.

Minden aggregált eredményességi mutatót per meccs alapon is be kell mutatni.

### 1.2. Volatilitás és stabilitás

Kutatási kérdések:

- Melyik csapat teljesítménye ingadozik leginkább?
- Melyik csapat a legstabilabb?
- A magasabb volatilitás együtt jár-e gyengébb eredményességgel?
- A játékminőség vagy a tényleges eredményesség ingadozik jobban?
- A legnagyobb formafordulók mely csapatoknál jelentkeznek?

Módszerek:

- Szórás.
- Rolling 5 szórás.
- Havi változás.
- Volatilitási rangsor.
- Átlagteljesítmény–volatilitás scatterplot.

### 1.3. Eredményesség és játékminőség eltérése

Kutatási kérdések:

- Mely csapatok teljesítenek jobban a mögöttes mutatóiknál?
- Mely csapatoknál jelentkezik tartós túlteljesítés vagy alulteljesítés?
- Mennyire fenntartható az adott havi eredményesség?

Vizsgált változók:

- Goals - xG.
- Goals Against - xGA.
- Points - xPTS_Poisson.
- Havi és kumulált eltérések.

### 1.4. Fejezet végterméke

- NB I-es havi teljesítményrangsor.
- Volatilitási rangsor.
- Csapatonkénti formaábrák.
- A legnagyobb pozitív és negatív formafordulók azonosítása.
- Az eredményesség és a játékminőség közötti eltérések bemutatása.

---

# II. FEJEZET – A teljesítményváltozások magyarázó tényezői

## Alapkérdés

Milyen tényezők magyarázzák a csapatok teljesítményének és eredményességének változásait?

Ez a fejezet a leíró elemzésen túlmutató, összefüggéseket feltáró vizsgálatokat tartalmazza.

### 2.1. Ellenfélerősség hatása

Kutatási kérdések:

- A gyengébb hónapok mögött nehezebb sorsolás áll?
- Mely csapatok teljesítenek jól erős ellenfelek ellen is?
- Mely csapatok eredményessége függ leginkább az ellenfél erősségétől?
- Hogyan változik az xG-diff az ellenfél támadó- és védekezőerejének függvényében?

Vizsgálatok:

- Opponent PPM és saját Points per Match kapcsolata.
- Opponent Attack Index és saját Goals Against, xG Against kapcsolata.
- Opponent Defense Index és saját Goals For, xG For kapcsolata.
- Hazai és idegenbeli bontások.

Statisztikai módszerek:

- Korreláció.
- Scatterplot.
- Többváltozós regresszió.

### 2.2. Támadó- és védekezőteljesítmény változása

Kutatási kérdések:

- A támadójáték vagy a védekezés romlása okozza a gyengébb hónapokat?
- A góltermelés csökkenése mögött alacsonyabb xG vagy rosszabb helyzetkihasználás áll?
- A kapott gólok emelkedése mögött több engedett helyzet vagy rosszabb kapus/védelmi eredményesség áll?
- Mennyire stabil a csapatok helyzettermelése?

Vizsgálatok:

- xG For és xG Against változása.
- xGOT For és xGOT Against változása.
- Goals - xG.
- Goals Against - xGA.
- Lövésszám és helyzetminőség.
- Támadó- és védekezőmutatók kapcsolata a pontszámváltozással.

### 2.3. Taktikai változások

Kutatási kérdések:

- A labdabirtoklás növekedése együtt jár a jobb eredményességgel?
- A Direct Speed változása összefügg a támadóteljesítmény változásával?
- A magasabb Field Tilt jobb xG-diffet eredményez?
- A PPDA változása együtt jár a védekezési teljesítmény változásával?
- A támadóharmadbeli jelenlét növekedése valóban több helyzetet eredményez?

Vizsgálatok:

- Havi taktikai profilok.
- Taktikai mutatók és xG-diff kapcsolata.
- Taktikai mutatók és pontszám kapcsolata.
- Korrelációs mátrix.
- Többváltozós regresszió.

### 2.4. Volatilitás mint magyarázó változó

Kutatási kérdések:

- A nagyobb volatilitás összefügg-e a gyengébb eredményességgel?
- Melyik taktikai mutató ingadozása jár együtt a legnagyobb eredményességi ingadozással?
- A támadó- vagy védekezőteljesítmény volatilitása fontosabb?
- A stabilabb játékminőség stabilabb pontszerzést eredményez?

Vizsgálatok:

- Points Volatility és átlagos PPM kapcsolata.
- xG Diff Volatility és Points Volatility kapcsolata.
- Taktikai volatilitás és eredményességi volatilitás kapcsolata.
- Csapatonkénti összehasonlítás.

### 2.5. Legnagyobb kilengések esettanulmányai

Kiválasztandó esetek:

- Legnagyobb pozitív formaforduló.
- Legnagyobb negatív formaforduló.
- Legnagyobb eredményesség–játékminőség eltérés.
- Legnagyobb volatilitású csapat.

Minden esetben meg kell vizsgálni:

- Ellenfélerősség.
- Támadójáték változása.
- Védekezés változása.
- Helyzetkihasználás.
- Taktikai mutatók.
- Terhelés.

A cél nem pusztán az együttjárások felsorolása, hanem az adott kilengés részletes, adatvezérelt magyarázata.

### 2.6. Fejezet végterméke

- Csapatonkénti teljesítménydiagnózis.
- A legfontosabb magyarázó változók azonosítása.
- Regressziós eredmények.
- Esettanulmányok.

---

# III. FEJEZET – Trendek, fordulópontok és előrejelzés

## Alapkérdés

A megfigyelt teljesítményváltozás átmeneti kilengés vagy tartós trendforduló?

### 3.1. Teljesítménytrendek

Kutatási kérdések:

- Mely csapatok mutatnak javuló vagy romló tendenciát?
- Mikor következett be jelentős teljesítményforduló?
- A játékminőség változása megelőzi az eredményesség változását?
- Mely csapatoknál látható tartós teljesítményromlás vagy javulás?

Módszerek:

- Rolling 5 mérkőzéses átlag.
- Rolling 10 mérkőzéses átlag.
- Exponenciálisan súlyozott mozgóátlag (EWMA).
- Lineáris trendek.
- Strukturális töréspontok (Change Point Detection).

Vizsgált változók:

- Points per Match.
- xG Diff.
- Goal Difference.
- xPTS_Poisson.

### 3.2. Idősoros elemzés és ARIMA

Kutatási kérdések:

- Mennyire jelezhető előre a csapatok következő időszakbeli teljesítménye?
- Mennyire tartós egy pozitív vagy negatív formahullám?
- Vannak-e ismétlődő mintázatok?
- Milyen gyorsan tér vissza egy csapat a korábbi teljesítményszintjéhez?

Vizsgált változók:

- Points per Match.
- xG Diff.
- Goal Difference.
- xPTS_Poisson.

Módszerek:

- ARIMA.
- Exponenciális simítás.
- Naiv előrejelzési benchmark.
- Rolling-origin backtesting.
- MAE és RMSE.

Fontos módszertani megkötés:

A havi megfigyelések száma egyetlen idényben túl alacsony komplex idősoros modellezéshez.

Ezért az ARIMA-t mérkőzésszintű idősorokon kell vizsgálni. A havi bontás elsősorban a prezentáció és a leíró elemzés eszköze.

A modellek teljesítményét időrendi teszteléssel kell értékelni. Véletlenszerű train-test split nem használható.

### 3.3. Volatilitás és előrejelezhetőség

Kutatási kérdések:

- A stabil csapatok teljesítménye jobban előrejelezhető?
- A magasabb volatilitás csökkenti a következő mérkőzések eredményességének előrejelezhetőségét?
- A volatilitás növekedése jelezhet-e későbbi visszaesést?
- Mely csapatok teljesítménye tér vissza gyorsabban az átlagos szintjére?

Módszerek:

- Rolling 5 Volatility.
- Rolling 10 Volatility.
- Előrejelzési hibák és volatilitás kapcsolata.
- Csapatonkénti összehasonlítás.

### 3.4. Fejezet végterméke

- Csapatonkénti trenddiagnózis.
- Fordulópontok azonosítása.
- Rövid távú előrejelzések.
- Modell-összehasonlítás.
- Volatilitás és előrejelezhetőség kapcsolatának bemutatása.

---

# 6. Módszertani és technikai követelmények

## 6.1. Adattisztítás

A feldolgozás előtt ellenőrizni kell:

- Hiányzó értékek.
- Duplikált mérkőzések.
- Csapatnevek egységessége.
- Dátumok és fordulók helyessége.
- Hazai és vendégoldali rekordok konzisztenciája.
- A két csapat mérkőzésadatainak egyezése.

Az adatbázisban minden mérkőzéshez pontosan két csapatoldali rekord tartozzon.

## 6.2. Aggregáció

A havi elemzésekben minden csapat minden hónapjára számítani kell:

- Mérkőzésszám.
- Összes pont.
- Pont/meccs.
- Lőtt és kapott gól/meccs.
- xG For és Against átlag.
- xG-diff.
- xGOT-diff.
- xPV-diff.
- xPTS_Poisson.
- Taktikai mutatók átlaga.
- Volatilitási mutatók.

A hónapok eltérő mérkőzésszáma miatt az összehasonlítás elsődlegesen per meccs alapon történjen.

## 6.3. Statisztikai követelmények

- Korreláció nem jelent oksági kapcsolatot.
- A regresszióknál figyelembe kell venni a hazai pályát, az ellenfélerősséget és a terhelést.
- Kis elemszám esetén kerülni kell a túl sok magyarázó változót.
- A standard hibákat és bizonytalanságot megfelelően kell kezelni.
- A havi eredmények értelmezésénél mindig jelezni kell a mérkőzésszámot.
- Az összes időbeli változó számításánál kerülni kell a jövőbeli információk felhasználását (data leakage).

---

# 7. Elvárt projektstruktúra

A kód legyen moduláris és újrafuttatható.

Javasolt struktúra:

```text
project/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── output/
│
├── src/
│   ├── data_loader.py
│   ├── data_validation.py
│   ├── feature_engineering.py
│   ├── opponent_strength.py
│   ├── volatility.py
│   ├── monthly_analysis.py
│   ├── explanatory_analysis.py
│   ├── time_series.py
│   └── visualization.py
│
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   ├── 02_monthly_performance.ipynb
│   ├── 03_explanatory_analysis.ipynb
│   └── 04_trends_forecasting.ipynb
│
├── reports/
│
├── config/
│
└── README.md
```

A pontos technológiai stack a meglévő környezethez igazítható. Python használata javasolt, elsősorban pandas, numpy, scipy, statsmodels, scikit-learn, matplotlib és seaborn könyvtárakkal.

---

# 8. Megvalósítási sorrend

A fejlesztést ne az összes elemzés egyidejű elkészítésével kezdjük.

### 1. fázis – Adatbázis és feature engineering

- Adatok beolvasása.
- Adattisztítás.
- xPTS_Poisson számítása.
- Hatékonysági mutatók számítása.
- Ellenfélerősségi változók számítása.
- Terhelési változók számítása.
- Rolling mutatók és volatilitás számítása.

### 2. fázis – Havi teljesítményelemzés

- Havi aggregáció.
- Rangsorok.
- Heatmapek.
- Csapatonkénti grafikonok.
- Volatilitási elemzés.

### 3. fázis – Magyarázó elemzés

- Ellenfélerősség hatása.
- Támadó- és védekezőmutatók elemzése.
- Taktikai összefüggések.
- Regressziók.
- Esettanulmányok.

### 4. fázis – Trendek és előrejelzés

- Rolling trendek.
- Change point detection.
- ARIMA.
- Modell-összehasonlítás.
- Backtesting.

---

# 9. A projekt végső célja

A projekt végére minden NB I-es csapatról választ kell tudni adni az alábbi kérdésekre:

1. Mennyire volt eredményes az idény során?
2. Mely hónapokban teljesített a legjobban és legrosszabbul?
3. Mennyire stabil vagy volatilis a teljesítménye?
4. A tényleges eredményesség mennyire tükrözi a mögöttes játékminőséget?
5. Milyen szerepet játszott az ellenfelek erőssége?
6. A támadójáték vagy a védekezés változása magyarázza inkább az eredményesség változását?
7. Milyen taktikai változások figyelhetők meg?
8. Melyek voltak az idény legfontosabb fordulópontjai?
9. Tartós trendről vagy átmeneti kilengésről beszélhetünk?
10. Mennyire előrejelezhető a csapat következő időszakbeli teljesítménye?

**A legfontosabb elv:** az elemzés ne pusztán statisztikai dashboard legyen, hanem adatvezérelt magyarázatot adjon az NB I-es csapatok idényen belüli teljesítményváltozásaira.

A leíró statisztikák, az összefüggések feltárása és az előrejelzés egymásra épülő, de külön értelmezhető elemzési rétegek legyenek.