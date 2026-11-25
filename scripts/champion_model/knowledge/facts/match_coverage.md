# 📅 Fact: Mérkőzés Lefedettség és Szezonális Áttekintés

Ez a dokumentum a Champion Model adatbázisában nyilvántartott mérkőzések időbeli terjedelmét, teljességét és felosztását rögzíti.

---

## 1. Időbeli Lefedettség Összefoglaló

A modell teljes lefedettséggel rendelkezik a magyar labdarúgó első osztály (NB I) 12 csapatos érájáról:

```
[2015/16] ─────── 11 lezárt szezon (2178 meccs) ───────> [2024/25] ──> [2025/26 (2026)]
                                                                       ├─ 34 lejátszott
                                                                       └─ 164 hátralévő
```

- **Történelmi archívum (2015/16 – 2024/25):** 11 szezon $\times$ 198 mérkőzés = **2 178 mérkőzés** (100% lezárt, validált eredményekkel és statisztikákkal).
- **Aktuális szezon (2025/26 - kód: 2026):** Összesen 198 tervezett mérkőzés:
  - **Lejátszott mérkőzések:** **34 mérkőzés** (2026.07.24 – 2026.08.30 között, 1–6. fordulókból).
  - **Hátralévő mérkőzések:** **164 mérkőzés** (2026.09.03 – 2027.05.22 között, a 33. fordulóig bezárólag rögzített hivatalos MLSZ sorsolás alapján).

---

## 2. NB I Versenyrendszeri Jellemzők

1. **Csapatok száma:** 12 csapat versenyez körverseny rendszerben.
2. **Fordulók száma:** 33 mérkőzésnap (minden csapat háromszor találkozik mindenkivel, $3 \times 11 = 33$ forduló, fordulónként 6 mérkőzés, szezononként $33 \times 6 = 198$ mérkőzés).
3. **Pályaválasztói jog:** A harmadik körben a pályaválasztás az előző szezon helyezései alapján aszimmetrikus.
4. **Bajnoki cím és kiesés:**
   - 1. hely: Bajnok (Bajnokok Ligája selejtező)
   - 2-4. hely: Európai kupaindulás (Konferencia Liga selejtező / Magyar Kupa győztestől függően)
   - 11-12. hely: Kiesés az NB II-be.

---

## 3. Aktuális 2025/26-os Szezon Státusz (Snapshot)

- **Aktuális forduló:** 6. forduló után (részlegesen halasztott meccsek a nemzetközi kupaselejtezők miatt).
- **Lejátszott:** 34 mérkőzés.
- **Hátralévő:** 164 sorsolt párharc.
- **Felhasználás a szimulációkban:**
  - A 34 mérkőzés tényleges pontjai alkotják a bázistáblát.
  - A hátralévő 164 mérkőzést a `FullScorelineEngine` és a `DynamicDixonColesEngine` Monte Carlo szimulációi generálják le $N=3\,000 - 10\,000$ futással a végső tabellapozíciók megbecsléséhez.
