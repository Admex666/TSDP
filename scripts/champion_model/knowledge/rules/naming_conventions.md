# 📏 Rule: Csapatnevek Kanonizálása és Névkonvenciók

Ez a dokumentum rögzíti az adatbázisban, a kódban, a webes felületeken és a vizualizációkban kötelezően alkalmazandó csapatnév-konvenciókat.

---

## 1. Alapelv: Egyetlen Kanonikus Alak

Minden magyar klubnak kizárólag **egyetlen kanonikus neve** létezhet a rendszer adatbázisaiban és az elemzésekben. Tilos azonos klubot különböző neveken (pl. korábbi szponzori nevek szerint) tárolni az idősorban, mivel ez széttörné a Dixon-Coles támadó/védő paraméterek és az Elo ratingek folytonosságát.

---

## 2. Kanonikus Névtérkép (Inviolable Mapping)

Minden adatkinyeréskor (`scrapers/`), adatbetöltéskor (`data/`) és felületi megjelenítéskor az alábbi kanonikus neveket **kötelező** használni:

| Nyers / Korábbi alak | Tiltott változatok | **Kanonikus Név** | Rövidítés |
| :--- | :--- | :--- | :--- |
| Videoton, Vidi, MOL Vidi | Videoton FC, MOL Fehérvár FC | **Fehérvár FC** | `FEHERVAR` |
| Győr, Győri ETO, ETO FC Győr | ETO FC Györ, Győri ETO FC | **ETO FC** | `ETO` |
| Puskás Akadémia, Felcsút | Puskas Academy, Puskas Akademia | **Puskás Akadémia FC** | `PUSKAS` |
| Kispest, Honvéd | Kispest–Honvéd FC, Honved FC | **Budapest Honvéd FC** | `HONVED` |
| Debrecen, Loki | Debreceni VSC-TEVA | **Debreceni VSC** | `DVSC` |
| Fradi, Ferencváros | Ferencvaros, FTC-Rail Cargo | **Ferencvárosi TC** | `FTC` |
| Újpest, Dózsa | Ujpest, Újpest FC Kft. | **Újpest FC** | `UJPEST` |
| DVTK, Diósgyőr | Diosgyor | **Diósgyőri VTK** | `DVTK` |
| ZTE, Zalaegerszeg | Zalaegerszegi TE | **Zalaegerszegi TE FC** | `ZTE` |
| KTE, Kecskemét | Kecskemet | **Kecskeméti TE** | `KTE` |
| Mezőkövesd | Mezokovesd, Mezőkövesd Zsóry | **Mezőkövesd Zsóry FC** | `MEZOKOVESD` |
| Nyíregyháza, Szpari | Nyiregyhaza | **Nyíregyháza Spartacus** | `NYIREGYHAZA` |
| Paks | Paksi SE | **Paksi FC** | `PAKS` |
| MTK | MTK Hungária | **MTK Budapest** | `MTK` |
| Kisvárda | Kisvarda Master Good | **Kisvárda FC** | `KISVARDA` |
| Vasas | Vasas SC | **Vasas FC** | `VASAS` |
| Haladás, Szombathely | Szombathelyi Swietelsky Haladás | **Szombathelyi Haladás** | `HALADAS` |
| Gyirmót | Gyirmot | **Gyirmót FC Győr** | `GYIRMOT` |
| Békéscsaba | Bekescsaba, Békéscsaba 1912 Elöre SE | **Békéscsaba 1912 Előre** | `BEKESCSABA` |
| Budafok | Budafoki LC | **Budafoki MTE** | `BUDAFOK` |
| Kaposvár | Kaposvári Rákóczi | **Kaposvári Rákóczi FC** | `KAPOSVAR` |
| Balmazújváros | Balmazújváros FC | **Balmazújváros Sport Kft.** | `BALMAZ` |
| Kazincbarcika | Barcika | **Kazincbarcikai SC** | `KBARCIKA` |

---

## 3. MLSZ Nyelvi és Stilisztikai Szabályzat

A `skill-mlsz-design-guard` előírásainak megfelelően:
- **TILOS** a *"meccs"* szó használata hivatalos jelentésekben, felületeken és ábrákon. Helyette kötelező a **"mérkőzés"**, **"találkozó"**, **"összecsapás"** vagy **"párharc"** kifejezések alkalmazása.
- A táblázatokban és grafikonokon a csapatnevek nem vághatók le csúnyán (pl. "Ferencvá..." tilos); ha a hely szűkös, a hivatalos 3-4 betűs rövidítést (`FTC`, `DVSC`, `DVTK`) kell használni.
