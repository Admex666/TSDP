# **Fortnite adatelemzés – eddigi beszélgetés összefoglalója**

A beszélgetés során azt vizsgáltuk, hogyan lehetne a Fortnite-ot **sportadatelemzői szemlélettel, statisztikai és gépi tanulási módszerekkel elemezni**.

A fő gondolat az volt, hogy a hagyományos játékosstatisztikák helyett érdemes lenne mélyebb teljesítmény- és döntéselemzési modelleket építeni.

## **1. Milyen adatokat lehet elemezni?**

A Fortnite rengeteg különböző elemzési lehetőséget kínál:

- **Játékosteljesítmény:** K/D, win rate, damage per game, placement.
- **Mechanikai teljesítmény:** aim accuracy, build efficiency, edit speed.
- **Taktikai döntések:** rotációk, pozicionálás, loot útvonalak.
- **Harcok:** fight selection, fight outcome, fegyverhasználat.
- **Játékkörnyezet:** storm, zone positioning, ellenfelek viselkedése.
- **Meta:** fegyverek és stratégiák eredményessége, patch-ek hatása.

## **2. Sportadatelemzési párhuzamok**

A futballban használt módszerek egy része jól átültethető Fortnite-ra.

| Futballanalitika     | Fortnite-analitika                     |
| -------------------- | -------------------------------------- |
| xG                   | Expected Placement / Expected Survival |
| xT                   | Positioning Value / Survival Value     |
| Player Tracking      | Player Position Tracking               |
| Taktikai rotációk    | Map Rotations                          |
| Ellenfélelemzés      | Opponent Scouting                      |
| Presszinghatékonyság | Fight Selection Efficiency             |
| Játékosprofilozás    | Playstyle Clustering                   |

A legérdekesebb párhuzam talán az, hogy nemcsak az eredményt, hanem az eredményhez vezető döntéseket is lehetne vizsgálni.

## **3. Honnan lehet adatot szerezni?**

Három fő adatforrást azonosítottunk:

**A. Tracker Network / Fortnite Tracker**

- Játékosstatisztikák.
- Match history.
- Leaderboardok.
- Korlátozott API-lehetőségek.

**B. Replay fájlok**

- A legígéretesebb adatforrás a részletes elemzéshez.
- Játékospozíciók.
- Kill- és damage-események.
- Zone-mozgások.
- Egyéb játékbeli események és állapotváltozások.

**C. Közösségi datasetek**

- Kaggle.
- GitHub.
- Különböző Fortnite match datasetek.

Ezek elsősorban az első modellek prototípusainak elkészítésére lehetnek alkalmasak.

## **4. Replay parser-ek**

Külön kitértünk arra, hogyan lehetne a replay fájlokból strukturált adatokat előállítani.

Azonosított parser-irányok:

- Python-alapú Fortnite replay parserek.
- Node.js-alapú parserek.
- Általános Unreal Engine replay parserek.
- Reverse engineering projektek.

A tervezett adatfeldolgozási folyamat:

**Fortnite Replay (.replay)**

**Replay Parser**

**JSON / DataFrame**

**Feature Engineering**

**ML modellek és teljesítményelemzés**

Fontos megjegyzés: konkrét, jelenleg működő GitHub parser-repozitóriumot még nem ellenőriztünk. Az eddig említett parser-kategóriák tehát kutatási irányok, nem validált eszközajánlások.

## **5. Felmerült ML-modellek és elemzési projektek**

Ezeket tartottuk különösen érdekesnek:

| Modell / projekt       | Mit vizsgálna?                                                            |
| ---------------------- | ------------------------------------------------------------------------- |
| Expected Placement     | Mekkora helyezés várható az aktuális teljesítmény és körülmények alapján? |
| Win Probability        | Mekkora a győzelmi esély egy adott szituációban?                          |
| Fight Outcome Model    | Milyen tényezők befolyásolják egy harc megnyerését?                       |
| Rotation Clustering    | Milyen jellemző rotációs mintázatok léteznek?                             |
| Survival Model         | Milyen tényezők növelik a túlélés valószínűségét?                         |
| Zone Positioning Model | Mennyire előnyös egy adott pozíció a zónához képest?                      |
| Playstyle Clustering   | Milyen játékstílusok különíthetők el?                                     |

## **6. A legfontosabb elemzési szemlélet**

A beszélgetés egyik központi gondolata:

**Ne pusztán azt vizsgáljuk, hogy egy játékos milyen eredményt ért el, hanem azt is, hogy az adott eredmény milyen döntésekből és körülményekből következett.**

Például:

- Nemcsak a killek számát, hanem a fightok megválasztásának hatékonyságát.
- Nemcsak a placementet, hanem a várható placementhez képesti teljesítményt.
- Nemcsak a megtett útvonalat, hanem a rotáció minőségét.
- Nemcsak a győzelmet, hanem az ahhoz vezető döntések értékét.

## **7. Hol tartunk most, és mi lenne a következő lépés?**



Koncepció kialakítva

Adatforrás-validálás hátravan



A következő logikus lépés szerintem nem rögtön az ML-modellek fejlesztése, hanem az adatforrások feltérképezése.

Én ezt a sorrendet javasolnám:

1. **Replay parser kutatás:** konkrét, működő GitHub-projektek felkutatása és tesztelése.
2. **Adatstruktúra feltérképezése:** pontosan milyen változók és események nyerhetők ki?
3. **Dataset kialakítása:** meccs-, játékos-, esemény- és pozíciószintű táblák.
4. **Első modell:** Expected Placement vagy Win Probability.
5. **Taktikai elemzések:** rotációk, pozicionálás, harci döntések.

**A végső cél:** egy olyan Fortnite Performance Analytics rendszer kialakítása, amely a hagyományos statisztikákon túl képes a játékosok teljesítményét, döntéseit és taktikai viselkedését is objektíven értékelni.