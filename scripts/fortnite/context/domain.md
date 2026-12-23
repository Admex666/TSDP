# Domain Glossary: Fortnite Sports Analytics

## Core Entities
- **Match:** A single Battle Royale / Zero Build match recorded in a `.replay` file.
- **Replay Owner:** The local player whose client recorded the replay (`IsReplayOwner == true`). Has complete end-of-match Epic stats and full-match trajectory.
- **Human Player vs. Bot:** Humans (`IsBot == false`) vs. AI Phoebe bots (`IsBot == true`). Bots inflate lobby kill/damage totals if not filtered in skill analytics.
- **Network Relevancy Bubble:** The ~300–500 m spatial radius around the Replay Owner within which the Fortnite server replicates detailed pawn positions, weapon swaps, shots, and hit events. Players outside this bubble still appear in global `killfeed` and `players` summary records.
- **Storm Phase:** A shrinking circular zone (`FromCenter/FromRadius -> ToCenter/ToRadius`) over `[start_t, end_t]`.
- **Fight:** A tracked combat exchange between two players with start/end timestamps, damage/hits exchanged, outcome (`Won`, `Lost`, `Open`), `TimeToKnock`, and `TimeToKill`.

## Units & Coordinates
- **World Coordinates (`x, y, z`):** Unreal Engine centimeters (`cm`); divide by `100.0` for meters (`m`).
- **Timestamps (`t`):** Seconds since replay start.
- **Speed (`speed_ms`):** Meters per second (`m/s`).
