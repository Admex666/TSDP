# Replay Parser Evaluation (2026 UE5 Replays)

**Date:** 2026-12-23
**Tested Replays:**
- `UnsavedReplay-2026.05.17-20.21.28.replay` (14.73 MB, `++Fortnite+Release-40.40`, `Playlist_NoBuildBR_Duo`, `/Hera_Map/Maps/Hera_Terrain`, `19m 26.8s`)
- `UnsavedReplay-2026.06.12-20.38.50.replay` (2.42 MB, `++Fortnite+Release-41.00`, `Playlist_NoBuildBR_Duo`, `/Hera_Map/Maps/Hera_V2_Terrain`, `3m 17.7s`)
- `UnsavedReplay-2026.04.09-20.29.09.replay` (21.18 MB, `++Fortnite+Release-40.10`, `Playlist_NoBuildBR_Trio`, `/Hera_Map/Maps/Hera_Terrain`, `25m 50.0s`)

## 1. `fortnite-replay-analysis@2.0.0` (Node.js)
- **Status:** Verified working on 2026-05-17 replay (`1.72 s` parse time on Node `v22.20.0`).
- **What it extracts:**
  - Match metadata (`GameData`, `Info`, `Header`), `TeamData`, `PlayerData`, `processedPlayerInfo` (`aliveTime`, `Placement`, `Kills`, `TeamKills`), `processedPlacementInfo`.
  - Replay-owner summary `Stats` (`Accuracy`, `WeaponDamage`, `DamageToPlayers`, `DamageTaken`, `DamageToStructures`, `MaterialsGathered`, `MaterialsUsed`, `TotalTraveled`, `Revives`, `Assists`).
  - `KillFeed` & `Eliminations` with timestamps, `Distance`, `DeathLocation` (`X, Y, Z`), `IsDowned`/`IsRevived`, `DeathCause`/`GunType`, and `DeathTags`.
- **Gaps:** `Locations` is `[]`, `MapData.SafeZones` is `[]`, no per-weapon shots/hits, no fight TTK/damage events, no non-owner combat telemetry.

## 2. `Cristiano3120/MoreFortniteReplayDecompression` `3.6.0` + `OozSharp` (.NET 10.0)
- **Status:** Verified working on `.NET 10.0.405` across `Release-40.10`, `40.40`, and `41.00` (`1.06 s` – `4.65 s` per replay).
- **Newly unlocked data (vs Node parser):**
  - **Trajectories & Movement States (`Positions`, `Movement`, `TimeInAir`):**
    - `2026-05-17`: `14/21` human players (`3604` samples), `10/105` bots (`292` samples); `43,253` raw `PlayerPawn` movement events.
    - `2026-04-09`: `18/18` human players (`7237` samples), `69/96` bots (`2218` samples).
    - Includes `Location`, `Velocity`, `Rotation`, `Speed`, and `Flags` (`Skydiving`, `SkydivingFromBus`, `Gliding`, `GliderRedeploy`, `SkydivingFromLaunchPad`, `Sprinting`, `Crouched`, `Targeting`, `Jumping`, `SlopeSliding`, `Downed`, `InStorm`, `WaterJump`, `WaterSprintBoost`, `WeaponHolstered`, `PlayingEmote`).
    - *Caveat:* When `MatchStartTime` is `None` (observed on `2026-05-17`), `DistanceTraveled` reports `0.0 m` even though `Positions` contains the full trajectory (`~5661.5 m` raw 2D distance for owner). Compute distance directly from `Positions` rather than relying solely on `DistanceTraveled`.
  - **Storm / SafeZones (`StormPhases`, `TimeInStorm`, `StormDamageTaken`):**
    - Full `StormPhases` (`FromCenter`, `FromRadius`, `ToCenter`, `ToRadius`, `StartT`, `EndT`): 8 phases on `2026-05-17`, 4 on `2026-04-09`, 1 on `2026-06-12`.
  - **Per-Player & Per-Weapon Combat Telemetry (`ShotsFired`, `WeaponShots`, `DamageDealtEvents`, `EquippedWeapons`):**
    - Not limited to replay owner — covers all human players within network relevancy (`14/21` on `2026-05-17`, `14/18` on `2026-04-09`).
    - `DamageDealtEvents` includes `T`, `Attacker`, `Victim`, `Amount`, `IsCritical`, `IsShield`, `IsFatal`, `Weapon`, `WeaponItem`, `WeaponRarity`, `SecondsSinceWeaponChange`, `VictimWasDowned`, `IsDuringKnockProtection`.
  - **Fight-Level Aggregates (`Fights`, `AverageTimeToKnock`, `AverageTimeToKill`, `Knocks`, `Assists`):**
    - `86` fights on `2026-05-17`, `136` fights on `2026-04-09`, with `Start`, `End`, `Duration`, `FirstHitDealt`, `DamageDealt`, `DamageTaken`, `Outcome`, `TimeToKnock`, `TimeToKill`.
  - **Health Timeline & Map Objects:**
    - `HealthTimeline` (`T`, `Health`, `Shield`) populated primarily for owner + teammates.
    - Raw `Timeline` / `ChannelsOpened` exposes `AthenaAircraft_C`, `SafeZoneIndicator_C`, vehicles (`Valet_*`), supply drops, vending machines, chests, and `FortPickupAthena`.
- **Operational Caveat:**
  - All 3 tested replays were Zero Build (`Playlist_NoBuildBR_*`), so `Builds=0, Edits=0` (expected).
  - Running `ReplayExporter.ReadMetadata` across all ~100 files in `Saved\Demos` hung on a file (`548s` CPU), so batch processing should use per-file timeouts and error isolation.
