# Data Schema Specification (`data/parquet/*.parquet` & `data/fortnite.duckdb`)

All 13 tables share `match_id` (derived deterministically from the `.replay` filename stem, e.g. `UnsavedReplay-2026.05.17-20.21.28`) as the primary join key.
Unless suffixed `_m`, spatial coordinates (`x`, `y`, `z`, `from_x`, `from_y`, `from_radius`, etc.) are in **Unreal Engine centimeters (`cm`)** (`100 cm = 1 m`). Timestamps (`t`, `start_t`, `end_t`, `death_time`) are in **seconds** relative to replay start.

---

## 1. `matches` (`matches.parquet`)
**Grain:** 1 row per successfully parsed `.replay` file. **PK:** `match_id`.

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `match_id` | `string` | Unique replay identifier (filename stem). |
| `file_name` | `string` | Original `.replay` filename. |
| `file_size_bytes` | `int64` | Replay file size in bytes. |
| `recorded_at_utc` | `string` | Replay recording timestamp (`Metadata.RecordedAt`). |
| `match_started_utc` | `string` | UTC match start (`Metadata.MatchStartedUtc`). |
| `fortnite_version` | `string` | Client build branch (e.g., `++Fortnite+Release-40.40`). |
| `playlist` | `string` | Playlist ID (e.g., `Playlist_NoBuildBR_Duo`). |
| `is_zero_build` | `bool` | `true` if playlist or gameplay modifiers indicate Zero Build. |
| `team_size` | `int32` | Nominal team size (`GameData.TeamSize`). |
| `is_tournament` | `bool` | Tournament match flag. |
| `tournament_code` | `string` | Tournament code name (nullable). |
| `tournament_round` | `string` | Tournament round (nullable). |
| `map_name` | `string` | Map asset path (e.g., `/Hera_Map/Maps/Hera_Terrain`). |
| `is_server_replay` | `bool` | `true` for server replay, `false` for client replay. |
| `game_session_id` | `string` | Epic session GUID (nullable). |
| `length_ms` | `int64` | Replay length in milliseconds. |
| `length_sec` | `float64` | Replay length in seconds. |
| `match_start_time` | `float64` | Battle bus / match start time in replay seconds (nullable). |
| `match_end_time` | `float64` | Match end time in replay seconds (nullable). |
| `max_players` | `int32` | Lobby capacity (`GameData.MaxPlayers`). |
| `total_teams_data` | `int32` | Count of entries in `TeamData`. |
| `total_players_data` | `int32` | Count of entries in `PlayerData`. |
| `human_count` | `int32` | Count of human players (`IsBot == false`). |
| `bot_count` | `int32` | Count of bots (`IsBot == true`). |
| `winning_team` | `int32` | Winning `TeamIndex` (nullable). |
| `winning_player_ids_json` | `string` | JSON array of winning player IDs. |
| `active_modifiers_json` | `string` | JSON array of `ActiveGameplayModifiers`. |
| `owner_player_uid` | `string` | `player_uid` of replay owner. |
| `owner_name` | `string` | Replay owner display name. |
| `owner_team_index` | `int32` | Replay owner team index (nullable). |
| `owner_placement` | `int32` | Replay owner final placement (nullable). |
| `owner_kills` | `int32` | Replay owner kills (nullable). |
| `owner_team_kills` | `int32` | Replay owner team kills (nullable). |
| `owner_epic_accuracy` | `float64` | End-of-match Epic accuracy `[0..1]` (nullable). |
| `owner_epic_dmg_to_players` | `int64` | End-of-match Epic damage to players (nullable). |
| `owner_epic_dmg_taken` | `int64` | End-of-match Epic damage taken (nullable). |
| `owner_epic_dmg_to_structures` | `int64` | End-of-match Epic damage to structures (nullable). |
| `owner_epic_assists` | `int32` | End-of-match Epic assists (nullable). |
| `owner_epic_revives` | `int32` | End-of-match Epic revives (nullable). |
| `owner_epic_materials_gathered` | `int64` | End-of-match materials gathered (nullable). |
| `owner_epic_materials_used` | `int64` | End-of-match materials used (nullable). |
| `owner_epic_total_traveled` | `int64` | End-of-match Epic `TotalTraveled` (nullable). |
| `storm_phase_count` | `int32` | Number of captured storm phases. |
| `fight_count` | `int32` | Total tracked fight records (humans). |
| `position_sample_count` | `int32` | Total captured position samples across all actors. |
| `parse_time_ms` | `float64` | `.NET` parse duration in ms. |

---

## 2. `players` (`players.parquet`)
**Grain:** 1 row per player/bot per match. **PK:** `(match_id, player_uid)`.

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `match_id` | `string` | FK to `matches.match_id`. |
| `player_uid` | `string` | Canonical UID within match (`epic_id`, else `bot_{bot_id}`, else `actor_{id}_ch_{channel}`). |
| `actor_id` | `int32` | Replay actor ID (nullable). |
| `channel` | `int32` | Network channel index. |
| `epic_id` | `string` | Epic account ID (nullable). |
| `bot_id` | `string` | Bot ID (nullable). |
| `name` | `string` | Resolved player/bot name. |
| `is_bot` | `bool` | `true` for AI/Phoebe bot. |
| `is_replay_owner` | `bool` | `true` for replay recorder. |
| `team_index` | `int32` | Team index (nullable). |
| `placement` | `int32` | Final team/player placement (nullable). |
| `kills` | `int32` | Final eliminations (nullable). |
| `team_kills` | `int32` | Final team eliminations (nullable). |
| `knocks` | `int32` | Tracked knocks dealt. |
| `eliminations` | `int32` | Tracked elimination events dealt. |
| `eliminations_before_death` | `int32` | Eliminations prior to own death. |
| `unique_eliminations` | `int32` | Distinct eliminated opponents. |
| `assists` | `int32` | Tracked assists. |
| `deaths` | `int32` | Tracked death count. |
| `is_eliminated` | `bool` | Whether player was eliminated. |
| `death_time` | `float64` | Death timestamp in seconds (nullable). |
| `time_alive` | `float64` | Time survived in seconds (nullable). |
| `death_cause` | `int32` | Numeric `DeathCause` enum (nullable). |
| `death_circumstance` | `int32` | Numeric `DeathCircumstance` enum (nullable). |
| `death_x`, `death_y`, `death_z` | `float64` | Death coordinates in `cm` (nullable). |
| `death_tags_json` | `string` | JSON array of gameplay death tags. |
| `platform` | `string` | Player platform (`WIN`, `PS5`, `XBL`, etc., nullable). |
| `level` | `int32` | Account/season level (nullable). |
| `is_party_leader` | `bool` | Party leader flag (nullable). |
| `has_thanked_bus_driver` | `bool` | Thanked bus driver flag (nullable). |
| `disconnected` | `bool` | Disconnected flag (nullable). |
| `reboot_counter` | `int32` | Times rebooted (nullable). |
| `max_health`, `max_shield` | `float64` | Peak health / shield observed. |
| `final_health`, `final_shield` | `float64` | Final health / shield observed. |
| `min_health` | `float64` | Minimum health observed. |
| `health_lost` | `float64` | Total health lost. |
| `health_healed`, `shield_healed` | `float64` | Total health / shield restored. |
| `damage_dealt` | `float64` | Total player damage dealt. |
| `projectile_damage_dealt` | `float64` | Projectile damage dealt. |
| `damage_dealt_without_overkill` | `float64` | Non-overkill damage dealt. |
| `overkill_damage` | `float64` | Overkill damage dealt. |
| `damage_dealt_to_structures` | `float64` | Structure damage dealt. |
| `damage_dealt_to_downed` | `float64` | Damage dealt to downed opponents. |
| `damage_taken` | `float64` | Total player damage taken. |
| `projectile_damage_taken` | `float64` | Projectile damage taken. |
| `hits_dealt` | `int32` | Total hits landed. |
| `critical_hits` | `int32` | Critical/headshot hits landed. |
| `shield_hits` | `int32` | Hits against opponent shield. |
| `fatal_hits` | `int32` | Fatal hits landed. |
| `hits_taken` | `int32` | Hits received. |
| `shots_fired` | `int32` | Shots fired (within network relevancy). |
| `accuracy_hits` | `int32` | Accuracy-tracked hits. |
| `accuracy` | `float64` | Parser-computed accuracy (`accuracy_hits / shots_fired`, nullable). |
| `epic_accuracy` | `float64` | Epic end-of-match accuracy (owner only, nullable). |
| `fights_won`, `fights_lost` | `int32` | Fights won / lost count. |
| `avg_time_to_knock`, `fastest_time_to_knock` | `float64` | TTK to knock in seconds (nullable). |
| `avg_time_to_kill`, `fastest_time_to_kill` | `float64` | TTK to elimination in seconds (nullable). |
| `distance_traveled_parser_m` | `float64` | Parser `DistanceTraveled` in meters (can be `0` if `MatchStartTime` is null). |
| `distance_traveled_2d_m` | `float64` | Computed 2D Euclidean distance from `positions` (`cm -> m`). |
| `position_samples` | `int32` | Count of `positions` rows for this player. |
| `time_in_air` | `float64` | Seconds spent airborne. |
| `time_in_storm` | `float64` | Seconds spent in storm. |
| `storm_damage_taken` | `float64` | Storm damage taken. |
| `fall_damage_taken` | `float64` | Fall damage taken. |
| `died_to_fall_damage` | `bool` | Fall-damage death flag. |
| `revived_others`, `got_revived` | `int32` | Revive counts. |
| `rebooted_others`, `got_rebooted` | `int32` | Reboot counts. |
| `builds_count` | `int32` | Count of build pieces placed. |
| `materials_used`, `materials_gathered` | `int32` | Material counts. |
| `edits_count`, `builds_edited`, `builds_edited_ok` | `int32` | Edit counts. |
| `edit_accuracy`, `avg_edit_time` | `float64` | Edit precision and mean edit duration in seconds (nullable). |

---

## 3. `positions` (`positions.parquet`)
**Grain:** 1 row per player movement sample (~1.0 s interval while within network relevancy). **FK:** `(match_id, player_uid)`.

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `match_id`, `player_uid` | `string` | Composite FK to `players`. |
| `is_bot`, `is_replay_owner` | `bool` | Actor role flags for fast filtering. |
| `team_index` | `int32` | Team index (nullable). |
| `t` | `float64` | Timestamp in seconds. |
| `x`, `y`, `z` | `float64` | 3D position in `cm`. |
| `vx`, `vy`, `vz` | `float64` | Velocity vector. |
| `pitch`, `yaw` | `float64` | Facing orientation in degrees. |
| `speed_ms` | `float64` | Speed in m/s (`Movement.Speed`). |
| `flags_raw` | `int32` | Raw bitmask (`MovementFlags`). |
| `flags_str` | `string` | Comma-separated flag names. |
| `is_skydiving`, `is_gliding`, `is_sprinting`, `is_crouched`, `is_targeting`, `is_jumping`, `is_in_storm`, `is_downed`, `is_slope_sliding` | `bool` | Parsed boolean movement state indicators. |

---

## 4. `storm_phases` (`storm_phases.parquet`)
**Grain:** 1 row per storm phase transition. **PK:** `(match_id, phase_index)`.

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `match_id` | `string` | FK to `matches.match_id`. |
| `phase_index` | `int32` | 0-indexed storm phase. |
| `start_t`, `end_t`, `duration_s` | `float64` | Phase shrink start, end, and duration in seconds. |
| `from_x`, `from_y`, `from_z`, `from_radius` | `float64` | Starting storm circle center & radius (`cm`). |
| `to_x`, `to_y`, `to_z`, `to_radius` | `float64` | Target safe zone center & radius (`cm`). |

---

## 5. `fights` (`fights.parquet`)
**Grain:** 1 row per `(match_id, player_uid, fight_idx)` engagement record.

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `match_id` | `string` | FK to `matches.match_id`. |
| `player_uid`, `player_name`, `player_is_bot` | `string`/`bool` | Subject player. |
| `opponent_uid`, `opponent_name`, `opponent_is_bot` | `string`/`bool` | Opponent player (nullable). |
| `start_t`, `end_t`, `duration_s` | `float64` | Fight window in seconds. |
| `is_endgame` | `bool` | Endgame flag. |
| `first_hit_dealt_t` | `float64` | Timestamp of subject's first landed hit (nullable). |
| `damage_dealt`, `damage_taken` | `float64` | Damage exchanged. |
| `hits_dealt`, `hits_taken` | `int32` | Hits exchanged. |
| `knocked_opponent`, `eliminated_opponent`, `was_knocked`, `was_eliminated` | `bool` | Outcome indicators. |
| `outcome` | `string` | `Won`, `Lost`, or `Open`. |
| `time_to_knock`, `time_to_kill` | `float64` | TTK metrics in seconds (nullable). |

---

## 6. `damage_events` (`damage_events.parquet`)
**Grain:** 1 row per hit/damage event dealt (`DamageDealtEvents` + `PreMatchDamageDealtEvents`).

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `match_id` | `string` | FK to `matches.match_id`. |
| `t` | `float64` | Hit timestamp in seconds. |
| `attacker_uid`, `attacker_name`, `attacker_is_bot` | `string`/`bool` | Attacker identity. |
| `victim_uid`, `victim_name`, `victim_is_bot` | `string`/`bool` | Victim identity (nullable). |
| `amount`, `overkill`, `amount_without_overkill` | `float64` | Damage values. |
| `is_critical`, `is_shield`, `is_fatal` | `bool` | Hit flags. |
| `weapon_class`, `weapon_item`, `weapon_rarity` | `string` | Weapon blueprint, item ID, and rarity. |
| `is_projectile_hit` | `bool` | Projectile vs hitscan flag. |
| `seconds_since_weapon_change` | `float64` | Swap-to-shot delay in seconds (nullable). |
| `victim_was_downed`, `is_during_knock_protection` | `bool` | DBNO / knock-protection flags. |
| `seconds_since_victim_knocked` | `float64` | Seconds since knock (nullable). |
| `is_team_damage`, `is_self_damage`, `is_pre_match` | `bool` | Context flags. |

---

## 7. `weapon_stats` (`weapon_stats.parquet`)
**Grain:** 1 row per `(match_id, player_uid, weapon_class, weapon_item, weapon_rarity)`.

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `match_id`, `player_uid` | `string` | FK to `players`. |
| `is_bot` | `bool` | Bot flag. |
| `weapon_class`, `weapon_item`, `weapon_rarity` | `string` | Weapon class, item ID (`WID_*`), rarity. |
| `shots_fired`, `hits` | `int32` | Shots and hits per weapon item. |
| `accuracy` | `float64` | `hits / shots_fired` (nullable). |

---

## 8. `killfeed` (`killfeed.parquet`)
**Grain:** 1 row per `KillFeed` event (knocks, eliminations, revives across the entire lobby).

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `match_id` | `string` | FK to `matches.match_id`. |
| `t` | `float64` | `ReplicatedWorldTimeSecondsDouble` in seconds. |
| `victim_uid`, `victim_name`, `victim_is_bot` | `string`/`bool` | Victim details. |
| `killer_uid`, `killer_name`, `killer_is_bot` | `string`/`bool` | Finisher/downer details (nullable). |
| `distance_m` | `float64` | Elimination distance in meters (`KillFeed.Distance`, nullable). |
| `death_cause`, `death_circumstance` | `int32` | Numeric cause/circumstance enums (nullable). |
| `is_downed`, `is_revived` | `bool` | Knock / revive flags. |
| `x`, `y`, `z` | `float64` | `DeathLocation` in `cm` (nullable). |
| `death_tags_json` | `string` | JSON array of gameplay death tags. |

---

## 9. `health_timeline` (`health_timeline.parquet`)
**Grain:** 1 row per health/shield state change (available primarily for replay owner & teammates).

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `match_id`, `player_uid` | `string` | FK to `players`. |
| `t` | `float64` | Timestamp in seconds. |
| `health`, `shield`, `total_hp` | `float64` | Current HP, Shield, and sum. |

---

## 10. `builds` (`builds.parquet`)
**Grain:** 1 row per placed building piece (`BuildEvent`). Always emitted (0 rows in Zero Build).

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `match_id`, `player_uid` | `string` | FK to `players`. |
| `t` | `float64` | Timestamp in seconds. |
| `material` | `string` | `Wood`, `Stone`, `Metal`, etc. |
| `piece` | `string` | Wall, Floor, Stair, Cone, etc. |
| `x`, `y`, `z` | `float64` | Placement coordinates in `cm`. |

---

## 11. `edits` (`edits.parquet`)
**Grain:** 1 row per edit action (`EditEvent`). Always emitted (0 rows in Zero Build).

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `match_id`, `player_uid` | `string` | FK to `players`. |
| `t` | `float64` | Timestamp in seconds. |
| `duration_s` | `float64` | Edit duration in seconds (nullable). |
| `successful` | `bool` | Confirmed vs cancelled edit. |

---

## 12. `map_objects` (`map_objects.parquet`)
**Grain:** 1 row per relevant world actor channel opened (`AthenaAircraft_C`, vehicles, supply drops, vending machines, chests, reboot vans, llamas).

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `match_id` | `string` | FK to `matches.match_id`. |
| `t` | `float64` | First observed timestamp in seconds. |
| `actor_guid` | `int64` | Actor GUID (nullable). |
| `archetype` | `string` | Unreal actor blueprint archetype. |
| `category` | `string` | Normalized category (`Aircraft`, `Vehicle`, `SupplyDrop`, `VendingMachine`, `Chest`, `RebootVan`, `Llama`, `BossVault`, `Other`). |
| `x`, `y`, `z`, `yaw` | `float64` | World position (`cm`) and orientation. |

---

## 13. `ingest_manifest` (`ingest_manifest.parquet`)
**Grain:** 1 row per `.replay` file in the source directory (audit & incremental cache control).

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `match_id` | `string` | Replay filename stem. |
| `file_name`, `file_path` | `string` | Source filename and full path. |
| `file_size_bytes` | `int64` | File size in bytes. |
| `file_mtime_utc` | `string` | File modification timestamp (ISO-8601 UTC). |
| `status` | `string` | `ok`, `error`, or `timeout`. |
| `parse_time_ms` | `float64` | Parse duration in ms (nullable). |
| `error_message` | `string` | Error/timeout details when `status != "ok"` (nullable). |
| `exported_at_utc` | `string` | Pipeline run timestamp (ISO-8601 UTC). |
