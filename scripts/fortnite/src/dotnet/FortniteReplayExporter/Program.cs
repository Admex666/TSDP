using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;
using FortniteReplayReader.Models;
using MoreFortniteReplayDecompression.Export;
using OozSharp;
using MoreFortniteReplayDecompression.Players;
using MoreFortniteReplayDecompression.TimelineEvents;
using Unreal.Core.Models;

namespace FortniteReplayExporter;

internal static class Program
{
    private static readonly string[] MapObjectKeywords =
    [
        "Bus", "Aircraft", "Llama", "Supply", "Caval", "Reboot", "Van",
        "SafeZone", "Vehicle", "Valet", "Vending", "Bunker", "Boss",
        "Vault", "Chest", "Airdrop"
    ];

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = false,
        DefaultIgnoreCondition = JsonIgnoreCondition.Never
    };

    public static int Main(string[] args)
    {
        if (args.Length < 2)
        {
            Console.Error.WriteLine("Usage: FortniteReplayExporter <replayPath> <outJsonPath>");
            return 2;
        }

        string replayPath = args[0];
        string outJsonPath = args[1];

        if (!File.Exists(replayPath))
        {
            Console.Error.WriteLine($"Replay file not found: {replayPath}");
            return 3;
        }

        try
        {
            OozSharpDecompressor.Use();

            var settings = ExportSettings.Full with
            {
                TrackMovementDetails = true,
                PositionInterval = 1.0f
            };

            var sw = Stopwatch.StartNew();
            ReplayExport export = ReplayExporter.Read(replayPath, settings);
            sw.Stop();

            var payload = BuildExportPayload(replayPath, export, sw.Elapsed.TotalMilliseconds);

            string? outDir = Path.GetDirectoryName(Path.GetFullPath(outJsonPath));
            if (!string.IsNullOrEmpty(outDir))
            {
                Directory.CreateDirectory(outDir);
            }

            string tmpPath = outJsonPath + ".tmp";
            using (FileStream fs = File.Create(tmpPath))
            {
                JsonSerializer.Serialize(fs, payload, JsonOptions);
            }
            File.Move(tmpPath, outJsonPath, overwrite: true);

            return 0;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Failed to export {replayPath}: {ex.GetType().Name}: {ex.Message}");
            return 1;
        }
    }

    private static object BuildExportPayload(string replayPath, ReplayExport export, double parseTimeMs)
    {
        var fileInfo = new FileInfo(replayPath);
        var meta = export.Metadata;
        var replay = export.Replay;
        var gameData = replay?.GameData;
        var info = replay?.Info;

        long lengthMs = info is not null && info.LengthInMs > 0
            ? info.LengthInMs
            : (long)Math.Round(meta.Length.TotalMilliseconds);

        var owner = export.ReplayOwner;
        var epicStats = owner?.EpicMatchStats ?? replay?.Stats;

        var channelsOpened = export.ChannelsOpened
            .Where(c => IsRelevantMapObject(c.Archetype))
            .Select(c => new
            {
                T = FiniteOrZero(c.T),
                ActorGuid = c.ActorGuid,
                Archetype = c.Archetype ?? string.Empty,
                Location = SerializeVector(c.Location),
                Yaw = FiniteOrZero(c.Rotation?.Yaw)
            })
            .ToList();

        var stormPhases = export.StormPhases
            .Select(sp => new
            {
                sp.Index,
                StartT = FiniteOrZero(sp.StartT),
                EndT = FiniteOrZero(sp.EndT),
                FromCenter = SerializeVector(sp.FromCenter),
                FromRadius = FiniteOrZero(sp.FromRadius),
                ToCenter = SerializeVector(sp.ToCenter),
                ToRadius = FiniteOrZero(sp.ToRadius)
            })
            .ToList();

        var killFeed = (replay?.KillFeed ?? [])
            .Select(kf => new
            {
                kf.PlayerId,
                kf.PlayerName,
                kf.PlayerIsBot,
                kf.FinisherOrDowner,
                kf.FinisherOrDownerName,
                kf.FinisherOrDownerIsBot,
                ReplicatedWorldTimeSeconds = FiniteOrNull(kf.ReplicatedWorldTimeSeconds),
                ReplicatedWorldTimeSecondsDouble = FiniteOrNull(kf.ReplicatedWorldTimeSecondsDouble),
                Distance = FiniteOrNull(kf.Distance),
                kf.DeathCause,
                kf.DeathCircumstance,
                kf.IsDowned,
                kf.IsRevived,
                DeathLocation = SerializeVectorNullable(kf.DeathLocation),
                DeathTags = kf.DeathTags?.ToList() ?? []
            })
            .ToList();

        return new
        {
            ParseInfo = new
            {
                ReplayPath = replayPath,
                FileName = fileInfo.Name,
                FileSizeBytes = fileInfo.Length,
                ParseTimeMs = Math.Round(parseTimeMs, 2)
            },
            Metadata = new
            {
                RecordedAt = meta.RecordedAt.ToString("O"),
                MatchStartedUtc = meta.MatchStartedUtc?.ToString("O"),
                FortniteVersion = meta.FortniteVersion,
                Playlist = meta.Playlist ?? gameData?.CurrentPlaylist,
                meta.IsTournament,
                meta.TournamentCodeName,
                meta.TournamentRound,
                Map = meta.Map ?? gameData?.MapInfo,
                meta.IsServerReplay,
                GameSessionId = meta.GameSessionId ?? gameData?.GameSessionId,
                LengthMs = lengthMs
            },
            Match = new
            {
                MatchStartTime = FiniteOrNull(export.MatchStartTime),
                MatchEndTime = FiniteOrNull(gameData?.MatchEndTime),
                MaxPlayers = gameData?.MaxPlayers,
                TeamSize = gameData?.TeamSize,
                TotalTeamsData = replay?.TeamData?.Count() ?? 0,
                TotalPlayersData = replay?.PlayerData?.Count() ?? 0,
                WinningTeam = gameData?.WinningTeam is uint wt ? (int?)wt : null,
                WinningPlayerIds = gameData?.WinningPlayerIds?.ToList() ?? [],
                ActiveGameplayModifiers = gameData?.ActiveGameplayModifiers?.ToList() ?? [],
                EpicStats = epicStats is null ? null : new
                {
                    Accuracy = FiniteOrNull(epicStats.Accuracy),
                    DamageToPlayers = (long)epicStats.DamageToPlayers,
                    DamageTaken = (long)epicStats.DamageTaken,
                    DamageToStructures = (long)epicStats.DamageToStructures,
                    Assists = (int)epicStats.Assists,
                    Revives = (int)epicStats.Revives,
                    MaterialsGathered = (long)epicStats.MaterialsGathered,
                    MaterialsUsed = (long)epicStats.MaterialsUsed,
                    TotalTraveled = (long)epicStats.TotalTraveled
                },
                StormPhases = stormPhases,
                KillFeed = killFeed
            },
            ReplayOwner = owner is null ? null : SerializePlayerRef(owner),
            Players = export.Players.Select(SerializePlayerStats).ToList(),
            Bots = export.Bots.Select(SerializePlayerStats).ToList(),
            ChannelsOpened = channelsOpened
        };
    }

    private static bool IsRelevantMapObject(string? archetype)
    {
        if (string.IsNullOrWhiteSpace(archetype))
        {
            return false;
        }

        foreach (string kw in MapObjectKeywords)
        {
            if (archetype.Contains(kw, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }
        return false;
    }

    private static object SerializePlayerRef(PlayerStats p) => new
    {
        Id = p.Id,
        EpicId = p.EpicId ?? p.Data?.EpicId,
        BotId = p.BotId ?? p.Data?.BotId,
        Channel = (int)p.Channel.Value,
        p.Name,
        p.IsBot,
        p.TeamIndex,
        p.Placement,
        Kills = p.Kills is uint k ? (int?)k : null,
        TeamKills = p.TeamKills is uint tk ? (int?)tk : null
    };

    private static object SerializePlayerStats(PlayerStats p)
    {
        var data = p.Data;
        var movement = p.Movement.Count > 0
            ? p.Movement.Select(m => new
            {
                T = FiniteOrZero(m.T),
                Location = SerializeVector(m.Location),
                Velocity = SerializeVector(m.Velocity),
                Pitch = FiniteOrZero(m.Rotation?.Pitch),
                Yaw = FiniteOrZero(m.Rotation?.Yaw),
                Speed = FiniteOrZero(m.Speed),
                FlagsRaw = (int)m.Flags,
                Flags = m.Flags == MovementFlags.None ? string.Empty : m.Flags.ToString()
            }).ToList()
            : p.Positions.Select(pos => new
            {
                T = FiniteOrZero(pos.T),
                Location = SerializeVector(pos.Location),
                Velocity = SerializeVector(null),
                Pitch = 0.0f,
                Yaw = 0.0f,
                Speed = 0.0f,
                FlagsRaw = 0,
                Flags = string.Empty
            }).ToList();

        return new
        {
            Id = p.Id,
            Channel = (int)p.Channel.Value,
            EpicId = p.EpicId ?? data?.EpicId,
            BotId = p.BotId ?? data?.BotId,
            p.Name,
            p.IsBot,
            p.IsReplayOwner,
            p.TeamIndex,
            p.Placement,
            Kills = p.Kills is uint k ? (int?)k : null,
            TeamKills = p.TeamKills is uint tk ? (int?)tk : null,
            p.Knocks,
            p.Eliminations,
            p.EliminationsBeforeDeath,
            p.UniqueEliminations,
            p.Assists,
            p.Deaths,
            p.IsEliminated,
            DeathTime = FiniteOrNull(p.DeathTime),
            TimeAlive = FiniteOrZero(p.TimeAlive),
            Data = data is null ? null : new
            {
                data.DeathCause,
                data.DeathCircumstance,
                DeathLocation = SerializeVectorNullable(data.DeathLocation),
                DeathTags = data.DeathTags?.ToList() ?? [],
                data.Platform,
                Level = data.Level ?? (data.SeasonLevelUIDisplay is uint sl ? (int?)sl : null),
                IsPartyLeader = (bool?)data.IsPartyLeader,
                data.HasThankedBusDriver,
                data.Disconnected,
                RebootCounter = data.RebootCounter is uint rc ? (int?)rc : null
            },
            MaxHealth = FiniteOrZero(p.MaxHealth),
            MaxShield = FiniteOrZero(p.MaxShield),
            FinalHealth = FiniteOrNull(p.FinalHealth),
            FinalShield = FiniteOrNull(p.FinalShield),
            MinHealth = FiniteOrNull(p.MinHealth),
            HealthLost = FiniteOrZero(p.HealthLost),
            HealthHealed = FiniteOrZero(p.HealthHealed),
            ShieldHealed = FiniteOrZero(p.ShieldHealed),
            DamageDealt = FiniteOrZero(p.DamageDealt),
            ProjectileDamageDealt = FiniteOrZero(p.ProjectileDamageDealt),
            DamageDealtWithoutOverkill = FiniteOrNull(p.DamageDealtWithoutOverkill),
            OverkillDamage = FiniteOrNull(p.OverkillDamage),
            DamageDealtToStructures = FiniteOrZero(p.DamageDealtToStructures),
            DamageDealtToDowned = FiniteOrZero(p.DamageDealtToDowned),
            DamageTaken = FiniteOrZero(p.DamageTaken),
            ProjectileDamageTaken = FiniteOrZero(p.ProjectileDamageTaken),
            p.Hits,
            p.CriticalHits,
            p.ShieldHits,
            p.FatalHits,
            p.HitsTaken,
            p.ShotsFired,
            p.AccuracyHits,
            Accuracy = FiniteOrNull(p.Accuracy),
            EpicAccuracy = FiniteOrNull(p.EpicAccuracy),
            p.FightsWon,
            p.FightsLost,
            AverageTimeToKnock = FiniteOrNull(p.AverageTimeToKnock),
            FastestTimeToKnock = FiniteOrNull(p.FastestTimeToKnock),
            AverageTimeToKill = FiniteOrNull(p.AverageTimeToKill),
            FastestTimeToKill = FiniteOrNull(p.FastestTimeToKill),
            DistanceTraveled = FiniteOrZero(p.DistanceTraveled),
            TimeInAir = FiniteOrZero(p.TimeInAir),
            TimeInStorm = FiniteOrZero(p.TimeInStorm),
            StormDamageTaken = FiniteOrZero(p.StormDamageTaken),
            FallDamageTaken = FiniteOrZero(p.FallDamageTaken),
            p.DiedToFallDamage,
            p.RevivedOthers,
            p.GotRevived,
            p.RebootedOthers,
            p.GotRebooted,
            MaterialsUsed = new
            {
                p.MaterialsUsed.Wood,
                p.MaterialsUsed.Stone,
                p.MaterialsUsed.Metal,
                p.MaterialsUsed.Total
            },
            MaterialsGathered = p.MaterialsGathered is uint mg ? (int?)mg : null,
            EpicMaterialsUsed = p.EpicMaterialsUsed is uint emu ? (int?)emu : null,
            p.BuildsEdited,
            p.BuildsEditedSuccessfully,
            EditAccuracy = FiniteOrNull(p.EditAccuracy),
            AverageEditTime = FiniteOrNull(p.AverageEditTime),
            Movement = movement,
            Fights = p.Fights.Select(f => new
            {
                Opponent = f.Opponent is null ? null : SerializePlayerRef(f.Opponent),
                Start = FiniteOrZero(f.Start),
                End = FiniteOrZero(f.End),
                Duration = FiniteOrZero(f.Duration),
                f.IsEndgame,
                FirstHitDealt = FiniteOrNull(f.FirstHitDealt),
                DamageDealt = FiniteOrZero(f.DamageDealt),
                DamageTaken = FiniteOrZero(f.DamageTaken),
                f.HitsDealt,
                f.HitsTaken,
                f.KnockedOpponent,
                f.EliminatedOpponent,
                f.WasKnocked,
                f.WasEliminated,
                Outcome = f.Outcome.ToString(),
                TimeToKnock = FiniteOrNull(f.TimeToKnock),
                TimeToKill = FiniteOrNull(f.TimeToKill)
            }).ToList(),
            DamageDealtEvents = p.DamageDealtEvents.Select(SerializeHitEvent).ToList(),
            PreMatchDamageDealtEvents = p.PreMatchDamageDealtEvents.Select(SerializeHitEvent).ToList(),
            WeaponShots = p.WeaponShots.Select(ws => new
            {
                ws.Weapon,
                ws.ShotsFired,
                ws.Hits,
                Accuracy = FiniteOrNull(ws.Accuracy),
                Items = ws.Items.Select(item => new
                {
                    item.Item,
                    Rarity = item.Rarity?.ToString(),
                    item.ShotsFired,
                    item.Hits,
                    Accuracy = FiniteOrNull(item.Accuracy)
                }).ToList()
            }).ToList(),
            HealthTimeline = p.HealthTimeline.Select(hs => new
            {
                T = FiniteOrZero(hs.T),
                Health = FiniteOrZero(hs.Health),
                Shield = FiniteOrZero(hs.Shield)
            }).ToList(),
            Builds = p.Builds.Select(b => new
            {
                T = FiniteOrZero(b.T),
                Material = b.Material.ToString(),
                b.Piece,
                Location = SerializeVector(b.Location)
            }).ToList(),
            Edits = p.Edits.Select(e => new
            {
                T = FiniteOrZero(e.T),
                Duration = FiniteOrNull(e.Duration),
                e.Successful
            }).ToList()
        };
    }

    private static object SerializeHitEvent(HitEvent h) => new
    {
        T = FiniteOrZero(h.T),
        Attacker = h.Attacker is null ? null : SerializePlayerRef(h.Attacker),
        Victim = h.Victim is null ? null : SerializePlayerRef(h.Victim),
        Amount = FiniteOrZero(h.Amount),
        Overkill = FiniteOrNull(h.Overkill),
        AmountWithoutOverkill = FiniteOrNull(h.AmountWithoutOverkill),
        h.IsCritical,
        h.IsShield,
        h.IsFatal,
        h.Weapon,
        h.WeaponItem,
        WeaponRarity = h.WeaponRarity?.ToString(),
        h.IsProjectileHit,
        SecondsSinceWeaponChange = FiniteOrNull(h.SecondsSinceWeaponChange),
        h.VictimWasDowned,
        h.IsDuringKnockProtection,
        SecondsSinceVictimKnocked = FiniteOrNull(h.SecondsSinceVictimKnocked),
        h.IsTeamDamage,
        h.IsSelfDamage
    };

    private static object SerializeVector(FVector? v) => v is null
        ? new { X = 0.0, Y = 0.0, Z = 0.0 }
        : new { X = FiniteOrZero(v.X), Y = FiniteOrZero(v.Y), Z = FiniteOrZero(v.Z) };

    private static object? SerializeVectorNullable(FVector? v) => v is null
        ? null
        : new { X = FiniteOrZero(v.X), Y = FiniteOrZero(v.Y), Z = FiniteOrZero(v.Z) };

    private static double FiniteOrZero(double val) => double.IsFinite(val) ? val : 0.0;
    private static double FiniteOrZero(double? val) => val is double d && double.IsFinite(d) ? d : 0.0;
    private static float FiniteOrZero(float val) => float.IsFinite(val) ? val : 0.0f;
    private static float FiniteOrZero(float? val) => val is float f && float.IsFinite(f) ? f : 0.0f;

    private static double? FiniteOrNull(double? val) => val is double d && double.IsFinite(d) ? d : null;
    private static float? FiniteOrNull(float? val) => val is float f && float.IsFinite(f) ? f : null;
}
