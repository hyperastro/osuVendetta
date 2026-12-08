using OsuParsers.Enums;
using osuVendetta.Core.Anticheat.Data;
using osuVendetta.Core.Replays.Data;

namespace osuVendetta.Core.Replays;

public interface IReplayProcessor
{
    AntiCheatModelConfig AntiCheatModelConfig { get; }

    /// <summary>
    /// Checks if a replay is valid to be processed.
    /// </summary>
    ReplayValidationResult IsValidReplay(Stream replayData, bool rejectAutoMods = false);

    /// <summary>
    /// Parses a replay into sanitized raw frames and metadata (and legacy flat tokens if needed).
    /// </summary>
    ReplayTokens CreateTokensParallel(Stream replayData);

    /// <summary>
    /// Single-pass parse + validate so callers do not have to open/decode .osr files twice.
    /// </summary>
    bool TryCreateTokens(Stream replayData, out ReplayTokens? tokens, out ReplayValidationResult validation, bool rejectAutoMods = false);
}
