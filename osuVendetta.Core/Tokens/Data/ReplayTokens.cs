using OsuParsers.Enums;
using osuVendetta.Core.AntiCheat;

namespace osuVendetta.Core.Replays.Data;

/// <summary>
/// Sanitized osu! replay frames and header metadata consumed by <see cref="IAntiCheatModel"/>.
/// </summary>
public class ReplayTokens
{
    public RawReplayFrame[] RawFrames { get; set; } = [];
    public Mods Mods { get; set; } = Mods.None;
    public ulong PlayerHash { get; set; }
    public ulong BeatmapHash { get; set; }

    public bool HasFrames => RawFrames.Length > 0;
}
