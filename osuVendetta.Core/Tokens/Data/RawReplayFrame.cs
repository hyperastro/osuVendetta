using System.Runtime.InteropServices;

namespace osuVendetta.Core.Replays.Data;

/// <summary>
/// Compact, blit-safe representation of a single sanitized osu! replay frame (16 bytes).
/// Stored directly in DatasetArchive v2 so feature extraction, windowing, and augmentation
/// remain decoupled from the archive file on disk.
/// </summary>
[StructLayout(LayoutKind.Sequential, Pack = 4)]
public struct RawReplayFrame
{
    public int TimeDiff;
    public float X;
    public float Y;
    public uint Keys;
}

