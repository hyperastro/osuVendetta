namespace osuVendetta.Core.Replays.Data;

/// <summary>
/// Extracted sliding-window feature representation for a single replay.
/// </summary>
public sealed class ReplayWindowData
{
    /// <summary>
    /// Flattened [WindowCount, WindowSize, FeatureCount] float buffer.
    /// </summary>
    public required float[] Features { get; init; }

    /// <summary>
    /// Flattened [WindowCount, WindowSize] float mask (1 = real frame, 0 = padding).
    /// </summary>
    public required float[] FrameMask { get; init; }

    /// <summary>
    /// [WindowCount] normalized chronological position in [0, 1] for each window.
    /// </summary>
    public required float[] WindowRelativePositions { get; init; }

    /// <summary>
    /// [WindowCount] start timestamp in milliseconds from replay start for each window.
    /// </summary>
    public int[] WindowStartMs { get; init; } = [];

    /// <summary>
    /// [WindowCount] end timestamp in milliseconds from replay start for each window.
    /// </summary>
    public int[] WindowEndMs { get; init; } = [];

    /// <summary>
    /// [6] Mod context flags: [is_DT, is_HT, is_HR, is_EZ, is_HD, is_FL].
    /// </summary>
    public required float[] ModContext { get; init; }

    public required int WindowCount { get; init; }
    public required int WindowSize { get; init; }
    public required int FeatureCount { get; init; }
}

