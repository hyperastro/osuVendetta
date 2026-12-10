namespace osuVendetta.Core.Anticheat.Data;

public class AntiCheatModelResult
{
    /// <summary>
    /// Calibrated replay-level cheat probability in [0, 1].
    /// </summary>
    public float ReplayProbability { get; set; }

    /// <summary>
    /// Raw replay-level cheat logit prior to sigmoid.
    /// </summary>
    public float ReplayLogit { get; set; }

    /// <summary>
    /// Per-window (segment) cheat probabilities in [0, 1] in chronological order.
    /// </summary>
    public required float[] Segments { get; set; }

    /// <summary>
    /// Raw per-window cheat logits in chronological order.
    /// </summary>
    public float[] SegmentLogits { get; set; } = [];

    /// <summary>
    /// Gated MIL attention weights across windows (sum to 1.0), indicating which
    /// timestamps most influenced the replay-level decision.
    /// </summary>
    public float[] SegmentAttentionWeights { get; set; } = [];

    /// <summary>
    /// Start timestamp in milliseconds for each segment (aligned with <see cref="Segments"/>).
    /// </summary>
    public int[] SegmentStartMs { get; set; } = [];

    /// <summary>
    /// End timestamp in milliseconds for each segment (aligned with <see cref="Segments"/>).
    /// </summary>
    public int[] SegmentEndMs { get; set; } = [];

    /// <summary>
    /// Per-class probabilities in [0, 1] (length 1 for binary detection, or multi-label cheat types).
    /// </summary>
    public float[] ClassProbabilities { get; set; } = [];
}
