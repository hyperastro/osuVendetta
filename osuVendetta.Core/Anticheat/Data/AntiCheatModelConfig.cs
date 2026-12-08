namespace osuVendetta.Core.Anticheat.Data;

public class AntiCheatModelConfig
{
    public required AntiCheatModelVersion Version { get; set; }

    public required int HiddenSize { get; set; }
    public required int LayerCount { get; set; }
    public required int InputSize { get; set; }
    public required int OutputSize { get; set; }
    public required double Dropout { get; set; }

    /// <summary>
    /// Number of frames per sliding window.
    /// </summary>
    public required int StepsPerChunk { get; set; }

    /// <summary>
    /// Stride between consecutive sliding windows (256 = 50% overlap on 512-frame windows).
    /// </summary>
    public int WindowStride { get; set; } = 256;

    /// <summary>
    /// Number of engineered features per frame.
    /// </summary>
    public required int FeaturesPerStep { get; set; }

    /// <summary>
    /// Number of replay-level mod context features.
    /// </summary>
    public int ModContextSize { get; set; } = 6;

    /// <summary>
    /// Number of replays per training mini-batch.
    /// </summary>
    public int TrainBatchSize { get; set; } = 16;

    /// <summary>
    /// Maximum sliding windows sampled per replay during training (0 = all windows).
    /// </summary>
    public int MaxWindowsPerReplayTrain { get; set; } = 16;
}
