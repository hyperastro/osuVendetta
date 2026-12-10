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
    /// Number of replay-level global statistical summary features.
    /// </summary>
    public int GlobalStatsSize { get; set; } = 24;

    /// <summary>
    /// Number of replays per training mini-batch.
    /// </summary>
    public int TrainBatchSize { get; set; } = 8;

    /// <summary>
    /// Gradient accumulation steps per optimizer update (effective batch = TrainBatchSize * GradAccumSteps).
    /// </summary>
    public int GradAccumSteps { get; set; } = 2;

    /// <summary>
    /// Maximum sliding windows sampled per replay during training (0 = all windows).
    /// </summary>
    public int MaxWindowsPerReplayTrain { get; set; } = 32;

    /// <summary>
    /// Window chunk size used in Stage 3 at inference for long replays (matches training window horizon).
    /// </summary>
    public int Stage3ChunkSize { get; set; } = 32;

    /// <summary>
    /// Window stride between overlapping Stage 3 chunks at inference.
    /// </summary>
    public int Stage3ChunkStride { get; set; } = 16;

    /// <summary>
    /// Whether RunInference uses 4-view Test-Time Augmentation (TTA) by default.
    /// </summary>
    public bool UseTtaByDefault { get; set; } = true;
}
