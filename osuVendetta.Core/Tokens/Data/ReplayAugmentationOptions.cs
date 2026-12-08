namespace osuVendetta.Core.Replays.Data;

/// <summary>
/// osu!-safe on-the-fly data augmentations applied during training.
/// Intentionally preserves TimeDiff so timewarp signatures remain intact.
/// </summary>
public sealed class ReplayAugmentationOptions
{
    public bool Enabled { get; set; } = true;
    public float HorizontalFlipProbability { get; set; } = 0.5f;
    public float VerticalFlipProbability { get; set; } = 0.5f;
    public float KeySwapProbability { get; set; } = 0.5f;
    public float ScaleJitterAmount { get; set; } = 0.02f;
    public float ShiftJitterPixels { get; set; } = 8f;
    public bool RandomWindowOffset { get; set; } = true;

    public static ReplayAugmentationOptions DefaultTraining { get; } = new();
    public static ReplayAugmentationOptions Disabled { get; } = new() { Enabled = false, RandomWindowOffset = false };
}

