namespace osuVendetta.Core.Replays.Data;

/// <summary>
/// Deterministic geometric / key symmetry transform used for Test-Time Augmentation (TTA).
/// </summary>
public readonly record struct ReplaySymmetryTransform(
    bool FlipX = false,
    bool FlipY = false,
    bool SwapKeys = false)
{
    public static ReplaySymmetryTransform Identity { get; } = new(false, false, false);
}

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

    /// <summary>
    /// Fraction of windows randomly dropped per replay during training (always keeps >= 1 window)
    /// so Stage 3 generalizes cleanly across variable replay lengths.
    /// </summary>
    public float WindowDropoutRate { get; set; } = 0.15f;

    public static ReplayAugmentationOptions DefaultTraining { get; } = new();
    public static ReplayAugmentationOptions Disabled { get; } = new()
    {
        Enabled = false,
        RandomWindowOffset = false,
        WindowDropoutRate = 0f
    };
}

