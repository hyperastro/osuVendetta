using static TorchSharp.torch;

namespace osuVendetta.Core.Anticheat.Data;

/// <summary>
/// Batched multi-replay, multi-window tensor input for hierarchical MIL models.
/// </summary>
public sealed class ModelBatchInput : IDisposable
{
    /// <summary>[B, K, W, F] per-frame features.</summary>
    public required Tensor Features { get; init; }

    /// <summary>[B, K, W] float mask (1 = real frame, 0 = padding).</summary>
    public required Tensor FrameMask { get; init; }

    /// <summary>[B, K] float mask (1 = real window, 0 = padding).</summary>
    public required Tensor WindowMask { get; init; }

    /// <summary>[B, K] normalized chronological window position in [0, 1].</summary>
    public required Tensor WindowRelativePositions { get; init; }

    /// <summary>[B, ModContextSize] mod context vector.</summary>
    public required Tensor ModContext { get; init; }

    /// <summary>[B, GlobalStatsSize] replay-level global statistical summary vector.</summary>
    public required Tensor GlobalStats { get; init; }

    /// <summary>
    /// Optional CPU-precomputed flat indices [0..B*K) of active windows with all W frames valid.
    /// Eliminates GPU-to-CPU nonzero() syncs and enables the fused GroupNorm fast path.
    /// </summary>
    public long[]? ActiveFullWindowIndices { get; init; }

    /// <summary>
    /// Optional CPU-precomputed flat indices [0..B*K) of active windows with &lt; W valid frames.
    /// </summary>
    public long[]? ActivePartialWindowIndices { get; init; }

    /// <summary>
    /// Optional CPU-precomputed count of valid windows per replay in the batch [B].
    /// </summary>
    public int[]? ValidWindowCounts { get; init; }

    public void Dispose()
    {
        Features.Dispose();
        FrameMask.Dispose();
        WindowMask.Dispose();
        WindowRelativePositions.Dispose();
        ModContext.Dispose();
        GlobalStats.Dispose();
    }
}

/// <summary>
/// Batched multi-replay output containing both replay-level logits and per-window auxiliary logits.
/// </summary>
public sealed class ModelBatchOutput : IDisposable
{
    /// <summary>[B, C] replay-level logits.</summary>
    public required Tensor ReplayLogits { get; init; }

    /// <summary>[B, K, C] per-window auxiliary logits.</summary>
    public required Tensor WindowLogits { get; init; }

    /// <summary>[B, K] Gated MIL attention weights across windows.</summary>
    public required Tensor AttentionWeights { get; init; }

    /// <summary>Optional [B, NumClasses] auxiliary multi-class cheat subtype logits.</summary>
    public Tensor? SubtypeLogits { get; init; }

    public void Dispose()
    {
        ReplayLogits.Dispose();
        WindowLogits.Dispose();
        AttentionWeights.Dispose();
        SubtypeLogits?.Dispose();
    }
}

