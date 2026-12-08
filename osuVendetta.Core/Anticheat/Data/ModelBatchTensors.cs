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

    public void Dispose()
    {
        Features.Dispose();
        FrameMask.Dispose();
        WindowMask.Dispose();
        WindowRelativePositions.Dispose();
        ModContext.Dispose();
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

    public void Dispose()
    {
        ReplayLogits.Dispose();
        WindowLogits.Dispose();
        AttentionWeights.Dispose();
    }
}

