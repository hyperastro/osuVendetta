using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace osuVendetta.VendettaNet.Modules;

/// <summary>
/// 4-Head Gated Attention Multiple Instance Learning (MIL) replay aggregator (Ilse et al., 2018)
/// fused with masked max/mean pooling, global replay distributional statistics (projected prior to
/// normalization so heterogeneous physical scales stay intact), mod context, and an auxiliary
/// multi-task cheat subtype head.
/// </summary>
internal sealed class GatedMilAggregator : Module<Tensor, Tensor, Tensor, Tensor, (Tensor ReplayLogits, Tensor AttentionWeights, Tensor SubtypeLogits)>
{
    const int NumAttentionHeads = 4;
    public const int SubtypeClassCount = 6; // Matches ReplayDatasetClass (Normal..OtherCheat)

    readonly int _dim;
    readonly Linear _attnV;
    readonly Linear _attnU;
    readonly Linear _attnW;
    readonly Linear _attnMerge;
    readonly LayerNorm _attnMergeNorm;

    readonly Linear _statsFc1;
    readonly LayerNorm _statsNorm;
    readonly Linear _statsFc2;
    readonly Dropout _statsDrop;

    readonly Linear _modProj;
    readonly Dropout _modDrop;

    readonly Linear _headHidden;
    readonly LayerNorm _headNorm;
    readonly Dropout _headDropout;
    readonly Linear _headOut;
    readonly Linear _subtypeHead;

    public GatedMilAggregator(
        string name,
        int dim,
        int modContextSize,
        int globalStatsSize,
        int outputSize,
        double dropout) : base(name)
    {
        _dim = dim;
        int attnHidden = Math.Max(64, dim / 2);
        const int statsEmbedDim = 32;
        const int modEmbedDim = 16;

        _attnV = Linear(dim, attnHidden);
        _attnU = Linear(dim, attnHidden);
        _attnW = Linear(attnHidden, NumAttentionHeads);
        _attnMerge = Linear(dim * NumAttentionHeads, dim);
        _attnMergeNorm = LayerNorm(dim);

        // Project raw physical global stats FIRST, then LayerNorm in learned latent space
        // (applying LayerNorm directly to heterogeneous raw stats distorts absolute physical scales)
        _statsFc1 = Linear(globalStatsSize, 64);
        _statsNorm = LayerNorm(64);
        _statsFc2 = Linear(64, statsEmbedDim);
        _statsDrop = Dropout(dropout);

        _modProj = Linear(modContextSize, modEmbedDim);
        _modDrop = Dropout(0.15);

        _headHidden = Linear(dim * 3 + statsEmbedDim + modEmbedDim, dim);
        _headNorm = LayerNorm(dim);
        _headDropout = Dropout(dropout);
        _headOut = Linear(dim, outputSize);
        _subtypeHead = Linear(dim, SubtypeClassCount);

        RegisterComponents();
    }

    public override (Tensor ReplayLogits, Tensor AttentionWeights, Tensor SubtypeLogits) forward(
        Tensor h,
        Tensor windowMask,
        Tensor modContext,
        Tensor globalStats)
    {
        using IDisposable scope = NewDisposeScope();

        // h: [B, K, D], windowMask: [B, K], modContext: [B, M], globalStats: [B, G]
        long b = h.shape[0];

        Tensor v = tanh(_attnV.forward(h));
        Tensor u = sigmoid(_attnU.forward(h));
        Tensor scores = _attnW.forward(v * u); // [B, K, H]
        scores = scores.masked_fill(windowMask.eq(0f).unsqueeze(-1), -1e9f);

        Tensor headWeights = functional.softmax(scores, dim: 1); // [B, K, H]
        // [B, H, K] @ [B, K, D] -> [B, H, D] -> [B, H*D] -> [B, D]
        Tensor multiAttn = matmul(headWeights.transpose(1, 2), h).reshape(b, _dim * NumAttentionHeads);
        Tensor rAttn = functional.gelu(_attnMergeNorm.forward(_attnMerge.forward(multiAttn))); // [B, D]

        // Mean attention across heads [B, K] for UI segment attribution & auxiliary supervision
        Tensor attnWeights = headWeights.mean(dimensions: [-1L]);

        Tensor validCounts = windowMask.sum(dim: 1, keepdim: true).clamp_min(1f); // [B, 1]
        Tensor rMean = (h * windowMask.unsqueeze(-1)).sum(dim: 1) / validCounts; // [B, D]

        Tensor hForMax = h.masked_fill(windowMask.unsqueeze(-1).eq(0f), -1e9f);
        Tensor rMax = hForMax.max(dim: 1).values; // [B, D]

        Tensor statsHidden = _statsDrop.forward(functional.gelu(_statsNorm.forward(_statsFc1.forward(globalStats))));
        Tensor statsEmb = functional.gelu(_statsFc2.forward(statsHidden)); // [B, 32]

        Tensor modEmb = _modDrop.forward(functional.gelu(_modProj.forward(modContext))); // [B, 16]

        Tensor fused = cat([rAttn, rMax, rMean, statsEmb, modEmb], dim: -1);
        Tensor hidden = functional.gelu(_headNorm.forward(_headHidden.forward(fused)));
        hidden = _headDropout.forward(hidden);
        Tensor logits = _headOut.forward(hidden); // [B, C]
        Tensor subtypeLogits = _subtypeHead.forward(hidden); // [B, 6]

        return (logits.MoveToOuterDisposeScope(), attnWeights.MoveToOuterDisposeScope(), subtypeLogits.MoveToOuterDisposeScope());
    }
}
