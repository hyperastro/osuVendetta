using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace osuVendetta.VendettaNet.Modules;

/// <summary>
/// Gated Attention Multiple Instance Learning (MIL) replay aggregator (Ilse et al., 2018)
/// fused with masked max/mean pooling and replay mod context.
/// Detects both whole-replay cheats (timewarp, full relax) and localized toggled cheats.
/// </summary>
internal sealed class GatedMilAggregator : Module<Tensor, Tensor, Tensor, (Tensor ReplayLogits, Tensor AttentionWeights)>
{
    readonly Linear _attnV;
    readonly Linear _attnU;
    readonly Linear _attnW;
    readonly Linear _modProj;
    readonly Linear _headHidden;
    readonly LayerNorm _headNorm;
    readonly Dropout _headDropout;
    readonly Linear _headOut;

    public GatedMilAggregator(string name, int dim, int modContextSize, int outputSize, double dropout) : base(name)
    {
        int attnHidden = Math.Max(32, dim / 2);
        const int modEmbedDim = 16;

        _attnV = Linear(dim, attnHidden);
        _attnU = Linear(dim, attnHidden);
        _attnW = Linear(attnHidden, 1);

        _modProj = Linear(modContextSize, modEmbedDim);

        _headHidden = Linear(dim * 3 + modEmbedDim, dim);
        _headNorm = LayerNorm(dim);
        _headDropout = Dropout(dropout);
        _headOut = Linear(dim, outputSize);

        RegisterComponents();
    }

    public override (Tensor ReplayLogits, Tensor AttentionWeights) forward(
        Tensor h,
        Tensor windowMask,
        Tensor modContext)
    {
        using IDisposable scope = NewDisposeScope();

        // h: [B, K, D], windowMask: [B, K], modContext: [B, M]
        Tensor v = tanh(_attnV.forward(h));
        Tensor u = sigmoid(_attnU.forward(h));
        Tensor scores = _attnW.forward(v * u).squeeze(-1); // [B, K]
        scores = scores.masked_fill(windowMask.eq(0f), -1e9f);

        Tensor attnWeights = functional.softmax(scores, dim: -1); // [B, K]
        Tensor rAttn = (h * attnWeights.unsqueeze(-1)).sum(dim: 1); // [B, D]

        Tensor validCounts = windowMask.sum(dim: 1, keepdim: true).clamp_min(1f); // [B, 1]
        Tensor rMean = (h * windowMask.unsqueeze(-1)).sum(dim: 1) / validCounts; // [B, D]

        Tensor hForMax = h.masked_fill(windowMask.unsqueeze(-1).eq(0f), -1e9f);
        Tensor rMax = hForMax.max(dim: 1).values; // [B, D]

        Tensor modEmb = functional.gelu(_modProj.forward(modContext)); // [B, 16]

        Tensor fused = cat([rAttn, rMax, rMean, modEmb], dim: -1);
        Tensor hidden = functional.gelu(_headNorm.forward(_headHidden.forward(fused)));
        hidden = _headDropout.forward(hidden);
        Tensor logits = _headOut.forward(hidden); // [B, C]

        return (logits.MoveToOuterDisposeScope(), attnWeights.MoveToOuterDisposeScope());
    }
}
