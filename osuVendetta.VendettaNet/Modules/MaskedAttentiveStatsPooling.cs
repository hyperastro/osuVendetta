using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace osuVendetta.VendettaNet.Modules;

/// <summary>
/// Multi-Head Masked Attentive Statistics Pooling (per-head weighted mean + weighted std)
/// over valid temporal positions. Allows distinct heads to specialize on clicks, high-velocity flicks,
/// holds, and rhythm anomalies while safely zeroing out empty-mask rows (e.g. windows with zero presses).
/// </summary>
internal sealed class MaskedAttentiveStatsPooling : Module<Tensor, Tensor, Tensor>
{
    readonly int _dim;
    readonly int _numHeads;
    readonly int _headDim;
    readonly Linear _attnHidden;
    readonly Linear _attnScore;
    readonly Linear _proj;
    readonly LayerNorm _norm;

    public MaskedAttentiveStatsPooling(string name, int dim, int numHeads = 4) : base(name)
    {
        _dim = dim;
        _numHeads = numHeads > 1 && dim % numHeads == 0 ? numHeads : 1;
        _headDim = dim / _numHeads;
        int hidden = Math.Max(32, dim / 2);

        _attnHidden = Linear(dim, hidden);
        _attnScore = Linear(hidden, _numHeads);
        _proj = Linear(dim * 2, dim);
        _norm = LayerNorm(dim);

        RegisterComponents();
    }

    public override Tensor forward(Tensor x, Tensor mask) => forward(x, mask, allFramesValid: false);

    public Tensor forward(Tensor x, Tensor mask, bool allFramesValid)
    {
        using IDisposable scope = NewDisposeScope();

        // x: [N, L, D], mask: [N, L]
        long n = x.shape[0];
        long l = x.shape[1];

        Tensor scores = _attnScore.forward(tanh(_attnHidden.forward(x))); // [N, L, H]
        Tensor weights;
        Tensor? hasValid = null;

        if (allFramesValid)
        {
            weights = functional.softmax(scores, dim: 1); // [N, L, H]
        }
        else
        {
            Tensor maskExp = mask.unsqueeze(-1); // [N, L, 1]
            Tensor maskedScores = scores.masked_fill(maskExp.eq(0f), -1e9f);
            weights = functional.softmax(maskedScores, dim: 1) * maskExp; // exact 0 on padded or empty rows
            hasValid = mask.sum(dim: 1, keepdim: true).gt(0f).to_type(x.dtype); // [N, 1]
        }

        Tensor xHeads = x.reshape(n, l, _numHeads, _headDim);
        Tensor wHeads = weights.unsqueeze(-1); // [N, L, H, 1]

        Tensor mean = (xHeads * wHeads).sum(dim: 1); // [N, H, Dh]
        Tensor diff = xHeads - mean.unsqueeze(1);
        Tensor variance = (diff * diff * wHeads).sum(dim: 1).clamp_min(1e-5f);
        Tensor std = variance.sqrt(); // [N, H, Dh]

        Tensor stats = cat([mean.reshape(n, _dim), std.reshape(n, _dim)], dim: -1); // [N, 2D]
        Tensor output = functional.gelu(_norm.forward(_proj.forward(stats)));

        if (hasValid is not null)
            output = output * hasValid;

        return output.MoveToOuterDisposeScope();
    }
}

