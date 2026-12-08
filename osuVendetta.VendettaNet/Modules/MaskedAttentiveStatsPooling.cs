using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace osuVendetta.VendettaNet.Modules;

/// <summary>
/// Masked Attentive Statistics Pooling (weighted mean + weighted standard deviation)
/// over valid temporal positions. Captures both average behavior and within-window consistency/variance.
/// </summary>
internal sealed class MaskedAttentiveStatsPooling : Module<Tensor, Tensor, Tensor>
{
    readonly Linear _attnHidden;
    readonly Linear _attnScore;
    readonly Linear _proj;
    readonly LayerNorm _norm;

    public MaskedAttentiveStatsPooling(string name, int dim) : base(name)
    {
        int hidden = Math.Max(32, dim / 2);

        _attnHidden = Linear(dim, hidden);
        _attnScore = Linear(hidden, 1);
        _proj = Linear(dim * 2, dim);
        _norm = LayerNorm(dim);

        RegisterComponents();
    }

    public override Tensor forward(Tensor x, Tensor mask)
    {
        using IDisposable scope = NewDisposeScope();

        // x: [N, L, D], mask: [N, L]
        Tensor scores = _attnScore.forward(tanh(_attnHidden.forward(x))).squeeze(-1); // [N, L]
        Tensor maskedScores = scores.masked_fill(mask.eq(0f), -1e9f);
        Tensor weights = functional.softmax(maskedScores, dim: -1).unsqueeze(-1); // [N, L, 1]

        Tensor mean = (x * weights).sum(dim: 1); // [N, D]
        Tensor diff = x - mean.unsqueeze(1);
        Tensor variance = (diff * diff * weights).sum(dim: 1).clamp_min(1e-5f);
        Tensor std = variance.sqrt(); // [N, D]

        Tensor stats = cat([mean, std], dim: -1); // [N, 2D]
        Tensor output = functional.gelu(_norm.forward(_proj.forward(stats)));

        return output.MoveToOuterDisposeScope();
    }
}

