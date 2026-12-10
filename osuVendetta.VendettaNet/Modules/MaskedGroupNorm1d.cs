using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace osuVendetta.VendettaNet.Modules;

/// <summary>
/// Padding-aware GroupNorm over 1D temporal feature maps [N, C, L] with binary mask [N, 1, L].
/// Computes per-group mean and variance strictly over valid (mask == 1) positions so zero-padded
/// tails on short windows never distort normalized activations.
/// </summary>
internal sealed class MaskedGroupNorm1d : Module<Tensor, Tensor, Tensor>
{
    readonly int _numGroups;
    readonly int _numChannels;
    readonly float _eps;
    readonly Parameter _weight;
    readonly Parameter _bias;

    public MaskedGroupNorm1d(string name, int numGroups, int numChannels, float eps = 1e-5f) : base(name)
    {
        if (numChannels % numGroups != 0)
            throw new ArgumentException($"numChannels ({numChannels}) must be divisible by numGroups ({numGroups}).");

        _numGroups = numGroups;
        _numChannels = numChannels;
        _eps = eps;

        // 1D parameters match standard GroupNorm convention (Reset initializes weight=1, bias=0)
        _weight = Parameter(ones(numChannels, dtype: ScalarType.Float32));
        _bias = Parameter(zeros(numChannels, dtype: ScalarType.Float32));

        RegisterComponents();
    }

    public override Tensor forward(Tensor x, Tensor mask) => forward(x, mask, allFramesValid: false);

    public Tensor forward(Tensor x, Tensor mask, bool allFramesValid)
    {
        if (allFramesValid)
        {
            // Mathematically identical to masked GroupNorm when mask == 1 everywhere,
            // using TorchSharp's fused CUDA GroupNorm kernel (~5x faster fwd & bwd).
            return functional.group_norm(x, _numGroups, _weight, _bias, _eps);
        }

        using IDisposable scope = NewDisposeScope();

        // x: [N, C, L], mask: [N, 1, L]
        long n = x.shape[0];
        long c = x.shape[1];
        long l = x.shape[2];
        long groupCh = c / _numGroups;

        Tensor xG = x.view(n, _numGroups, groupCh, l);
        Tensor mG = mask.view(n, 1, 1, l);

        Tensor validCount = (mG.sum(dim: -1, keepdim: true) * groupCh).clamp_min(1f); // [N, 1, 1, 1]
        Tensor mean = (xG * mG).sum(dim: [2, 3], keepdim: true) / validCount;        // [N, G, 1, 1]
        Tensor diff = (xG - mean) * mG;
        Tensor variance = (diff * diff).sum(dim: [2, 3], keepdim: true) / validCount; // [N, G, 1, 1]

        Tensor normed = ((xG - mean) / (variance + _eps).sqrt()).view(n, c, l);
        Tensor scale = _weight.view(1, c, 1);
        Tensor shift = _bias.view(1, c, 1);

        Tensor output = (normed * scale + shift) * mask;
        return output.MoveToOuterDisposeScope();
    }
}

