using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace osuVendetta.VendettaNet.Modules;

/// <summary>
/// Residual Depthwise-Separable Conv1d block with stride-2 temporal downsampling,
/// masked Squeeze-and-Excitation (SE) channel attention, and strict padding-mask zeroing.
/// </summary>
internal sealed class DownsampleResConvBlock : Module<Tensor, Tensor, (Tensor Output, Tensor Mask)>
{
    readonly Conv1d _dwConv;
    readonly GroupNorm _norm1;
    readonly Conv1d _pwConv;
    readonly GroupNorm _norm2;
    readonly Linear _seReduce;
    readonly Linear _seExpand;
    readonly Dropout _dropout;

    public DownsampleResConvBlock(string name, int channels, double dropout) : base(name)
    {
        int groups = channels % 8 == 0 ? 8 : 4;
        int seHidden = Math.Max(16, channels / 4);

        _dwConv = Conv1d(channels, channels, kernel_size: 5, stride: 2, padding: 2, groups: channels, bias: false);
        _norm1 = GroupNorm(groups, channels);
        _pwConv = Conv1d(channels, channels, kernel_size: 1, bias: false);
        _norm2 = GroupNorm(groups, channels);

        _seReduce = Linear(channels, seHidden);
        _seExpand = Linear(seHidden, channels);
        _dropout = Dropout(dropout);

        RegisterComponents();
    }

    public override (Tensor Output, Tensor Mask) forward(Tensor x, Tensor mask)
    {
        using IDisposable scope = NewDisposeScope();

        // x: [N, C, L], mask: [N, 1, L]
        Tensor maskDown = functional.max_pool1d(mask, kernel_size: 2, stride: 2);

        Tensor h = _dwConv.forward(x);
        h = _norm1.forward(h);
        h = functional.gelu(h);
        h = _pwConv.forward(h);
        h = _norm2.forward(h);

        // Masked Squeeze-and-Excitation channel recalibration
        Tensor maskSum = maskDown.sum(dim: -1).clamp_min(1f); // [N, 1]
        Tensor sePool = (h * maskDown).sum(dim: -1) / maskSum; // [N, C]
        Tensor seGate = functional.gelu(_seReduce.forward(sePool));
        seGate = sigmoid(_seExpand.forward(seGate)).unsqueeze(-1); // [N, C, 1]
        h = _dropout.forward(h * seGate);

        Tensor skip = functional.avg_pool1d(x, kernel_size: 2, stride: 2);
        Tensor output = functional.gelu(h + skip) * maskDown;

        return (output.MoveToOuterDisposeScope(), maskDown.MoveToOuterDisposeScope());
    }
}
