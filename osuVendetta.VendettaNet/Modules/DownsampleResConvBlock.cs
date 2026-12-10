using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace osuVendetta.VendettaNet.Modules;

/// <summary>
/// Residual Depthwise-Separable Conv1d block with configurable stride and dilation,
/// padding-aware MaskedGroupNorm1d, mask-weighted skip pooling, and masked Squeeze-and-Excitation (SE).
/// </summary>
internal sealed class DownsampleResConvBlock : Module<Tensor, Tensor, (Tensor Output, Tensor Mask)>
{
    readonly int _stride;
    readonly Conv1d _dwConv;
    readonly MaskedGroupNorm1d _norm1;
    readonly Conv1d _pwConv;
    readonly MaskedGroupNorm1d _norm2;
    readonly Linear _seReduce;
    readonly Linear _seExpand;
    readonly Dropout _dropout;

    public DownsampleResConvBlock(string name, int channels, double dropout, int stride = 2, int dilation = 1) : base(name)
    {
        if (stride is not (1 or 2))
            throw new ArgumentOutOfRangeException(nameof(stride), "Stride must be 1 or 2.");
        if (dilation < 1)
            throw new ArgumentOutOfRangeException(nameof(dilation), "Dilation must be >= 1.");

        _stride = stride;
        int groups = channels % 8 == 0 ? 8 : 4;
        int seHidden = Math.Max(16, channels / 4);
        int padding = 2 * dilation; // kernel_size = 5 -> exact length preservation for stride=1 or /2 for stride=2

        _dwConv = Conv1d(
            channels,
            channels,
            kernel_size: 5,
            stride: stride,
            padding: padding,
            dilation: dilation,
            groups: channels,
            bias: false);
        _norm1 = new MaskedGroupNorm1d("norm1", groups, channels);
        _pwConv = Conv1d(channels, channels, kernel_size: 1, bias: false);
        _norm2 = new MaskedGroupNorm1d("norm2", groups, channels);

        _seReduce = Linear(channels, seHidden);
        _seExpand = Linear(seHidden, channels);
        _dropout = Dropout(dropout);

        RegisterComponents();
    }

    public override (Tensor Output, Tensor Mask) forward(Tensor x, Tensor mask) => forward(x, mask, allFramesValid: false);

    public (Tensor Output, Tensor Mask) forward(Tensor x, Tensor mask, bool allFramesValid)
    {
        using IDisposable scope = NewDisposeScope();

        // x: [N, C, L], mask: [N, 1, L]
        if (allFramesValid)
        {
            Tensor hFast = _dwConv.forward(x);
            hFast = _norm1.forward(hFast, mask, allFramesValid: true);
            hFast = functional.gelu(hFast);
            hFast = _pwConv.forward(hFast);
            hFast = _norm2.forward(hFast, mask, allFramesValid: true);

            // Unmasked SE pool when all temporal positions are valid
            Tensor sePoolFast = hFast.mean(dimensions: [-1L]); // [N, C]
            Tensor seGateFast = functional.gelu(_seReduce.forward(sePoolFast));
            seGateFast = sigmoid(_seExpand.forward(seGateFast)).unsqueeze(-1);
            hFast = _dropout.forward(hFast * seGateFast);

            Tensor skipFast = _stride == 2
                ? functional.avg_pool1d(x, kernel_size: 2, stride: 2)
                : x;
            Tensor outFast = functional.gelu(hFast + skipFast);
            Tensor maskDownFast = _stride == 2
                ? mask.narrow(2, 0, outFast.shape[2])
                : mask;

            return (outFast.MoveToOuterDisposeScope(), maskDownFast.MoveToOuterDisposeScope());
        }

        Tensor xMasked = x * mask;
        Tensor maskDown = _stride == 2
            ? functional.max_pool1d(mask, kernel_size: 2, stride: 2)
            : mask;

        Tensor h = _dwConv.forward(xMasked);
        h = _norm1.forward(h, maskDown, allFramesValid: false);
        h = functional.gelu(h) * maskDown;
        h = _pwConv.forward(h);
        h = _norm2.forward(h, maskDown, allFramesValid: false);

        // Masked Squeeze-and-Excitation channel recalibration
        Tensor maskSum = maskDown.sum(dim: -1).clamp_min(1f); // [N, 1]
        Tensor sePool = (h * maskDown).sum(dim: -1) / maskSum; // [N, C]
        Tensor seGate = functional.gelu(_seReduce.forward(sePool));
        seGate = sigmoid(_seExpand.forward(seGate)).unsqueeze(-1); // [N, C, 1]
        h = _dropout.forward(h * seGate);

        // Identity skip for stride=1, or mask-weighted stride-2 average pool so padded trailing frames never dilute boundary skips
        Tensor skip;
        if (_stride == 2)
        {
            Tensor skipSum = functional.avg_pool1d(xMasked, kernel_size: 2, stride: 2);
            Tensor maskAvg = functional.avg_pool1d(mask, kernel_size: 2, stride: 2).clamp_min(0.5f);
            skip = skipSum / maskAvg;
        }
        else
        {
            skip = xMasked;
        }

        Tensor output = functional.gelu(h + skip) * maskDown;

        return (output.MoveToOuterDisposeScope(), maskDown.MoveToOuterDisposeScope());
    }
}
