using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace osuVendetta.VendettaNet.Modules;

/// <summary>
/// Pre-Norm Multi-Head Self-Attention + FFN over chronological window embeddings [B, K, D]
/// with continuous relative-position encoding so the model can detect mid-replay cheat toggles
/// and cross-replay inconsistencies.
/// </summary>
internal sealed class CrossWindowAttentionBlock : Module<Tensor, Tensor, Tensor, Tensor>
{
    readonly int _dim;
    readonly int _numHeads;
    readonly int _headDim;
    readonly float _scale;

    readonly Linear _posProj;
    readonly LayerNorm _norm1;
    readonly Linear _qkv;
    readonly Linear _attnOut;
    readonly Dropout _attnDrop;

    readonly LayerNorm _norm2;
    readonly Linear _ffn1;
    readonly Linear _ffn2;
    readonly Dropout _ffnDrop;
    readonly LayerNorm _outNorm;

    public CrossWindowAttentionBlock(string name, int dim, int numHeads, double dropout) : base(name)
    {
        if (dim % numHeads != 0)
            throw new ArgumentException($"dim ({dim}) must be divisible by numHeads ({numHeads}).");

        _dim = dim;
        _numHeads = numHeads;
        _headDim = dim / numHeads;
        _scale = 1f / MathF.Sqrt(_headDim);

        // Sinusoidal relative position (8 freq bands = 16 sin/cos dims) -> dim
        _posProj = Linear(16, dim);

        _norm1 = LayerNorm(dim);
        _qkv = Linear(dim, dim * 3);
        _attnOut = Linear(dim, dim);
        _attnDrop = Dropout(dropout);

        _norm2 = LayerNorm(dim);
        _ffn1 = Linear(dim, dim * 2);
        _ffn2 = Linear(dim * 2, dim);
        _ffnDrop = Dropout(dropout);
        _outNorm = LayerNorm(dim);

        RegisterComponents();
    }

    public override Tensor forward(Tensor x, Tensor windowMask, Tensor relPositions)
    {
        using IDisposable scope = NewDisposeScope();

        // x: [B, K, D], windowMask: [B, K], relPositions: [B, K] in [0, 1]
        long b = x.shape[0];
        long k = x.shape[1];

        Tensor posFeat = BuildSinusoidalPosEncoding(relPositions); // [B, K, 16]
        Tensor h = (x + _posProj.forward(posFeat)) * windowMask.unsqueeze(-1);

        // Pre-Norm Multi-Head Self-Attention
        Tensor normed = _norm1.forward(h);
        Tensor qkv = _qkv.forward(normed).view(b, k, 3, _numHeads, _headDim).permute(2, 0, 3, 1, 4);
        Tensor q = qkv[0]; // [B, H, K, Dh]
        Tensor key = qkv[1];
        Tensor v = qkv[2];

        Tensor attnScores = matmul(q, key.transpose(-2, -1)) * _scale; // [B, H, K, K]
        Tensor keyPadMask = windowMask.eq(0f).unsqueeze(1).unsqueeze(2); // [B, 1, 1, K]
        attnScores = attnScores.masked_fill(keyPadMask, -1e9f);

        Tensor attnWeights = _attnDrop.forward(functional.softmax(attnScores, dim: -1));
        Tensor attnCtx = matmul(attnWeights, v).transpose(1, 2).contiguous().view(b, k, _dim);
        h = (h + _attnDrop.forward(_attnOut.forward(attnCtx))) * windowMask.unsqueeze(-1);

        // Pre-Norm Feed-Forward Network
        Tensor ffn = _ffn2.forward(_ffnDrop.forward(functional.gelu(_ffn1.forward(_norm2.forward(h)))));
        h = _outNorm.forward(h + _ffnDrop.forward(ffn)) * windowMask.unsqueeze(-1);

        return h.MoveToOuterDisposeScope();
    }

    static Tensor BuildSinusoidalPosEncoding(Tensor relPositions)
    {
        // 8 frequencies: 1, 2, 4, 8, 16, 32, 64, 128 radians * pi
        float[] freqs = [1f, 2f, 4f, 8f, 16f, 32f, 64f, 128f];
        Tensor freqTensor = tensor(freqs, dtype: ScalarType.Float32, device: relPositions.device) * MathF.PI;
        Tensor angles = relPositions.unsqueeze(-1) * freqTensor; // [B, K, 8]
        return cat([sin(angles), cos(angles)], dim: -1); // [B, K, 16]
    }
}
