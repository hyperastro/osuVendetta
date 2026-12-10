using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace osuVendetta.VendettaNet.Modules;

/// <summary>
/// Pre-Norm Multi-Head Self-Attention + FFN over chronological window embeddings [B, K, D]
/// with Nyquist-safe relative-position encoding and learned per-head continuous relative temporal
/// distance bias (ALiBi-style) so Stage 3 generalizes cleanly to full marathon replays and detects
/// mid-replay cheat toggles / cross-replay inconsistencies.
/// </summary>
internal sealed class CrossWindowAttentionBlock : Module<Tensor, Tensor, Tensor, Tensor>
{
    // Nyquist-safe frequencies for K=32 (5 bands = 10 sin/cos dims; max 8 full cycles over [0, 1])
    static readonly float[] BaseFreqs = [1f, 2f, 4f, 8f, 16f];

    readonly int _dim;
    readonly int _numHeads;
    readonly int _headDim;
    readonly float _scale;
    Tensor? _cachedPosFreqs;

    readonly Linear _posProj;
    readonly Parameter _relDistSlopes;
    readonly LayerNorm _norm1;
    readonly Linear _qkv;
    readonly Linear _attnOut;
    readonly Dropout _attnDrop;

    readonly LayerNorm _norm2;
    readonly Linear _ffn1;
    readonly Linear _ffn2;
    readonly Dropout _ffnDrop;
    readonly Linear _inconsistencyProj;
    readonly LayerNorm _outNorm;

    public CrossWindowAttentionBlock(string name, int dim, int numHeads, double dropout) : base(name)
    {
        if (dim % numHeads != 0)
            throw new ArgumentException($"dim ({dim}) must be divisible by numHeads ({numHeads}).");

        _dim = dim;
        _numHeads = numHeads;
        _headDim = dim / numHeads;
        _scale = 1f / MathF.Sqrt(_headDim);

        // Sinusoidal relative position (5 Nyquist-safe freq bands = 10 sin/cos dims) -> dim
        _posProj = Linear(BaseFreqs.Length * 2, dim);

        // Learned per-head relative temporal distance decay (passed through softplus for positivity)
        _relDistSlopes = Parameter(zeros(numHeads, dtype: ScalarType.Float32));

        _norm1 = LayerNorm(dim);
        _qkv = Linear(dim, dim * 3);
        _attnOut = Linear(dim, dim);
        _attnDrop = Dropout(dropout);

        _norm2 = LayerNorm(dim);
        _ffn1 = Linear(dim, dim * 2);
        _ffn2 = Linear(dim * 2, dim);
        _ffnDrop = Dropout(dropout);

        // Explicit within-replay deviation [h_i, |h_i - mean(h)|] to surface mid-replay toggles
        _inconsistencyProj = Linear(dim * 2, dim);
        _outNorm = LayerNorm(dim);

        RegisterComponents();
    }

    public override Tensor forward(Tensor x, Tensor windowMask, Tensor relPositions)
    {
        using IDisposable scope = NewDisposeScope();

        // x: [B, K, D], windowMask: [B, K], relPositions: [B, K] in [0, 1]
        long b = x.shape[0];
        long k = x.shape[1];
        Tensor mask3 = windowMask.unsqueeze(-1); // [B, K, 1]

        Tensor posFeat = BuildSinusoidalPosEncoding(relPositions); // [B, K, 10]
        Tensor h = (x + _posProj.forward(posFeat)) * mask3;

        // Pre-Norm Multi-Head Self-Attention with continuous relative temporal distance bias
        Tensor normed = _norm1.forward(h);
        Tensor qkv = _qkv.forward(normed).view(b, k, 3, _numHeads, _headDim).permute(2, 0, 3, 1, 4);
        Tensor q = qkv[0]; // [B, H, K, Dh]
        Tensor key = qkv[1];
        Tensor v = qkv[2];

        Tensor relDist = (relPositions.unsqueeze(2) - relPositions.unsqueeze(1)).abs(); // [B, K, K]
        Tensor slopes = functional.softplus(_relDistSlopes).view(1, _numHeads, 1, 1);    // [1, H, 1, 1]
        Tensor attnScores = matmul(q, key.transpose(-2, -1)) * _scale - slopes * relDist.unsqueeze(1); // [B, H, K, K]

        Tensor keyPadMask = windowMask.eq(0f).unsqueeze(1).unsqueeze(2); // [B, 1, 1, K]
        attnScores = attnScores.masked_fill(keyPadMask, -1e9f);

        Tensor attnWeights = _attnDrop.forward(functional.softmax(attnScores, dim: -1));
        Tensor attnCtx = matmul(attnWeights, v).transpose(1, 2).contiguous().view(b, k, _dim);
        h = (h + _attnDrop.forward(_attnOut.forward(attnCtx))) * mask3;

        // Pre-Norm Feed-Forward Network
        Tensor ffn = _ffn2.forward(_ffnDrop.forward(functional.gelu(_ffn1.forward(_norm2.forward(h)))));
        h = (h + _ffnDrop.forward(ffn)) * mask3;

        // Residual within-replay inconsistency contrast: compare each window against replay mean
        Tensor validCount = windowMask.sum(dim: 1, keepdim: true).clamp_min(1f).unsqueeze(-1); // [B, 1, 1]
        Tensor replayMean = h.sum(dim: 1, keepdim: true) / validCount;                        // [B, 1, D]
        Tensor absDiff = (h - replayMean).abs() * mask3;
        Tensor contrast = _ffnDrop.forward(functional.gelu(_inconsistencyProj.forward(cat([h, absDiff], dim: -1))));
        h = _outNorm.forward(h + contrast) * mask3;

        return h.MoveToOuterDisposeScope();
    }

    Tensor BuildSinusoidalPosEncoding(Tensor relPositions)
    {
        if (_cachedPosFreqs is null ||
            _cachedPosFreqs.IsInvalid ||
            _cachedPosFreqs.device != relPositions.device ||
            _cachedPosFreqs.dtype != relPositions.dtype)
        {
            _cachedPosFreqs?.Dispose();
            using (no_grad())
            {
                using Tensor raw = tensor(BaseFreqs, dtype: relPositions.dtype, device: relPositions.device);
                _cachedPosFreqs = (raw * MathF.PI).detach().DetachFromDisposeScope();
            }
        }

        Tensor angles = relPositions.unsqueeze(-1) * _cachedPosFreqs; // [B, K, 5]
        return cat([sin(angles), cos(angles)], dim: -1); // [B, K, 10]
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            _cachedPosFreqs?.Dispose();
            _cachedPosFreqs = null;
        }
        base.Dispose(disposing);
    }
}
