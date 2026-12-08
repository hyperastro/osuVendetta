using osuVendetta.Core.Anticheat.Data;
using osuVendetta.Core.AntiCheat;
using osuVendetta.Core.Replays;
using osuVendetta.Core.Replays.Data;
using osuVendetta.VendettaNet.Modules;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace osuVendetta.VendettaNet;

/// <summary>
/// Hierarchical Multi-Scale Conv1d + BiGRU + Masked Attentive Statistics Pooling +
/// Cross-Window Self-Attention + Gated Attention MIL architecture for pure-.osr cheat detection.
/// </summary>
public sealed class VendettaNetModel : Module<ModelBatchInput, ModelBatchOutput>, IAntiCheatModel
{
    public DeviceType Device { get; private set; } = DeviceType.CPU;
    public AntiCheatModelConfig Config { get; }
    public int MaxBatchSize { get; } = 64;

    // Stage 1: Multi-scale local convolutional stem + 4x temporal downsampling
    readonly Conv1d _stemK3;
    readonly Conv1d _stemK7;
    readonly Conv1d _stemK15;
    readonly GroupNorm _stemNorm;
    readonly Conv1d _stemProj;
    readonly DownsampleResConvBlock _down1;
    readonly DownsampleResConvBlock _down2;

    // Stage 2: Window-level meso-scale BiGRU encoder + Attentive Stats Pooling
    readonly GRU _gru;
    readonly Linear _gruProj;
    readonly LayerNorm _gruNorm;
    readonly Dropout _gruDropout;
    readonly MaskedAttentiveStatsPooling _windowPool;
    readonly Linear _windowHead;

    // Stage 3: Replay-level cross-window self-attention + Gated MIL aggregator
    readonly CrossWindowAttentionBlock _crossWindowAttn;
    readonly GatedMilAggregator _milAggregator;

    readonly object _inferenceLock = new();

    public VendettaNetModel() : this(VendettaNetConfigProvider.CreateConfig())
    {
    }

    public VendettaNetModel(AntiCheatModelConfig config) : base("VendettaNet")
    {
        Config = config;
        int d = config.HiddenSize;
        int branchCh = 32;
        int stemConcatCh = branchCh * 3; // 96

        // Stage 1
        _stemK3 = Conv1d(config.InputSize, branchCh, kernel_size: 3, padding: 1, bias: false);
        _stemK7 = Conv1d(config.InputSize, branchCh, kernel_size: 7, padding: 3, bias: false);
        _stemK15 = Conv1d(config.InputSize, branchCh, kernel_size: 15, padding: 7, bias: false);
        _stemNorm = GroupNorm(8, stemConcatCh);
        _stemProj = Conv1d(stemConcatCh, d, kernel_size: 1, bias: false);

        _down1 = new DownsampleResConvBlock("down1", d, config.Dropout * 0.5);
        _down2 = new DownsampleResConvBlock("down2", d, config.Dropout * 0.5);

        // Stage 2
        _gru = GRU(
            inputSize: d,
            hiddenSize: d,
            numLayers: config.LayerCount,
            batchFirst: true,
            bidirectional: true,
            dropout: config.LayerCount > 1 ? config.Dropout : 0.0);
        _gruProj = Linear(d * 2, d);
        _gruNorm = LayerNorm(d);
        _gruDropout = Dropout(config.Dropout);
        _windowPool = new MaskedAttentiveStatsPooling("window_pool", d);
        _windowHead = Linear(d, config.OutputSize);

        // Stage 3
        _crossWindowAttn = new CrossWindowAttentionBlock("cross_window_attn", d, numHeads: 4, config.Dropout);
        _milAggregator = new GatedMilAggregator("mil_aggregator", d, config.ModContextSize, config.OutputSize, config.Dropout);

        RegisterComponents();
        Reset();
    }

    public void SetDevice(DeviceType device)
    {
        Device = device;
        _to(device, 0, false);
    }

    /// <summary>
    /// Encodes a batch of windows [N, W, F] + mask [N, W] into window embeddings [N, D]
    /// and per-window auxiliary logits [N, C].
    /// </summary>
    (Tensor Embeddings, Tensor WindowLogits) EncodeWindows(Tensor features, Tensor frameMask)
    {
        using IDisposable scope = NewDisposeScope();

        // features: [N, W, F] -> [N, F, W]; frameMask: [N, W] -> [N, 1, W]
        Tensor x = features.transpose(1, 2);
        Tensor m = frameMask.unsqueeze(1);

        // Stage 1: Multi-scale conv stem (micro-scale frametime/snap/key features)
        Tensor b3 = _stemK3.forward(x);
        Tensor b7 = _stemK7.forward(x);
        Tensor b15 = _stemK15.forward(x);
        Tensor stem = cat([b3, b7, b15], dim: 1);
        stem = functional.gelu(_stemNorm.forward(stem));
        stem = _stemProj.forward(stem) * m;

        (Tensor d1, Tensor m1) = _down1.forward(stem, m);
        (Tensor d2, Tensor m2) = _down2.forward(d1, m1);

        // Stage 2: BiGRU over downsampled steps [N, L=W/4, D]
        Tensor seqIn = d2.transpose(1, 2);
        Tensor seqMask = m2.squeeze(1); // [N, L]

        (Tensor gruOut, Tensor gruHn) = _gru.forward(seqIn);
        gruHn.Dispose();

        Tensor projected = _gruDropout.forward(_gruProj.forward(gruOut));
        Tensor seqOut = _gruNorm.forward(seqIn + projected) * seqMask.unsqueeze(-1);

        // Attentive Statistics Pooling (mean + std across valid steps)
        Tensor windowEmbeddings = _windowPool.forward(seqOut, seqMask); // [N, D]
        Tensor windowLogits = _windowHead.forward(windowEmbeddings);     // [N, C]

        return (windowEmbeddings.MoveToOuterDisposeScope(), windowLogits.MoveToOuterDisposeScope());
    }

    public override ModelBatchOutput forward(ModelBatchInput input)
    {
        using IDisposable scope = NewDisposeScope();

        long b = input.Features.shape[0];
        long k = input.Features.shape[1];
        long w = input.Features.shape[2];
        long f = input.Features.shape[3];

        Tensor flatFeatures = input.Features.reshape(b * k, w, f);
        Tensor flatMask = input.FrameMask.reshape(b * k, w);

        (Tensor flatEmb, Tensor flatWinLogits) = EncodeWindows(flatFeatures, flatMask);

        Tensor winEmb = flatEmb.reshape(b, k, Config.HiddenSize) * input.WindowMask.unsqueeze(-1);
        Tensor winLogits = flatWinLogits.reshape(b, k, Config.OutputSize);

        // Stage 3: Replay-level cross-window reasoning + Gated Attention MIL
        Tensor contextualized = _crossWindowAttn.forward(winEmb, input.WindowMask, input.WindowRelativePositions);
        (Tensor replayLogits, Tensor attnWeights) = _milAggregator.forward(contextualized, input.WindowMask, input.ModContext);

        return new ModelBatchOutput
        {
            ReplayLogits = replayLogits.MoveToOuterDisposeScope(),
            WindowLogits = winLogits.MoveToOuterDisposeScope(),
            AttentionWeights = attnWeights.MoveToOuterDisposeScope()
        };
    }

    public ModelBatchOutput ForwardBatch(ModelBatchInput input, bool isTraining)
    {
        if (isTraining)
        {
            if (!training) train();
        }
        else
        {
            if (training) eval();
        }

        return forward(input);
    }

    public AntiCheatModelResult RunInference(ReplayTokens tokens)
    {
        if (!tokens.HasFrames)
        {
            return new AntiCheatModelResult
            {
                ReplayProbability = 0f,
                ReplayLogit = 0f,
                Segments = [],
                SegmentLogits = [],
                SegmentAttentionWeights = [],
                ClassProbabilities = new float[Config.OutputSize]
            };
        }

        // Feature extraction + sliding windows runs lock-free on CPU
        ReplayWindowData windows = ReplayFeatureExtractor.ExtractWindows(
            tokens.RawFrames,
            tokens.Mods,
            windowSize: Config.StepsPerChunk,
            stride: Config.WindowStride,
            maxWindows: 0,
            isTraining: false);

        Device dev = torch.device(Device);

        lock (_inferenceLock)
        {
            if (training)
                eval();

            using IDisposable noGrad = no_grad();
            using IDisposable scope = NewDisposeScope();

            int totalWindows = windows.WindowCount;
            List<Tensor> embChunks = new();
            List<Tensor> logitChunks = new();

            // Micro-batch Stage 1+2 windows to keep VRAM bounded on marathon replays
            for (int start = 0; start < totalWindows; start += MaxBatchSize)
            {
                int count = Math.Min(MaxBatchSize, totalWindows - start);
                int featOffset = start * windows.WindowSize * windows.FeatureCount;
                int featLen = count * windows.WindowSize * windows.FeatureCount;
                int maskOffset = start * windows.WindowSize;
                int maskLen = count * windows.WindowSize;

                float[] featSlice = new float[featLen];
                Array.Copy(windows.Features, featOffset, featSlice, 0, featLen);

                float[] maskSlice = new float[maskLen];
                Array.Copy(windows.FrameMask, maskOffset, maskSlice, 0, maskLen);

                using Tensor featTensor = tensor(featSlice, [count, windows.WindowSize, windows.FeatureCount], dtype: ScalarType.Float32, device: dev);
                using Tensor maskTensor = tensor(maskSlice, [count, windows.WindowSize], dtype: ScalarType.Float32, device: dev);

                (Tensor emb, Tensor winLogits) = EncodeWindows(featTensor, maskTensor);
                embChunks.Add(emb);
                logitChunks.Add(winLogits);
            }

            Tensor allEmb = cat(embChunks, dim: 0).unsqueeze(0);        // [1, K, D]
            Tensor allWinLogits = cat(logitChunks, dim: 0).unsqueeze(0); // [1, K, C]

            Tensor winMask = ones([1, totalWindows], dtype: ScalarType.Float32, device: dev);
            Tensor relPos = tensor(windows.WindowRelativePositions, [1, totalWindows], dtype: ScalarType.Float32, device: dev);
            Tensor modCtx = tensor(windows.ModContext, [1, Config.ModContextSize], dtype: ScalarType.Float32, device: dev);

            Tensor contextualized = _crossWindowAttn.forward(allEmb, winMask, relPos);
            (Tensor replayLogits, Tensor attnWeights) = _milAggregator.forward(contextualized, winMask, modCtx);

            Tensor replayProbs = sigmoid(replayLogits);
            Tensor winProbs = sigmoid(allWinLogits);

            float[] classLogitsArr = replayLogits.ToArray<float>();
            float[] classProbsArr = replayProbs.ToArray<float>();
            float[] attnArr = attnWeights.ToArray<float>();

            // Primary segment score uses channel 0 (or max across cheat classes when multi-label)
            Tensor primaryWinLogits = Config.OutputSize == 1
                ? allWinLogits.squeeze(0).squeeze(-1)
                : allWinLogits.squeeze(0).max(dim: -1).values;

            Tensor primaryWinProbs = sigmoid(primaryWinLogits);

            float replayLogit = Config.OutputSize == 1 ? classLogitsArr[0] : classLogitsArr.Max();
            float replayProb = Config.OutputSize == 1 ? classProbsArr[0] : classProbsArr.Max();

            return new AntiCheatModelResult
            {
                ReplayProbability = replayProb,
                ReplayLogit = replayLogit,
                Segments = primaryWinProbs.ToArray<float>(),
                SegmentLogits = primaryWinLogits.ToArray<float>(),
                SegmentAttentionWeights = attnArr,
                SegmentStartMs = windows.WindowStartMs,
                SegmentEndMs = windows.WindowEndMs,
                ClassProbabilities = classProbsArr
            };
        }
    }

    public void Reset()
    {
        using IDisposable noGrad = no_grad();

        foreach ((string name, Parameter param) in named_parameters())
        {
            if (name.EndsWith("bias", StringComparison.Ordinal))
            {
                param.fill_(0f);
            }
            else if (param.dim() == 1)
            {
                // LayerNorm / GroupNorm scale weights must initialize to 1, never 0
                param.fill_(1f);
            }
            else if (name.Contains("headOut", StringComparison.OrdinalIgnoreCase) ||
                     name.Contains("windowHead", StringComparison.OrdinalIgnoreCase))
            {
                nn.init.xavier_uniform_(param, gain: 0.2);
            }
            else if (name.Contains("gru", StringComparison.OrdinalIgnoreCase) || param.dim() == 2)
            {
                nn.init.xavier_uniform_(param);
            }
            else
            {
                nn.init.kaiming_normal_(param, nonlinearity: nn.init.NonlinearityType.ReLU);
            }
        }
    }

    public void Load(BinaryReader reader)
    {
        load(reader, strict: true);
    }

    public void Save(BinaryWriter writer)
    {
        save(writer);
    }

    public IEnumerable<Parameter> GetParameters() => parameters();
}
