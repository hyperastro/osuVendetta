using osuVendetta.Core.Anticheat.Data;
using osuVendetta.Core.AntiCheat;
using osuVendetta.Core.Replays;
using osuVendetta.Core.Replays.Data;
using osuVendetta.Core.Utility;
using osuVendetta.VendettaNet.Modules;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace osuVendetta.VendettaNet;

/// <summary>
/// VendettaNet v5: Hierarchical Multi-Scale Conv1d (with MaskedGroupNorm + fused full-window fast path
/// + Multi-Head Micro-Skip + Click-Aligned Press-Edge Pooling + 2x Stride / Dilated ResConv) + BiGRU
/// + Multi-Head Masked Attentive Stats Pooling + Nyquist-Safe Cross-Window Self-Attention with ALiBi
/// relative temporal bias + 4-Head Gated MIL + Post-Projected Global Stats + Auxiliary Subtype Head
/// + 2-Parameter Platt Calibration &amp; Batched 4-View TTA.
/// </summary>
public sealed class VendettaNetModel : Module<ModelBatchInput, ModelBatchOutput>, IAntiCheatModel
{
    static readonly ReplaySymmetryTransform[] TtaTransforms =
    [
        ReplaySymmetryTransform.Identity,
        new ReplaySymmetryTransform(FlipX: true, FlipY: false, SwapKeys: false),
        new ReplaySymmetryTransform(FlipX: false, FlipY: true, SwapKeys: false),
        new ReplaySymmetryTransform(FlipX: false, FlipY: false, SwapKeys: true)
    ];

    const float ChunkLogSumExpBeta = 1.5f;
    const string LogitTemperatureBufferName = "logit_temperature";
    const string LogitBiasBufferName = "logit_bias";

    public DeviceType Device { get; private set; } = DeviceType.CPU;
    public AntiCheatModelConfig Config { get; }
    public int MaxBatchSize => Device == DeviceType.CUDA ? 256 : 64;

    public float Temperature
    {
        get
        {
            using Tensor cpuTemp = GetTemperatureBuffer().cpu();
            float t = cpuTemp.item<float>();
            return float.IsFinite(t) && t > 1e-3f ? t : 1f;
        }
    }

    public float LogitBias
    {
        get
        {
            using Tensor cpuBias = GetLogitBiasBuffer().cpu();
            float b = cpuBias.item<float>();
            return float.IsFinite(b) ? b : 0f;
        }
    }

    Tensor GetTemperatureBuffer() =>
        get_buffer(LogitTemperatureBufferName)
        ?? throw new InvalidOperationException($"Registered buffer '{LogitTemperatureBufferName}' is missing.");

    Tensor GetLogitBiasBuffer() =>
        get_buffer(LogitBiasBufferName)
        ?? throw new InvalidOperationException($"Registered buffer '{LogitBiasBufferName}' is missing.");

    // Stage 1: Padding-aware multi-scale local convolutional stem + high-res micro-skip + press-aligned pooling + 2x downsampling & dilated conv
    readonly Conv1d _stemK3;
    readonly Conv1d _stemK7;
    readonly Conv1d _stemK15;
    readonly MaskedGroupNorm1d _stemNorm;
    readonly Conv1d _stemProj;
    readonly Linear _microProj;
    readonly MaskedAttentiveStatsPooling _microPool;
    readonly MaskedAttentiveStatsPooling _pressPool;
    readonly DownsampleResConvBlock _down1;
    readonly DownsampleResConvBlock _down2;

    // Stage 2: Window-level meso-scale BiGRU encoder + Attentive Stats Pooling + Micro/Meso Fusion
    readonly GRU _gru;
    readonly Linear _gruProj;
    readonly LayerNorm _gruNorm;
    readonly Dropout _gruDropout;
    readonly MaskedAttentiveStatsPooling _windowPool;
    readonly Linear _windowFuse;
    readonly LayerNorm _windowFuseNorm;
    readonly Linear _windowHead;

    // Stage 3: Replay-level cross-window self-attention + 4-Head Gated MIL + Global Stats aggregator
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
        int microDim = Math.Max(32, d / 2);
        int branchCh = 32;
        int stemConcatCh = branchCh * 3; // 96

        // Stage 1
        _stemK3 = Conv1d(config.InputSize, branchCh, kernel_size: 3, padding: 1, bias: false);
        _stemK7 = Conv1d(config.InputSize, branchCh, kernel_size: 7, padding: 3, bias: false);
        _stemK15 = Conv1d(config.InputSize, branchCh, kernel_size: 15, padding: 7, bias: false);
        _stemNorm = new MaskedGroupNorm1d("stem_norm", 8, stemConcatCh);
        _stemProj = Conv1d(stemConcatCh, d, kernel_size: 1, bias: false);

        // Full-resolution (W=512) multi-head micro-feature pooling + click-aligned press-edge pooling
        // Preserves 1-frame dt/tap/snap signatures and exact cursor+tap alignment around clicks
        _microProj = Linear(d, microDim);
        _microPool = new MaskedAttentiveStatsPooling("micro_pool", microDim, numHeads: 4);
        _pressPool = new MaskedAttentiveStatsPooling("press_pool", microDim, numHeads: 4);

        // 2x temporal downsampling (512 -> 256, ~33ms/step) + dilated residual conv (preserves high-BPM stream resolution)
        _down1 = new DownsampleResConvBlock("down1", d, config.Dropout * 0.5, stride: 2, dilation: 1);
        _down2 = new DownsampleResConvBlock("down2", d, config.Dropout * 0.5, stride: 1, dilation: 2);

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
        _windowPool = new MaskedAttentiveStatsPooling("window_pool", d, numHeads: 4);
        _windowFuse = Linear(d + microDim * 2, d);
        _windowFuseNorm = LayerNorm(d);
        _windowHead = Linear(d, config.OutputSize);

        // Stage 3
        _crossWindowAttn = new CrossWindowAttentionBlock("cross_window_attn", d, numHeads: 4, config.Dropout);
        _milAggregator = new GatedMilAggregator(
            "mil_aggregator",
            d,
            config.ModContextSize,
            config.GlobalStatsSize,
            config.OutputSize,
            config.Dropout);

        register_buffer(LogitTemperatureBufferName, tensor(1.0f, dtype: ScalarType.Float32));
        register_buffer(LogitBiasBufferName, tensor(0.0f, dtype: ScalarType.Float32));

        RegisterComponents();
        Reset();
    }

    public void SetDevice(DeviceType device)
    {
        if (device == DeviceType.CUDA)
            TorchDeviceHelper.EnableCudaOptimizations();

        Device = device;
        _to(device, 0, false);
    }

    public void SetTemperature(float temperature)
    {
        float clamped = Math.Clamp(float.IsFinite(temperature) ? temperature : 1.0f, 0.1f, 10.0f);
        using IDisposable noGrad = no_grad();
        GetTemperatureBuffer().fill_(clamped);
    }

    public void SetCalibration(float temperature, float logitBias)
    {
        float clampedTemp = Math.Clamp(float.IsFinite(temperature) ? temperature : 1.0f, 0.1f, 10.0f);
        float clampedBias = Math.Clamp(float.IsFinite(logitBias) ? logitBias : 0.0f, -5.0f, 5.0f);
        using IDisposable noGrad = no_grad();
        GetTemperatureBuffer().fill_(clampedTemp);
        GetLogitBiasBuffer().fill_(clampedBias);
    }

    /// <summary>
    /// Encodes a batch of active windows [N, W, F] + mask [N, W] into window embeddings [N, D]
    /// and per-window auxiliary logits [N, C].
    /// When <paramref name="allFramesValid"/> is true, uses fused native GroupNorm (~5x faster, mathematically identical).
    /// </summary>
    (Tensor Embeddings, Tensor WindowLogits) EncodeWindows(Tensor features, Tensor frameMask, bool allFramesValid)
    {
        using IDisposable scope = NewDisposeScope();

        // features: [N, W, F] -> [N, F, W]; frameMask: [N, W] -> [N, 1, W]
        Tensor m = frameMask.unsqueeze(1);
        Tensor x = allFramesValid ? features.transpose(1, 2) : features.transpose(1, 2) * m;

        // Stage 1: Multi-scale conv stem with padding-aware (or fused full-window) normalization
        Tensor b3 = _stemK3.forward(x);
        Tensor b7 = _stemK7.forward(x);
        Tensor b15 = _stemK15.forward(x);
        Tensor stem = cat([b3, b7, b15], dim: 1);

        if (allFramesValid)
        {
            stem = functional.gelu(_stemNorm.forward(stem, m, allFramesValid: true));
            stem = _stemProj.forward(stem);
        }
        else
        {
            stem = functional.gelu(_stemNorm.forward(stem, m, allFramesValid: false)) * m;
            stem = _stemProj.forward(stem) * m;
        }

        // High-resolution micro-skip branch over full 512-frame stem before temporal downsampling
        Tensor microIn = allFramesValid
            ? _microProj.forward(stem.transpose(1, 2))
            : _microProj.forward(stem.transpose(1, 2)) * frameMask.unsqueeze(-1);
        Tensor microPool = _microPool.forward(microIn, frameMask, allFramesValid); // [N, D/2]

        // Click-aligned micro-pooling over +-1 frame dilated key-press neighborhoods
        Tensor rawPress = features.select(2, ReplayFeatureExtractor.PressEdgeFeatureIndex); // [N, W]
        Tensor pressValid = allFramesValid ? rawPress : rawPress * frameMask;
        Tensor pressMask = functional.max_pool1d(pressValid.unsqueeze(1), kernel_size: 3, stride: 1, padding: 1).squeeze(1);
        if (!allFramesValid)
            pressMask = pressMask * frameMask;
        Tensor pressPool = _pressPool.forward(microIn, pressMask, allFramesValid: false); // [N, D/2]

        (Tensor d1, Tensor m1) = _down1.forward(stem, m, allFramesValid);
        (Tensor d2, Tensor m2) = _down2.forward(d1, m1, allFramesValid);

        // Stage 2: BiGRU over 2x downsampled steps [N, L=W/2, D]
        Tensor seqMask = m2.squeeze(1); // [N, L]
        Tensor seqIn = allFramesValid ? d2.transpose(1, 2) : d2.transpose(1, 2) * seqMask.unsqueeze(-1);

        (Tensor gruOut, Tensor gruHn) = _gru.forward(seqIn);
        gruHn.Dispose();

        Tensor seqOut;
        if (allFramesValid)
        {
            Tensor projected = _gruDropout.forward(_gruProj.forward(gruOut));
            seqOut = _gruNorm.forward(seqIn + projected);
        }
        else
        {
            Tensor seqMask3 = seqMask.unsqueeze(-1);
            Tensor projected = _gruDropout.forward(_gruProj.forward(gruOut * seqMask3));
            seqOut = _gruNorm.forward(seqIn + projected) * seqMask3;
        }

        // Multi-Head Attentive Statistics Pooling + Micro-Skip + Click-Aligned Fusion
        Tensor mesoPool = _windowPool.forward(seqOut, seqMask, allFramesValid); // [N, D]
        Tensor windowEmbeddings = functional.gelu(
            _windowFuseNorm.forward(_windowFuse.forward(cat([mesoPool, microPool, pressPool], dim: -1)))); // [N, D]
        Tensor windowLogits = _windowHead.forward(windowEmbeddings); // [N, C]

        return (windowEmbeddings.MoveToOuterDisposeScope(), windowLogits.MoveToOuterDisposeScope());
    }

    public override ModelBatchOutput forward(ModelBatchInput input)
    {
        using IDisposable scope = NewDisposeScope();

        long b = input.Features.shape[0];
        long k = input.Features.shape[1];
        long w = input.Features.shape[2];
        long f = input.Features.shape[3];
        long bk = b * k;

        Tensor flatFeatures = input.Features.reshape(bk, w, f);
        Tensor flatMask = input.FrameMask.reshape(bk, w);

        Tensor flatEmb;
        Tensor flatWinLogits;

        if (input.ActiveFullWindowIndices is not null && input.ActivePartialWindowIndices is not null)
        {
            // Zero-sync CPU-partitioned path: ~97% full windows hit fused native GroupNorm, ~3% partial windows use masked norm
            long[] fullArr = input.ActiveFullWindowIndices;
            long[] partArr = input.ActivePartialWindowIndices;
            Device dev = flatFeatures.device;

            if (fullArr.Length == bk && partArr.Length == 0)
            {
                (flatEmb, flatWinLogits) = EncodeWindows(flatFeatures, flatMask, allFramesValid: true);
            }
            else if (partArr.Length == bk && fullArr.Length == 0)
            {
                (flatEmb, flatWinLogits) = EncodeWindows(flatFeatures, flatMask, allFramesValid: false);
            }
            else
            {
                flatEmb = zeros([bk, Config.HiddenSize], dtype: flatFeatures.dtype, device: dev);
                flatWinLogits = zeros([bk, Config.OutputSize], dtype: flatFeatures.dtype, device: dev);

                if (fullArr.Length > 0)
                {
                    Tensor fullIdx = tensor(fullArr, dtype: ScalarType.Int64, device: dev);
                    (Tensor fEmb, Tensor fLogits) = EncodeWindows(
                        flatFeatures.index_select(0, fullIdx),
                        flatMask.index_select(0, fullIdx),
                        allFramesValid: true);

                    flatEmb = flatEmb.index_copy(0, fullIdx, fEmb);
                    flatWinLogits = flatWinLogits.index_copy(0, fullIdx, fLogits);
                }

                if (partArr.Length > 0)
                {
                    Tensor partIdx = tensor(partArr, dtype: ScalarType.Int64, device: dev);
                    (Tensor pEmb, Tensor pLogits) = EncodeWindows(
                        flatFeatures.index_select(0, partIdx),
                        flatMask.index_select(0, partIdx),
                        allFramesValid: false);

                    flatEmb = flatEmb.index_copy(0, partIdx, pEmb);
                    flatWinLogits = flatWinLogits.index_copy(0, partIdx, pLogits);
                }
            }
        }
        else
        {
            // Fallback when caller does not supply precomputed CPU indices
            Tensor flatWinMask = input.WindowMask.reshape(bk);
            Tensor activeIdx = flatWinMask.nonzero().squeeze(-1);

            if (activeIdx.shape[0] == bk)
            {
                (flatEmb, flatWinLogits) = EncodeWindows(flatFeatures, flatMask, allFramesValid: false);
            }
            else if (activeIdx.shape[0] > 0)
            {
                (Tensor activeEmb, Tensor activeLogits) = EncodeWindows(
                    flatFeatures.index_select(0, activeIdx),
                    flatMask.index_select(0, activeIdx),
                    allFramesValid: false);

                flatEmb = zeros([bk, Config.HiddenSize], dtype: activeEmb.dtype, device: activeEmb.device)
                    .index_copy(0, activeIdx, activeEmb);
                flatWinLogits = zeros([bk, Config.OutputSize], dtype: activeLogits.dtype, device: activeLogits.device)
                    .index_copy(0, activeIdx, activeLogits);
            }
            else
            {
                flatEmb = zeros([bk, Config.HiddenSize], dtype: flatFeatures.dtype, device: flatFeatures.device);
                flatWinLogits = zeros([bk, Config.OutputSize], dtype: flatFeatures.dtype, device: flatFeatures.device);
            }
        }

        Tensor winEmb = flatEmb.reshape(b, k, Config.HiddenSize) * input.WindowMask.unsqueeze(-1);
        Tensor winLogits = flatWinLogits.reshape(b, k, Config.OutputSize);

        // Stage 3: Replay-level cross-window reasoning + 4-Head Gated Attention MIL + Global Stats + Subtype Head
        Tensor contextualized = _crossWindowAttn.forward(winEmb, input.WindowMask, input.WindowRelativePositions);
        (Tensor replayLogits, Tensor attnWeights, Tensor subtypeLogits) = _milAggregator.forward(
            contextualized,
            input.WindowMask,
            input.ModContext,
            input.GlobalStats);

        return new ModelBatchOutput
        {
            ReplayLogits = replayLogits.MoveToOuterDisposeScope(),
            WindowLogits = winLogits.MoveToOuterDisposeScope(),
            AttentionWeights = attnWeights.MoveToOuterDisposeScope(),
            SubtypeLogits = subtypeLogits.MoveToOuterDisposeScope()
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
        return RunInference(tokens, Config.UseTtaByDefault);
    }

    public AntiCheatModelResult RunInference(ReplayTokens tokens, bool useTta)
    {
        return RunInferenceBatch([tokens], useTta)[0];
    }

    public AntiCheatModelResult[] RunInferenceBatch(IReadOnlyList<ReplayTokens> replays, bool useTta)
    {
        int replayCount = replays.Count;
        if (replayCount == 0)
            return [];

        AntiCheatModelResult[] results = new AntiCheatModelResult[replayCount];
        List<int> validReplaySlots = new(replayCount);

        for (int r = 0; r < replayCount; r++)
        {
            if (replays[r].HasFrames)
                validReplaySlots.Add(r);
            else
                results[r] = CreateEmptyResult();
        }

        if (validReplaySlots.Count == 0)
            return results;

        // 1. CPU feature extraction (parallel across replays; TTA views derived in O(1) column flips/swaps)
        int numValid = validReplaySlots.Count;
        int viewsPerReplay = useTta ? TtaTransforms.Length : 1;
        ReplayWindowData[][] perReplayViews = new ReplayWindowData[numValid][];

        void ExtractForReplay(int idx)
        {
            ReplayTokens tok = replays[validReplaySlots[idx]];
            ReplayWindowData baseWin = ReplayFeatureExtractor.ExtractWindows(
                tok.RawFrames,
                tok.Mods,
                windowSize: Config.StepsPerChunk,
                stride: Config.WindowStride,
                maxWindows: 0,
                isTraining: false,
                deterministicTransform: ReplaySymmetryTransform.Identity);

            if (!useTta)
            {
                perReplayViews[idx] = [baseWin];
                return;
            }

            ReplayWindowData[] views = new ReplayWindowData[TtaTransforms.Length];
            views[0] = baseWin;
            for (int v = 1; v < TtaTransforms.Length; v++)
                views[v] = ReplayFeatureExtractor.DeriveSymmetryView(baseWin, TtaTransforms[v]);

            perReplayViews[idx] = views;
        }

        if (numValid == 1)
            ExtractForReplay(0);
        else
            Parallel.For(0, numValid, ExtractForReplay);

        // Flatten all views across all replays and partition windows into full vs partial on CPU
        int totalViews = numValid * viewsPerReplay;
        ReplayWindowData[] flatViews = new ReplayWindowData[totalViews];
        int[] viewWinOffset = new int[totalViews];
        int totalWindows = 0;

        for (int r = 0; r < numValid; r++)
        {
            for (int v = 0; v < viewsPerReplay; v++)
            {
                int flatIdx = r * viewsPerReplay + v;
                ReplayWindowData vd = perReplayViews[r][v];
                flatViews[flatIdx] = vd;
                viewWinOffset[flatIdx] = totalWindows;
                totalWindows += vd.WindowCount;
            }
        }

        int wSize = Config.StepsPerChunk;
        int fCount = Config.FeaturesPerStep;
        int winFeatStride = wSize * fCount;

        List<(int ViewIdx, int LocalWinIdx, int GlobalWinIdx)> fullWindows = new(totalWindows);
        List<(int ViewIdx, int LocalWinIdx, int GlobalWinIdx)> partialWindows = new(Math.Max(4, totalViews));

        for (int vi = 0; vi < totalViews; vi++)
        {
            ReplayWindowData vd = flatViews[vi];
            int baseOff = viewWinOffset[vi];
            for (int lw = 0; lw < vd.WindowCount; lw++)
            {
                int validLen = lw < vd.WindowValidLengths.Length ? vd.WindowValidLengths[lw] : wSize;
                if (validLen == wSize)
                    fullWindows.Add((vi, lw, baseOff + lw));
                else
                    partialWindows.Add((vi, lw, baseOff + lw));
            }
        }

        // Build Stage 3 chunk plan for every view (grouped by length L so all matching lengths run in ONE GPU batch!)
        int chunkSize = Config.Stage3ChunkSize;
        int chunkStride = Math.Max(1, Math.Min(Config.Stage3ChunkStride, Math.Max(1, chunkSize)));

        List<Stage3Task>[] viewTasks = new List<Stage3Task>[totalViews];
        Dictionary<int, List<Stage3Task>> tasksByLength = new();

        for (int vi = 0; vi < totalViews; vi++)
        {
            ReplayWindowData vd = flatViews[vi];
            int k = vd.WindowCount;
            int gBase = viewWinOffset[vi];
            List<Stage3Task> tasks = new();

            if (chunkSize <= 0 || k <= chunkSize)
            {
                Stage3Task t = new(vi, 0, k, gBase);
                tasks.Add(t);
                AddTaskByLength(tasksByLength, k, t);
            }
            else
            {
                for (int s = 0; s + chunkSize <= k; s += chunkStride)
                {
                    Stage3Task t = new(vi, s, chunkSize, gBase + s);
                    tasks.Add(t);
                    AddTaskByLength(tasksByLength, chunkSize, t);
                }

                int lastStart = k - chunkSize;
                if (tasks.Count == 0 || tasks[^1].LocalStart != lastStart)
                {
                    Stage3Task t = new(vi, lastStart, chunkSize, gBase + lastStart);
                    tasks.Add(t);
                    AddTaskByLength(tasksByLength, chunkSize, t);
                }
            }

            viewTasks[vi] = tasks;
        }

        float temp;
        float bias;
        float[] allPrimaryWinLogitsHost;

        lock (_inferenceLock)
        {
            if (training)
                eval();

            temp = Temperature;
            bias = LogitBias;

            using IDisposable noGrad = no_grad();
            using IDisposable scope = NewDisposeScope();

            Device dev = torch.device(Device);
            int d = Config.HiddenSize;
            int cOut = Config.OutputSize;
            int microBatch = MaxBatchSize;

            // 2. Batched Stage 1+2 across all replays & all TTA views (fused native GroupNorm on full windows!)
            Tensor allEmb = zeros([totalWindows, d], dtype: ScalarType.Float32, device: dev);
            Tensor allPrimaryWinLogits = zeros([totalWindows], dtype: ScalarType.Float32, device: dev);

            void EncodeWindowList(List<(int ViewIdx, int LocalWinIdx, int GlobalWinIdx)> list, bool allValid)
            {
                for (int start = 0; start < list.Count; start += microBatch)
                {
                    int count = Math.Min(microBatch, list.Count - start);
                    float[] featBuf = new float[count * winFeatStride];
                    float[] maskBuf = allValid ? [] : new float[count * wSize];
                    long[] dstIdx = new long[count];

                    for (int j = 0; j < count; j++)
                    {
                        (int vi, int lw, int gw) = list[start + j];
                        ReplayWindowData vd = flatViews[vi];
                        Array.Copy(vd.Features, lw * winFeatStride, featBuf, j * winFeatStride, winFeatStride);
                        if (!allValid)
                            Array.Copy(vd.FrameMask, lw * wSize, maskBuf, j * wSize, wSize);
                        dstIdx[j] = gw;
                    }

                    using Tensor featTensor = tensor(featBuf, [count, wSize, fCount], dtype: ScalarType.Float32, device: dev);
                    using Tensor maskTensor = allValid
                        ? ones([count, wSize], dtype: ScalarType.Float32, device: dev)
                        : tensor(maskBuf, [count, wSize], dtype: ScalarType.Float32, device: dev);

                    (Tensor emb, Tensor winLogits) = EncodeWindows(featTensor, maskTensor, allValid);
                    Tensor primary = cOut == 1
                        ? winLogits.squeeze(-1)
                        : winLogits.max(dim: -1).values;

                    using Tensor idxTensor = tensor(dstIdx, dtype: ScalarType.Int64, device: dev);
                    allEmb.index_copy_(0, idxTensor, emb);
                    allPrimaryWinLogits.index_copy_(0, idxTensor, primary);

                    emb.Dispose();
                    winLogits.Dispose();
                    primary.Dispose();
                }
            }

            if (fullWindows.Count > 0)
                EncodeWindowList(fullWindows, allValid: true);
            if (partialWindows.Count > 0)
                EncodeWindowList(partialWindows, allValid: false);

            allPrimaryWinLogitsHost = allPrimaryWinLogits.cpu().ToArray<float>();

            // 3. Batched Stage 3 grouped by sequence length L (one batched GPU call per distinct L!)
            int mSize = Config.ModContextSize;
            int gSize = Config.GlobalStatsSize;

            foreach (KeyValuePair<int, List<Stage3Task>> kv in tasksByLength)
            {
                int seqLen = kv.Key;
                List<Stage3Task> group = kv.Value;
                int batchN = group.Count;

                long[] gatherIdx = new long[batchN * seqLen];
                float[] relPosBuf = new float[batchN * seqLen];
                float[] modCtxBuf = new float[batchN * mSize];
                float[] gStatsBuf = new float[batchN * gSize];

                for (int i = 0; i < batchN; i++)
                {
                    Stage3Task task = group[i];
                    ReplayWindowData vd = flatViews[task.ViewIdx];

                    for (int s = 0; s < seqLen; s++)
                        gatherIdx[i * seqLen + s] = task.GlobalStart + s;

                    Array.Copy(vd.WindowRelativePositions, task.LocalStart, relPosBuf, i * seqLen, seqLen);
                    Array.Copy(vd.ModContext, 0, modCtxBuf, i * mSize, mSize);
                    Array.Copy(vd.GlobalStats, 0, gStatsBuf, i * gSize, gSize);
                }

                using Tensor gIdxTensor = tensor(gatherIdx, dtype: ScalarType.Int64, device: dev);
                using Tensor embBatch = allEmb.index_select(0, gIdxTensor).reshape(batchN, seqLen, d);
                using Tensor winMask = ones([batchN, seqLen], dtype: ScalarType.Float32, device: dev);
                using Tensor relPos = tensor(relPosBuf, [batchN, seqLen], dtype: ScalarType.Float32, device: dev);
                using Tensor modCtx = tensor(modCtxBuf, [batchN, mSize], dtype: ScalarType.Float32, device: dev);
                using Tensor gStats = tensor(gStatsBuf, [batchN, gSize], dtype: ScalarType.Float32, device: dev);

                using Tensor contextualized = _crossWindowAttn.forward(embBatch, winMask, relPos);
                (Tensor batchLogits, Tensor batchAttn, Tensor batchSubtype) = _milAggregator.forward(contextualized, winMask, modCtx, gStats);

                float[] logitsFlat = batchLogits.cpu().ToArray<float>();
                float[] attnFlat = batchAttn.cpu().ToArray<float>();
                batchLogits.Dispose();
                batchAttn.Dispose();
                batchSubtype.Dispose();

                for (int i = 0; i < batchN; i++)
                {
                    float[] taskLogits = new float[cOut];
                    Array.Copy(logitsFlat, i * cOut, taskLogits, 0, cOut);

                    float[] taskAttn = new float[seqLen];
                    Array.Copy(attnFlat, i * seqLen, taskAttn, 0, seqLen);

                    group[i].ResultLogits = taskLogits;
                    group[i].ResultAttn = taskAttn;
                }
            }
        }

        // 4. Aggregate Stage 3 chunks (LogSumExp) + average across TTA views + apply calibrated temperature
        int cCount = Config.OutputSize;
        for (int r = 0; r < numValid; r++)
        {
            int primaryViewIdx = r * viewsPerReplay;
            ReplayWindowData primaryWindows = flatViews[primaryViewIdx];
            int primaryWinCount = primaryWindows.WindowCount;

            float[] accumClassLogits = new float[cCount];
            float[] accumSegLogits = new float[primaryWinCount];
            float[] accumSegAttn = new float[primaryWinCount];
            int segViewsAccumulated = 0;

            for (int v = 0; v < viewsPerReplay; v++)
            {
                int vi = r * viewsPerReplay + v;
                ReplayWindowData vd = flatViews[vi];
                int k = vd.WindowCount;
                int gBase = viewWinOffset[vi];
                List<Stage3Task> tasks = viewTasks[vi];

                (float[] viewClassLogits, float[] viewSegAttn) = AggregateViewStage3(tasks, k, cCount);

                for (int c = 0; c < cCount; c++)
                    accumClassLogits[c] += viewClassLogits[c];

                if (k == primaryWinCount)
                {
                    for (int w = 0; w < primaryWinCount; w++)
                    {
                        accumSegLogits[w] += allPrimaryWinLogitsHost[gBase + w];
                        accumSegAttn[w] += viewSegAttn[w];
                    }
                    segViewsAccumulated++;
                }
            }

            float invViews = 1f / viewsPerReplay;
            float invSegViews = 1f / Math.Max(1, segViewsAccumulated);

            float[] avgClassLogits = new float[cCount];
            float[] classProbsArr = new float[cCount];
            for (int c = 0; c < cCount; c++)
            {
                avgClassLogits[c] = accumClassLogits[c] * invViews;
                classProbsArr[c] = Sigmoid((avgClassLogits[c] + bias) / temp);
            }

            float[] avgSegLogits = new float[primaryWinCount];
            float[] segProbs = new float[primaryWinCount];
            float[] avgSegAttn = new float[primaryWinCount];
            float attnSum = 0f;

            for (int w = 0; w < primaryWinCount; w++)
            {
                avgSegLogits[w] = accumSegLogits[w] * invSegViews;
                segProbs[w] = Sigmoid(avgSegLogits[w]);
                avgSegAttn[w] = accumSegAttn[w] * invSegViews;
                attnSum += avgSegAttn[w];
            }

            if (attnSum > 1e-8f)
            {
                for (int w = 0; w < primaryWinCount; w++)
                    avgSegAttn[w] /= attnSum;
            }

            float replayLogit = cCount == 1 ? avgClassLogits[0] : avgClassLogits.Max();
            float replayProb = cCount == 1 ? classProbsArr[0] : classProbsArr.Max();

            results[validReplaySlots[r]] = new AntiCheatModelResult
            {
                ReplayProbability = replayProb,
                ReplayLogit = replayLogit,
                Segments = segProbs,
                SegmentLogits = avgSegLogits,
                SegmentAttentionWeights = avgSegAttn,
                SegmentStartMs = primaryWindows.WindowStartMs,
                SegmentEndMs = primaryWindows.WindowEndMs,
                ClassProbabilities = classProbsArr
            };
        }

        return results;
    }

    static (float[] ClassLogits, float[] MergedAttn) AggregateViewStage3(
        List<Stage3Task> tasks,
        int totalWindows,
        int cCount)
    {
        if (tasks.Count == 1)
            return (tasks[0].ResultLogits!, tasks[0].ResultAttn!);

        int numChunks = tasks.Count;
        float[] aggregatedLogits = new float[cCount];
        float logM = MathF.Log(numChunks);

        // Length-normalized LogSumExp across chunks:
        // L = (1/beta) * (logsumexp(beta * z) - log(M))
        for (int c = 0; c < cCount; c++)
        {
            float maxScaled = float.NegativeInfinity;
            for (int i = 0; i < numChunks; i++)
            {
                float v = tasks[i].ResultLogits![c] * ChunkLogSumExpBeta;
                if (v > maxScaled) maxScaled = v;
            }

            double expSum = 0.0;
            for (int i = 0; i < numChunks; i++)
                expSum += Math.Exp(tasks[i].ResultLogits![c] * ChunkLogSumExpBeta - maxScaled);

            aggregatedLogits[c] = (float)((maxScaled + Math.Log(expSum) - logM) / ChunkLogSumExpBeta);
        }

        float[] chunkPrimaryScores = new float[numChunks];
        for (int i = 0; i < numChunks; i++)
            chunkPrimaryScores[i] = cCount == 1 ? tasks[i].ResultLogits![0] : tasks[i].ResultLogits!.Max();

        float maxChunkScore = chunkPrimaryScores.Max();
        double[] chunkWeights = new double[numChunks];
        double cwSum = 0.0;
        for (int i = 0; i < numChunks; i++)
        {
            chunkWeights[i] = Math.Exp((chunkPrimaryScores[i] - maxChunkScore) * ChunkLogSumExpBeta);
            cwSum += chunkWeights[i];
        }

        float[] mergedAttn = new float[totalWindows];
        float[] coverageWeight = new float[totalWindows];
        for (int i = 0; i < numChunks; i++)
        {
            int s = tasks[i].LocalStart;
            int len = tasks[i].Length;
            float cw = (float)(chunkWeights[i] / Math.Max(1e-8, cwSum));
            float[] ca = tasks[i].ResultAttn!;
            for (int j = 0; j < len; j++)
            {
                mergedAttn[s + j] += ca[j] * cw;
                coverageWeight[s + j] += cw;
            }
        }

        float totalMerged = 0f;
        for (int w = 0; w < totalWindows; w++)
        {
            if (coverageWeight[w] > 1e-8f)
                mergedAttn[w] /= coverageWeight[w];
            totalMerged += mergedAttn[w];
        }

        if (totalMerged > 1e-8f)
        {
            for (int w = 0; w < totalWindows; w++)
                mergedAttn[w] /= totalMerged;
        }

        return (aggregatedLogits, mergedAttn);
    }

    static void AddTaskByLength(Dictionary<int, List<Stage3Task>> map, int length, Stage3Task task)
    {
        if (!map.TryGetValue(length, out List<Stage3Task>? list))
        {
            list = [];
            map[length] = list;
        }
        list.Add(task);
    }

    AntiCheatModelResult CreateEmptyResult() => new()
    {
        ReplayProbability = 0f,
        ReplayLogit = 0f,
        Segments = [],
        SegmentLogits = [],
        SegmentAttentionWeights = [],
        ClassProbabilities = new float[Config.OutputSize]
    };

    sealed class Stage3Task(int viewIdx, int localStart, int length, int globalStart)
    {
        public int ViewIdx { get; } = viewIdx;
        public int LocalStart { get; } = localStart;
        public int Length { get; } = length;
        public int GlobalStart { get; } = globalStart;
        public float[]? ResultLogits { get; set; }
        public float[]? ResultAttn { get; set; }
    }

    public void Reset()
    {
        using IDisposable noGrad = no_grad();

        foreach ((string name, Parameter param) in named_parameters())
        {
            if (name.Contains("relDistSlopes", StringComparison.OrdinalIgnoreCase))
            {
                // Diverse initial per-head temporal decay rates (after softplus: ~0.25 global to ~8.0 local)
                float[] initSlopes = [-1.25f, 0.54f, 2.95f, 8.0f];
                int len = (int)param.numel();
                float[] vals = new float[len];
                for (int i = 0; i < len; i++)
                    vals[i] = initSlopes[Math.Min(i, initSlopes.Length - 1)];
                using Tensor initTensor = tensor(vals, dtype: param.dtype, device: param.device);
                param.copy_(initTensor);
            }
            else if (name.EndsWith("bias", StringComparison.Ordinal))
            {
                param.fill_(0f);
            }
            else if (param.dim() == 1)
            {
                // LayerNorm / MaskedGroupNorm1d scale weights must initialize to 1, never 0
                param.fill_(1f);
            }
            else if (name.Contains("headOut", StringComparison.OrdinalIgnoreCase) ||
                     name.Contains("windowHead", StringComparison.OrdinalIgnoreCase) ||
                     name.Contains("subtypeHead", StringComparison.OrdinalIgnoreCase))
            {
                nn.init.xavier_uniform_(param, gain: 0.2);
            }
            else if (name.Contains("gru", StringComparison.OrdinalIgnoreCase) &&
                     name.Contains("weight_hh", StringComparison.OrdinalIgnoreCase))
            {
                // Orthogonal init preserves gradient norm through recurrent GRU steps
                nn.init.orthogonal_(param);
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

        GetTemperatureBuffer().fill_(1.0f);
        GetLogitBiasBuffer().fill_(0.0f);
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
    public IEnumerable<(string Name, Parameter Parameter)> GetNamedParameters() => named_parameters();

    static float Sigmoid(float x)
    {
        if (x >= 0f)
        {
            float z = MathF.Exp(-x);
            return 1f / (1f + z);
        }
        else
        {
            float z = MathF.Exp(x);
            return z / (1f + z);
        }
    }
}
