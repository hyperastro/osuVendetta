using osuVendetta.Core.Anticheat.Data;
using osuVendetta.Core.AntiCheat;
using osuVendetta.Core.IO.Dataset;
using osuVendetta.Core.Replays;
using osuVendetta.Core.Replays.Data;
using osuVendetta.Core.Training.Utility;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using static TorchSharp.torch.optim;
using static TorchSharp.torch.optim.lr_scheduler;

namespace osuVendetta.Core.Training;

/// <summary>
/// Multi-replay mini-batch MIL trainer with subtype-stratified class-balanced sampling, osu!-safe augmentation,
/// gradient accumulation, asymmetric MIL window supervision, hard-negative pairwise ranking loss,
/// multi-task subtype supervision, step-level linear LR warmup, adaptive EMA weights, composite anti-cheat
/// checkpointing, and post-training 2-parameter Platt calibration.
/// </summary>
public abstract class DatasetTrainer : IDatasetTrainer
{
    const float SelectionPrAucWeight = 0.30f;
    const float SelectionFprWeight = 0.70f;

    public const string BestCheckpointFileName = "model.best.bin";

    public LRScheduler? Scheduler { get; protected set; }
    public OptimizerHelper? Optimizer { get; protected set; }
    public IAntiCheatModel AntiCheatModel { get; init; }
    public IReplayDatasetProvider TrainingDatasetProvider { get; init; }
    public IReplayDatasetProvider TestDatasetProvider { get; init; }
    public IReplayDatasetProvider? CalibrationDatasetProvider { get; init; }
    public ITrainingTracker TrainingTracker { get; init; }

    public float MaxGradNorm { get; init; }
    public int BatchSize { get; init; }
    public int GradAccumSteps { get; init; }
    public float AuxWindowLossWeight { get; init; }
    public float RankingLossWeight { get; init; }
    public float AuxSubtypeLossWeight { get; init; }
    public float FocalGamma { get; init; }
    public float TopKCheatFraction { get; init; }
    public float PositiveClassWeight { get; init; }
    public float LabelSmoothing { get; init; }
    public int WarmupEpochs { get; init; }
    public double EmaDecay { get; init; }
    public bool AutoScaleEmaDecay { get; init; }
    public ReplayAugmentationOptions Augmentation { get; init; }
    public int EarlyStoppingPatience { get; init; }
    public float EarlyStoppingMinDelta { get; init; }
    public double MinLearningRate { get; init; }

    public bool StoppedEarly { get; private set; }
    public string? StopReason { get; private set; }
    public string? BestCheckpointPath { get; private set; }
    public float CalibratedTemperature { get; private set; } = 1.0f;
    public float CalibratedLogitBias { get; private set; }
    public bool IsHeldOutCalibration { get; private set; }
    public float CalibratedThresholdAt1PercentFpr { get; private set; } = 0.5f;
    public float CalibratedRecallAt1PercentFpr { get; private set; }
    public float CalibratedThresholdAtHalfPercentFpr { get; private set; } = 0.5f;
    public float CalibratedRecallAtHalfPercentFpr { get; private set; }
    public float CalibratedThresholdAt01PercentFpr { get; private set; } = 1.0f;
    public float CalibratedRecallAt01PercentFpr { get; private set; }

    readonly List<int> _normalTrainIndices = [];
    readonly List<int> _cheatTrainIndices = [];
    readonly Dictionary<ReplayDatasetClass, List<int>> _cheatTrainBySubtype = [];
    bool _hasMultipleCheatSubtypes;

    List<Tensor>? _emaShadows;
    long _emaUpdateCount;
    double _effectiveEmaTargetDecay;
    long _globalOptimStep;
    long _totalWarmupSteps;
    double _baseLearningRate;

    protected DatasetTrainer(
        IAntiCheatModel antiCheatModel,
        IReplayDatasetProvider trainingDatasetProvider,
        IReplayDatasetProvider testDatasetProvider,
        ITrainingTracker trainingTracker,
        float maxGradNorm = 1.0f,
        float auxWindowLossWeight = 0.3f,
        float focalGamma = 0.5f,
        float topKCheatFraction = 0.25f,
        float positiveClassWeight = 1.0f,
        float labelSmoothing = 0.0f,
        int warmupEpochs = 2,
        double emaDecay = 0.995,
        ReplayAugmentationOptions? augmentation = null,
        int earlyStoppingPatience = 0,
        float earlyStoppingMinDelta = 1e-4f,
        double minLearningRate = 1e-5,
        float rankingLossWeight = 0.15f,
        float auxSubtypeLossWeight = 0.15f,
        bool autoScaleEmaDecay = true,
        IReplayDatasetProvider? calibrationDatasetProvider = null)
    {
        AntiCheatModel = antiCheatModel;
        TrainingDatasetProvider = trainingDatasetProvider;
        TestDatasetProvider = testDatasetProvider;
        CalibrationDatasetProvider = calibrationDatasetProvider;
        TrainingTracker = trainingTracker;
        MaxGradNorm = maxGradNorm;
        BatchSize = Math.Max(2, antiCheatModel.Config.TrainBatchSize);
        GradAccumSteps = Math.Max(1, antiCheatModel.Config.GradAccumSteps);
        AuxWindowLossWeight = Math.Max(0f, auxWindowLossWeight);
        RankingLossWeight = Math.Max(0f, rankingLossWeight);
        AuxSubtypeLossWeight = Math.Max(0f, auxSubtypeLossWeight);
        FocalGamma = Math.Max(0f, focalGamma);
        TopKCheatFraction = Math.Clamp(topKCheatFraction, 0.05f, 1.0f);
        PositiveClassWeight = Math.Clamp(positiveClassWeight, 0.5f, 5.0f);
        LabelSmoothing = Math.Clamp(labelSmoothing, 0f, 0.1f);
        WarmupEpochs = Math.Max(0, warmupEpochs);
        EmaDecay = Math.Clamp(emaDecay, 0.0, 0.9999);
        AutoScaleEmaDecay = autoScaleEmaDecay;
        Augmentation = augmentation ?? ReplayAugmentationOptions.DefaultTraining;
        EarlyStoppingPatience = Math.Max(0, earlyStoppingPatience);
        EarlyStoppingMinDelta = Math.Max(0f, earlyStoppingMinDelta);
        MinLearningRate = Math.Max(1e-7, minLearningRate);

        IndexTrainingClasses();
    }

    void IndexTrainingClasses()
    {
        _normalTrainIndices.Clear();
        _cheatTrainIndices.Clear();
        _cheatTrainBySubtype.Clear();

        for (int i = 0; i < TrainingDatasetProvider.TotalReplays; i++)
        {
            DatasetEntryMetadata meta = TrainingDatasetProvider.GetReplayMetadata(i);
            if (meta.FrameCount == 0)
                continue;

            if (meta.Class == ReplayDatasetClass.Normal)
            {
                _normalTrainIndices.Add(i);
            }
            else
            {
                _cheatTrainIndices.Add(i);
                if (!_cheatTrainBySubtype.TryGetValue(meta.Class, out List<int>? list))
                {
                    list = [];
                    _cheatTrainBySubtype[meta.Class] = list;
                }
                list.Add(i);
            }
        }

        _hasMultipleCheatSubtypes = _cheatTrainBySubtype.Count >= 2;
    }

    int EstimateBatchesPerEpoch()
    {
        if (_normalTrainIndices.Count == 0 || _cheatTrainIndices.Count == 0)
        {
            int total = _normalTrainIndices.Count + _cheatTrainIndices.Count;
            return Math.Max(1, (int)Math.Ceiling((double)total / BatchSize));
        }

        int halfBatch = Math.Max(1, BatchSize / 2);
        int maxClassCount = Math.Max(_normalTrainIndices.Count, _cheatTrainIndices.Count);
        return Math.Max(1, (int)Math.Ceiling((double)maxClassCount / halfBatch));
    }

    public void Train(int epochsToTrain = 0, CancellationToken cancellationToken = default)
    {
        StoppedEarly = false;
        StopReason = null;
        BestCheckpointPath = null;
        CalibratedTemperature = 1.0f;
        CalibratedLogitBias = 0f;
        IsHeldOutCalibration = false;
        CalibratedThresholdAt1PercentFpr = 0.5f;
        CalibratedRecallAt1PercentFpr = 0f;
        CalibratedThresholdAtHalfPercentFpr = 0.5f;
        CalibratedRecallAtHalfPercentFpr = 0f;
        CalibratedThresholdAt01PercentFpr = 1.0f;
        CalibratedRecallAt01PercentFpr = 0f;

        bool isInfiniteEpochs = epochsToTrain <= 0;
        int effectivePatience = EarlyStoppingPatience > 0
            ? EarlyStoppingPatience
            : (isInfiniteEpochs ? 12 : 0);

        AntiCheatModel.Reset();
        Optimizer?.Dispose();
        Optimizer = CreateOptimizer();
        _baseLearningRate = GetCurrentLearningRate();
        Scheduler = isInfiniteEpochs ? null : CreateScheduler(epochsToTrain);

        int batchesPerEpoch = EstimateBatchesPerEpoch();
        int optimStepsPerEpoch = Math.Max(1, (int)Math.Ceiling((double)batchesPerEpoch / GradAccumSteps));
        _globalOptimStep = 0;
        _totalWarmupSteps = (long)WarmupEpochs * optimStepsPerEpoch;

        // Scale EMA decay so half-life stays around ~1.5 epochs regardless of dataset size
        _effectiveEmaTargetDecay = EmaDecay <= 0.0
            ? 0.0
            : AutoScaleEmaDecay
                ? Math.Clamp(Math.Pow(0.5, 1.0 / Math.Max(20.0, optimStepsPerEpoch * 1.5)), 0.95, 0.999)
                : EmaDecay;

        InitializeEma();

        try
        {
            CountValidationClasses(out int valNormal, out int valCheat);
            TrainingTracker.SetRunMetadata(new TrainingRunMetadata(
                ModelName: AntiCheatModel.Config.Version.ToString(),
                DeviceName: AntiCheatModel.Device.ToString(),
                TotalEpochs: isInfiniteEpochs ? 0 : epochsToTrain,
                BatchSize: BatchSize * GradAccumSteps,
                MaxWindowsPerReplay: AntiCheatModel.Config.MaxWindowsPerReplayTrain,
                TrainReplays: _normalTrainIndices.Count + _cheatTrainIndices.Count,
                TrainNormalReplays: _normalTrainIndices.Count,
                TrainCheatReplays: _cheatTrainIndices.Count,
                ValidationReplays: valNormal + valCheat,
                ValidationNormalReplays: valNormal,
                ValidationCheatReplays: valCheat,
                InitialLearningRate: _baseLearningRate,
                EarlyStoppingPatience: effectivePatience,
                IsAutoEpochs: isInfiniteEpochs));

            float bestSelectionScore = float.NegativeInfinity;
            float bestValLoss = float.PositiveInfinity;
            float bestMonitoredScore = float.NegativeInfinity;
            float bestPrAuc = 0f;
            float bestFpr = 1f;
            int bestEpochIndex = -1;
            int epochsWithoutImprovement = 0;
            int staleSinceLastLrDrop = 0;
            int lrPlateauInterval = Math.Max(2, effectivePatience >= 8 ? effectivePatience / 4 : effectivePatience / 2);

            for (int epoch = 0; (isInfiniteEpochs || epoch < epochsToTrain) && !cancellationToken.IsCancellationRequested; epoch++)
            {
                EpochStats stats = TrainEpoch(
                    epoch,
                    isInfiniteEpochs ? 0 : epochsToTrain,
                    bestSelectionScore,
                    bestValLoss,
                    bestMonitoredScore,
                    bestEpochIndex >= 0,
                    epochsWithoutImprovement,
                    cancellationToken);

                if (cancellationToken.IsCancellationRequested)
                    break;

                int valNegTotal = stats.TrueNegatives + stats.FalsePositives;
                float valFpr = valNegTotal > 0 ? stats.FalsePositives / (float)valNegTotal : 0f;
                float selectionScore = ComputeSelectionScore(stats.PrAuc, valFpr);

                if (stats.IsBest)
                {
                    bestSelectionScore = selectionScore;
                    bestValLoss = stats.ValLoss;
                    bestPrAuc = stats.PrAuc;
                    bestFpr = valFpr;
                    bestEpochIndex = epoch;
                }

                // Do not penalize early-stopping patience or trigger plateau decay during warmup epochs
                if (epoch >= WarmupEpochs)
                {
                    if (float.IsFinite(selectionScore) &&
                        (float.IsNegativeInfinity(bestMonitoredScore) || selectionScore > bestMonitoredScore + EarlyStoppingMinDelta))
                    {
                        bestMonitoredScore = selectionScore;
                        epochsWithoutImprovement = 0;
                        staleSinceLastLrDrop = 0;
                    }
                    else
                    {
                        epochsWithoutImprovement++;
                        staleSinceLastLrDrop++;

                        // In infinite-epoch mode (no fixed cosine schedule), halve LR on plateau and allow
                        // a full plateau interval at the lower LR before early stopping terminates the run
                        if (Scheduler is null &&
                            effectivePatience > 0 &&
                            epochsWithoutImprovement < effectivePatience &&
                            staleSinceLastLrDrop >= lrPlateauInterval &&
                            GetCurrentLearningRate() > MinLearningRate * 1.05)
                        {
                            ReduceLearningRateOnPlateau(factor: 0.5);
                            staleSinceLastLrDrop = 0;
                        }
                    }

                    if (effectivePatience > 0 && epochsWithoutImprovement >= effectivePatience)
                    {
                        StoppedEarly = true;
                        StopReason =
                            $"No PR-AUC / FPR composite improvement (≥ {EarlyStoppingMinDelta:0.####}) for {epochsWithoutImprovement} consecutive epochs " +
                            $"(best: Epoch {bestEpochIndex + 1}, PR-AUC {bestPrAuc:F4}, FPR {bestFpr * 100f:F2}%).";
                        TrainingTracker.MarkStoppedEarly(StopReason);
                        break;
                    }
                }
            }

            // Always calibrate the best saved checkpoint (even after a graceful Ctrl+C stop)
            // so Platt temperature/bias scaling and low-FPR thresholds are embedded in model.best.bin.
            if (!string.IsNullOrEmpty(BestCheckpointPath) &&
                File.Exists(BestCheckpointPath))
            {
                CalibrateBestCheckpoint(BestCheckpointPath, CancellationToken.None);
            }
        }
        finally
        {
            DisposeEma();
        }
    }

    void ApplyStepWarmupIfNeeded()
    {
        if (_totalWarmupSteps <= 0 || Optimizer is null)
            return;

        if (_globalOptimStep < _totalWarmupSteps)
        {
            double frac = (_globalOptimStep + 1) / (double)_totalWarmupSteps;
            double lr = MinLearningRate + (_baseLearningRate - MinLearningRate) * frac;
            SetLearningRate(lr);
        }
        else if (_globalOptimStep == _totalWarmupSteps)
        {
            SetLearningRate(_baseLearningRate);
        }
    }

    void SetLearningRate(double lr)
    {
        if (Optimizer is null)
            return;

        foreach (var group in Optimizer.ParamGroups)
            group.LearningRate = lr;
    }

    void ReduceLearningRateOnPlateau(double factor)
    {
        if (Optimizer is null)
            return;

        foreach (var group in Optimizer.ParamGroups)
            group.LearningRate = Math.Max(MinLearningRate, group.LearningRate * factor);
    }

    void InitializeEma()
    {
        DisposeEma();
        _emaUpdateCount = 0;

        if (_effectiveEmaTargetDecay <= 0.0)
            return;

        using IDisposable noGrad = no_grad();
        _emaShadows = [];
        foreach (Parameter p in AntiCheatModel.GetParameters())
            _emaShadows.Add(p.detach().clone());
    }

    void UpdateEma()
    {
        if (_emaShadows is null)
            return;

        _emaUpdateCount++;
        double effectiveDecay = Math.Min(_effectiveEmaTargetDecay, (1.0 + _emaUpdateCount) / (10.0 + _emaUpdateCount));

        using IDisposable noGrad = no_grad();
        int idx = 0;
        foreach (Parameter p in AntiCheatModel.GetParameters())
        {
            Tensor shadow = _emaShadows[idx++];
            shadow.mul_(effectiveDecay).add_(p.detach(), alpha: 1.0 - effectiveDecay);
        }
    }

    List<Tensor>? SwapInEmaWeights()
    {
        if (_emaShadows is null || _emaUpdateCount == 0)
            return null;

        using IDisposable noGrad = no_grad();
        List<Tensor> savedLive = new(_emaShadows.Count);
        int idx = 0;
        foreach (Parameter p in AntiCheatModel.GetParameters())
        {
            savedLive.Add(p.detach().clone());
            p.copy_(_emaShadows[idx++]);
        }

        return savedLive;
    }

    void RestoreLiveWeights(List<Tensor>? savedLive)
    {
        if (savedLive is null)
            return;

        using IDisposable noGrad = no_grad();
        int idx = 0;
        foreach (Parameter p in AntiCheatModel.GetParameters())
        {
            p.copy_(savedLive[idx]);
            savedLive[idx].Dispose();
            idx++;
        }
    }

    void DisposeEma()
    {
        if (_emaShadows is null)
            return;

        for (int i = 0; i < _emaShadows.Count; i++)
            _emaShadows[i].Dispose();

        _emaShadows = null;
        _emaUpdateCount = 0;
    }

    void CalibrateBestCheckpoint(string checkpointPath, CancellationToken cancellationToken)
    {
        TrainingTracker.SetTrainingState(TrainingState.Calibrating);

        using (FileStream stream = File.OpenRead(checkpointPath))
        using (BinaryReader reader = new BinaryReader(stream))
        {
            AntiCheatModel.Load(reader);
        }

        // Reset calibration to identity (T=1.0, bias=0.0) before fitting fresh Platt parameters on raw logits
        AntiCheatModel.SetCalibration(1.0f, 0.0f);

        bool useHeldOut = CalibrationDatasetProvider is { TotalReplays: >= 8 };
        IReplayDatasetProvider calProvider = useHeldOut ? CalibrationDatasetProvider! : TestDatasetProvider;
        IsHeldOutCalibration = useHeldOut;

        int totalVal = calProvider.TotalReplays;
        List<float> rawLogits = new(totalVal);
        List<bool> labels = new(totalVal);
        bool useTta = AntiCheatModel.Config.UseTtaByDefault;
        DateTime calStartTime = DateTime.UtcNow;

        const int calBatchSize = 16;
        for (int start = 0; start < totalVal && !cancellationToken.IsCancellationRequested; start += calBatchSize)
        {
            int count = Math.Min(calBatchSize, totalVal - start);
            List<ReplayTokens> batchTokens = new(count);
            List<bool> batchLabels = new(count);

            for (int j = 0; j < count; j++)
            {
                ReplayDatasetEntry replay = calProvider.GetReplay(start + j);
                if (!replay.ReplayTokens.HasFrames)
                    continue;

                batchTokens.Add(replay.ReplayTokens);
                batchLabels.Add(replay.Class != ReplayDatasetClass.Normal);
            }

            if (batchTokens.Count > 0)
            {
                // Match live inference TTA setting so fitted Platt parameters & low-FPR thresholds align with production
                AntiCheatModelResult[] batchResults = AntiCheatModel.RunInferenceBatch(batchTokens, useTta: useTta);
                for (int j = 0; j < batchResults.Length; j++)
                {
                    if (float.IsFinite(batchResults[j].ReplayLogit))
                    {
                        rawLogits.Add(batchResults[j].ReplayLogit);
                        labels.Add(batchLabels[j]);
                    }
                }
            }

            int processed = start + count;
            TimeSpan calElapsed = DateTime.UtcNow - calStartTime;
            double calSec = Math.Max(1e-3, calElapsed.TotalSeconds);
            TrainingTracker.SetProgress(processed, Math.Max(1, totalVal));
            TrainingTracker.ReportStep(new TrainingStepUpdate(
                Epoch: Math.Max(0, TrainingTracker.CurrentEpoch - 1),
                TotalEpochs: TrainingTracker.CurrentEpoch,
                Phase: TrainingState.Calibrating,
                CurrentItem: processed,
                TotalItems: Math.Max(1, totalVal),
                CurrentStep: processed,
                TotalSteps: Math.Max(1, totalVal),
                LastLoss: 0f,
                RunningLoss: 0f,
                LearningRate: 0,
                StepsPerSecond: processed / calSec,
                ReplaysPerSecond: processed / calSec,
                PhaseElapsed: calElapsed));
        }

        if (cancellationToken.IsCancellationRequested || rawLogits.Count < 4)
            return;

        (float optimalT, float optimalBias, _, _) = AntiCheatMetrics.FitPlattCalibration(rawLogits, labels);
        AntiCheatModel.SetCalibration(optimalT, optimalBias);
        CalibratedTemperature = optimalT;
        CalibratedLogitBias = optimalBias;

        List<float> calibratedProbs = new(rawLogits.Count);
        for (int i = 0; i < rawLogits.Count; i++)
            calibratedProbs.Add(Sigmoid((rawLogits[i] + optimalBias) / optimalT));

        (float rec1, float thr1) = AntiCheatMetrics.ComputeRecallAndThresholdAtFpr(calibratedProbs, labels, 0.01f);
        (float rec05, float thr05) = AntiCheatMetrics.ComputeRecallAndThresholdAtFpr(calibratedProbs, labels, 0.005f);
        (float rec01, float thr01) = AntiCheatMetrics.ComputeRecallAndThresholdAtFpr(calibratedProbs, labels, 0.001f);

        CalibratedRecallAt1PercentFpr = rec1;
        CalibratedThresholdAt1PercentFpr = thr1;
        CalibratedRecallAtHalfPercentFpr = rec05;
        CalibratedThresholdAtHalfPercentFpr = thr05;
        CalibratedRecallAt01PercentFpr = rec01;
        CalibratedThresholdAt01PercentFpr = thr01;

        SaveCheckpointAtomic(checkpointPath);
        TrainingTracker.SetCalibrationResult(optimalT, thr1, rec1, thr05, rec05, thr01, rec01, optimalBias, useHeldOut);
    }

    void CountValidationClasses(out int normalCount, out int cheatCount)
    {
        normalCount = 0;
        cheatCount = 0;

        for (int i = 0; i < TestDatasetProvider.TotalReplays; i++)
        {
            DatasetEntryMetadata meta = TestDatasetProvider.GetReplayMetadata(i);
            if (meta.FrameCount == 0)
                continue;

            if (meta.Class == ReplayDatasetClass.Normal)
                normalCount++;
            else
                cheatCount++;
        }
    }

    double GetCurrentLearningRate()
    {
        if (Optimizer is null)
            return 0;

        foreach (var group in Optimizer.ParamGroups)
            return group.LearningRate;

        return 0;
    }

    void SaveCheckpointAtomic(string path)
    {
        string fullPath = Path.GetFullPath(path);
        string tempPath = $"{fullPath}.tmp";

        try
        {
            using (FileStream modelStream = File.Create(tempPath))
            using (BinaryWriter writer = new BinaryWriter(modelStream))
            {
                AntiCheatModel.Save(writer);
                writer.Flush();
            }

            File.Move(tempPath, fullPath, overwrite: true);
        }
        catch
        {
            if (File.Exists(tempPath))
            {
                try { File.Delete(tempPath); } catch { }
            }
            throw;
        }
    }

    EpochStats TrainEpoch(
        int epoch,
        int totalEpochs,
        float bestSelectionScoreSoFar,
        float bestValLossSoFar,
        float bestMonitoredScoreSoFar,
        bool hasBestSoFar,
        int priorStaleEpochs,
        CancellationToken cancellationToken)
    {
        DateTime epochStartTime = DateTime.UtcNow;
        double currentLr = GetCurrentLearningRate();

        TrainingTracker.SetTrainingState(TrainingState.Training);

        List<int[]> batches = BuildBalancedMiniBatches();
        int totalBatches = batches.Count;
        int totalScheduledReplays = batches.Sum(b => b.Length);
        int totalReplaysProcessed = 0;
        double lossSum = 0;
        int batchCount = 0;
        DateTime phaseStartTime = DateTime.UtcNow;

        Optimizer!.zero_grad();

        // Overlap CPU feature extraction + augmentation for batch b+1 with GPU forward/backward for batch b
        Task<HostBatchData>? prefetchedTask = null;
        if (totalBatches > 0 && !cancellationToken.IsCancellationRequested)
        {
            int[] firstBatch = batches[0];
            prefetchedTask = Task.Run(() => PrepareBatchHostData(firstBatch));
        }

        try
        {
            for (int b = 0; b < totalBatches && !cancellationToken.IsCancellationRequested; b++)
            {
                HostBatchData currentHost = prefetchedTask!.GetAwaiter().GetResult();

                // Capture nextBatch into a local variable (never capture loop counter `b` in Task.Run!)
                if (b + 1 < totalBatches && !cancellationToken.IsCancellationRequested)
                {
                    int[] nextBatch = batches[b + 1];
                    prefetchedTask = Task.Run(() => PrepareBatchHostData(nextBatch));
                }
                else
                {
                    prefetchedTask = null;
                }

                int windowStart = (b / GradAccumSteps) * GradAccumSteps;
                int accumWindowCount = Math.Min(GradAccumSteps, totalBatches - windowStart);
                bool stepNow = (b + 1) % GradAccumSteps == 0 || b == totalBatches - 1;

                float batchLoss = TrainBatchStep(currentHost, accumWindowCount, stepNow);
                currentLr = GetCurrentLearningRate();

                lossSum += batchLoss;
                batchCount++;
                totalReplaysProcessed += currentHost.BatchSize;

                TimeSpan phaseElapsed = DateTime.UtcNow - phaseStartTime;
                double elapsedSec = Math.Max(1e-3, phaseElapsed.TotalSeconds);
                double replaysPerSecond = totalReplaysProcessed / elapsedSec;
                double stepsPerSecond = batchCount / elapsedSec;
                float runningLoss = (float)(lossSum / batchCount);

                TrainingTracker.SetProgress(totalReplaysProcessed, Math.Max(1, totalScheduledReplays));
                TrainingTracker.ReportStep(new TrainingStepUpdate(
                    Epoch: epoch,
                    TotalEpochs: totalEpochs,
                    Phase: TrainingState.Training,
                    CurrentItem: totalReplaysProcessed,
                    TotalItems: Math.Max(1, totalScheduledReplays),
                    CurrentStep: batchCount,
                    TotalSteps: Math.Max(1, totalBatches),
                    LastLoss: batchLoss,
                    RunningLoss: runningLoss,
                    LearningRate: currentLr,
                    StepsPerSecond: stepsPerSecond,
                    ReplaysPerSecond: replaysPerSecond,
                    PhaseElapsed: phaseElapsed));

                TrainingTracker.SetFooter(
                    $"Device: {AntiCheatModel.Device} | Eff. Batch: {BatchSize * GradAccumSteps} ({BatchSize}x{GradAccumSteps}) | Max windows/replay: {AntiCheatModel.Config.MaxWindowsPerReplayTrain}\n" +
                    $"Train Loss: {runningLoss:F4} | Steps/s: {stepsPerSecond:n1} | Replays/s: {replaysPerSecond:n1}");
            }
        }
        finally
        {
            if (prefetchedTask is not null)
            {
                try { prefetchedTask.GetAwaiter().GetResult(); } catch { }
            }
        }

        float avgTrainLoss = batchCount > 0 ? (float)(lossSum / batchCount) : 0f;

        if (epoch >= WarmupEpochs)
            Scheduler?.step();

        TrainingTracker.SetTrainingState(TrainingState.Testing);

        // Evaluate validation and save best checkpoint using EMA weights, then restore live weights
        List<Tensor>? savedLive = SwapInEmaWeights();
        EpochStats stats;
        try
        {
            stats = ValidateEpoch(
                epoch,
                totalEpochs,
                avgTrainLoss,
                currentLr,
                epochStartTime,
                bestSelectionScoreSoFar,
                bestValLossSoFar,
                bestMonitoredScoreSoFar,
                hasBestSoFar,
                priorStaleEpochs,
                cancellationToken);

            if (!cancellationToken.IsCancellationRequested && stats.IsBest)
            {
                SaveCheckpointAtomic(BestCheckpointFileName);
                BestCheckpointPath = Path.GetFullPath(BestCheckpointFileName);
            }
        }
        finally
        {
            RestoreLiveWeights(savedLive);
        }

        if (!cancellationToken.IsCancellationRequested)
            TrainingTracker.SubmitEpoch(stats);

        return stats;
    }

    List<int[]> BuildBalancedMiniBatches()
    {
        List<int[]> batches = [];

        // If only one class is present, fall back to standard shuffled mini-batches
        if (_normalTrainIndices.Count == 0 || _cheatTrainIndices.Count == 0)
        {
            List<int> all = [.. _normalTrainIndices, .. _cheatTrainIndices];
            ShuffleInPlace(all);

            for (int i = 0; i < all.Count; i += BatchSize)
            {
                int len = Math.Min(BatchSize, all.Count - i);
                batches.Add(all.GetRange(i, len).ToArray());
            }

            return batches;
        }

        int halfBatch = Math.Max(1, BatchSize / 2);
        int maxClassCount = Math.Max(_normalTrainIndices.Count, _cheatTrainIndices.Count);
        int numBatches = (int)Math.Ceiling((double)maxClassCount / halfBatch);

        List<int> normalPool = [.. _normalTrainIndices];
        ShuffleInPlace(normalPool);

        List<int> cheatPool = BuildEpochCheatPool(numBatches * halfBatch);

        int nCursor = 0;
        int cCursor = 0;

        for (int b = 0; b < numBatches; b++)
        {
            int[] batch = new int[halfBatch * 2];

            for (int i = 0; i < halfBatch; i++)
            {
                if (nCursor >= normalPool.Count)
                {
                    ShuffleInPlace(normalPool);
                    nCursor = 0;
                }
                batch[i] = normalPool[nCursor++];

                if (cCursor >= cheatPool.Count)
                {
                    ShuffleInPlace(cheatPool);
                    cCursor = 0;
                }
                batch[halfBatch + i] = cheatPool[cCursor++];
            }

            batches.Add(batch);
        }

        return batches;
    }

    /// <summary>
    /// Builds the epoch cheat sample pool. When multiple cheat subtypes exist (e.g. Relax + Timewarp + AimAssist),
    /// uses temperature-smoothed sqrt balancing so rare cheat families stay well-represented without extreme over-sampling.
    /// </summary>
    List<int> BuildEpochCheatPool(int targetSamples)
    {
        if (!_hasMultipleCheatSubtypes)
        {
            List<int> singlePool = [.. _cheatTrainIndices];
            ShuffleInPlace(singlePool);
            return singlePool;
        }

        double totalWeight = 0.0;
        foreach (var kv in _cheatTrainBySubtype)
            totalWeight += Math.Sqrt(kv.Value.Count);

        List<int> pool = new(Math.Max(targetSamples, _cheatTrainIndices.Count));
        foreach (var kv in _cheatTrainBySubtype)
        {
            List<int> subPool = [.. kv.Value];
            ShuffleInPlace(subPool);

            int quota = Math.Max(1, (int)Math.Round(targetSamples * (Math.Sqrt(subPool.Count) / totalWeight)));
            int cursor = 0;
            for (int i = 0; i < quota; i++)
            {
                if (cursor >= subPool.Count)
                {
                    ShuffleInPlace(subPool);
                    cursor = 0;
                }
                pool.Add(subPool[cursor++]);
            }
        }

        ShuffleInPlace(pool);
        return pool;
    }

    sealed class HostBatchData
    {
        public required int BatchSize { get; init; }
        public required int MaxK { get; init; }
        public required int WindowSize { get; init; }
        public required int FeatureCount { get; init; }
        public required int ModContextSize { get; init; }
        public required int GlobalStatsSize { get; init; }
        public required float[] Features { get; init; }
        public required float[] FrameMask { get; init; }
        public required float[] WindowMask { get; init; }
        public required float[] RelPos { get; init; }
        public required float[] ModCtx { get; init; }
        public required float[] GlobalStats { get; init; }
        public required float[] Labels { get; init; }
        public required long[] ClassIndices { get; init; }
        public required long[] PosIndices { get; init; }
        public required long[] NegIndices { get; init; }
        public required long[] ActiveFullWindowIndices { get; init; }
        public required long[] ActivePartialWindowIndices { get; init; }
        public required int[] ValidWindowCounts { get; init; }
        public required float[] HardNegTopMask { get; init; }
        public required float[] TopPosMask { get; init; }
    }

    float TrainBatchStep(HostBatchData host, int accumDivisor, bool stepNow)
    {
        using IDisposable scope = NewDisposeScope();

        Device dev = torch.device(AntiCheatModel.Device);
        using ModelBatchInput batchInput = UploadBatchToDevice(host, dev);

        using ModelBatchOutput output = AntiCheatModel.ForwardBatch(batchInput, isTraining: true);

        using Tensor targetTensor = tensor(host.Labels, [host.BatchSize, 1], dtype: ScalarType.Float32, device: dev);
        using Tensor hardNegTopMask = tensor(host.HardNegTopMask, [host.BatchSize, host.MaxK], dtype: ScalarType.Float32, device: dev);
        using Tensor topPosMask = tensor(host.TopPosMask, [host.BatchSize, host.MaxK], dtype: ScalarType.Float32, device: dev);

        using Tensor loss = ComputeAsymmetricMilLoss(
            output,
            batchInput.WindowMask,
            targetTensor,
            hardNegTopMask,
            topPosMask,
            host,
            dev);

        using Tensor scaledLoss = accumDivisor > 1 ? loss / accumDivisor : loss;
        scaledLoss.backward();

        if (stepNow)
        {
            ApplyStepWarmupIfNeeded();
            nn.utils.clip_grad_norm_(AntiCheatModel.GetParameters(), MaxGradNorm);
            Optimizer!.step();
            Optimizer.zero_grad();
            _globalOptimStep++;
            UpdateEma();
        }

        return loss.detach().cpu().item<float>();
    }

    HostBatchData PrepareBatchHostData(int[] batchIndices)
    {
        int b = batchIndices.Length;
        AntiCheatModelConfig cfg = AntiCheatModel.Config;

        ReplayWindowData[] extracted = new ReplayWindowData[b];
        float[] labels = new float[b];
        long[] classIndices = new long[b];

        // Extract features + sliding windows + global stats + osu!-safe augmentations in parallel on CPU
        Parallel.For(0, b, i =>
        {
            ReplayDatasetEntry entry = TrainingDatasetProvider.GetReplay(batchIndices[i]);
            labels[i] = entry.Class == ReplayDatasetClass.Normal ? 0f : 1f;
            classIndices[i] = Math.Clamp((long)entry.Class, 0L, 5L);

            extracted[i] = ReplayFeatureExtractor.ExtractWindows(
                entry.ReplayTokens.RawFrames,
                entry.ReplayTokens.Mods,
                windowSize: cfg.StepsPerChunk,
                stride: cfg.WindowStride,
                maxWindows: cfg.MaxWindowsPerReplayTrain,
                isTraining: true,
                augmentation: Augmentation);
        });

        List<long> posIndices = new(b);
        List<long> negIndices = new(b);
        for (int i = 0; i < b; i++)
        {
            if (labels[i] > 0.5f) posIndices.Add(i);
            else negIndices.Add(i);
        }

        int maxK = 1;
        for (int i = 0; i < b; i++)
            if (extracted[i].WindowCount > maxK)
                maxK = extracted[i].WindowCount;

        int w = cfg.StepsPerChunk;
        int f = cfg.FeaturesPerStep;
        int m = cfg.ModContextSize;
        int g = cfg.GlobalStatsSize;

        float[] featuresBuf = new float[b * maxK * w * f];
        float[] frameMaskBuf = new float[b * maxK * w];
        float[] windowMaskBuf = new float[b * maxK];
        float[] relPosBuf = new float[b * maxK];
        float[] modCtxBuf = new float[b * m];
        float[] globalStatsBuf = new float[b * g];
        float[] hardNegTopMask = new float[b * maxK];
        float[] topPosMask = new float[b * maxK];
        int[] validWindowCounts = new int[b];

        List<long> fullWinIdx = new(b * maxK);
        List<long> partialWinIdx = new(b);

        for (int i = 0; i < b; i++)
        {
            ReplayWindowData data = extracted[i];
            int k = data.WindowCount;
            validWindowCounts[i] = k;

            Array.Copy(data.Features, 0, featuresBuf, i * maxK * w * f, k * w * f);
            Array.Copy(data.FrameMask, 0, frameMaskBuf, i * maxK * w, k * w);
            Array.Fill(windowMaskBuf, 1f, i * maxK, k);
            Array.Copy(data.WindowRelativePositions, 0, relPosBuf, i * maxK, k);
            Array.Copy(data.ModContext, 0, modCtxBuf, i * m, m);
            Array.Copy(data.GlobalStats, 0, globalStatsBuf, i * g, g);

            // Precompute full vs partial active window indices on CPU (eliminates GPU nonzero() syncs)
            for (int lw = 0; lw < k; lw++)
            {
                long flatSlot = (long)i * maxK + lw;
                int validLen = lw < data.WindowValidLengths.Length ? data.WindowValidLengths[lw] : w;
                if (validLen == w)
                    fullWinIdx.Add(flatSlot);
                else
                    partialWinIdx.Add(flatSlot);
            }

            // Precompute exact top-K averaging masks for vectorized auxiliary window loss
            if (k > 0)
            {
                int hardNegK = Math.Max(1, (int)Math.Ceiling(k * 0.25f));
                float hardNegWeight = 1f / hardNegK;
                Array.Fill(hardNegTopMask, hardNegWeight, i * maxK, hardNegK);

                int topPosK = Math.Max(1, (int)Math.Ceiling(k * TopKCheatFraction));
                float topPosWeight = 1f / topPosK;
                Array.Fill(topPosMask, topPosWeight, i * maxK, topPosK);
            }
        }

        return new HostBatchData
        {
            BatchSize = b,
            MaxK = maxK,
            WindowSize = w,
            FeatureCount = f,
            ModContextSize = m,
            GlobalStatsSize = g,
            Features = featuresBuf,
            FrameMask = frameMaskBuf,
            WindowMask = windowMaskBuf,
            RelPos = relPosBuf,
            ModCtx = modCtxBuf,
            GlobalStats = globalStatsBuf,
            Labels = labels,
            ClassIndices = classIndices,
            PosIndices = posIndices.ToArray(),
            NegIndices = negIndices.ToArray(),
            ActiveFullWindowIndices = fullWinIdx.ToArray(),
            ActivePartialWindowIndices = partialWinIdx.ToArray(),
            ValidWindowCounts = validWindowCounts,
            HardNegTopMask = hardNegTopMask,
            TopPosMask = topPosMask
        };
    }

    static ModelBatchInput UploadBatchToDevice(HostBatchData host, Device dev)
    {
        return new ModelBatchInput
        {
            Features = tensor(host.Features, [host.BatchSize, host.MaxK, host.WindowSize, host.FeatureCount], dtype: ScalarType.Float32, device: dev),
            FrameMask = tensor(host.FrameMask, [host.BatchSize, host.MaxK, host.WindowSize], dtype: ScalarType.Float32, device: dev),
            WindowMask = tensor(host.WindowMask, [host.BatchSize, host.MaxK], dtype: ScalarType.Float32, device: dev),
            WindowRelativePositions = tensor(host.RelPos, [host.BatchSize, host.MaxK], dtype: ScalarType.Float32, device: dev),
            ModContext = tensor(host.ModCtx, [host.BatchSize, host.ModContextSize], dtype: ScalarType.Float32, device: dev),
            GlobalStats = tensor(host.GlobalStats, [host.BatchSize, host.GlobalStatsSize], dtype: ScalarType.Float32, device: dev),
            ActiveFullWindowIndices = host.ActiveFullWindowIndices,
            ActivePartialWindowIndices = host.ActivePartialWindowIndices,
            ValidWindowCounts = host.ValidWindowCounts
        };
    }

    Tensor ComputeAsymmetricMilLoss(
        ModelBatchOutput output,
        Tensor windowMask,
        Tensor replayTargets,
        Tensor hardNegTopMask,
        Tensor topPosMask,
        HostBatchData host,
        Device dev)
    {
        using IDisposable scope = NewDisposeScope();

        // 1. Primary replay-level Focal + Class-Weighted + Optional Label-Smoothed BCEWithLogits loss
        Tensor smoothedTargets = LabelSmoothing > 0f
            ? replayTargets * (1f - 2f * LabelSmoothing) + LabelSmoothing
            : replayTargets;

        Tensor smoothBce = functional.binary_cross_entropy_with_logits(
            output.ReplayLogits,
            smoothedTargets,
            reduction: Reduction.None);

        Tensor weightedLoss = smoothBce;

        if (FocalGamma > 0f)
        {
            Tensor hardBce = functional.binary_cross_entropy_with_logits(
                output.ReplayLogits,
                replayTargets,
                reduction: Reduction.None);
            Tensor focalFactor = pow(1f - exp(-hardBce), FocalGamma);
            weightedLoss = weightedLoss * focalFactor;
        }

        if (MathF.Abs(PositiveClassWeight - 1f) > 1e-4f)
        {
            Tensor posMask = replayTargets.gt(0.5f);
            Tensor classWeights = where(posMask, PositiveClassWeight, 1f);
            weightedLoss = weightedLoss * classWeights;
        }

        Tensor totalLoss = weightedLoss.mean();

        // 2. Hard-negative-focused pairwise ranking loss (smooth partial-AUC / low-FPR surrogate)
        if (RankingLossWeight > 0f && host.PosIndices.Length > 0 && host.NegIndices.Length > 0)
        {
            Tensor flatReplayLogits = output.ReplayLogits.squeeze(-1); // [B]
            Tensor posIdx = tensor(host.PosIndices, dtype: ScalarType.Int64, device: dev);
            Tensor negIdx = tensor(host.NegIndices, dtype: ScalarType.Int64, device: dev);

            Tensor posLogits = flatReplayLogits.index_select(0, posIdx); // [P]
            Tensor negLogits = flatReplayLogits.index_select(0, negIdx); // [N]

            Tensor marginDiff = 1.0f - (posLogits.unsqueeze(1) - negLogits.unsqueeze(0)); // [P, N]
            Tensor pairLoss = functional.softplus(marginDiff); // [P, N]
            // Weight hardest negatives (highest normal logits) more heavily to directly lift Recall@0.5% / 0.1% FPR
            Tensor hardNegWeights = functional.softmax(negLogits.detach() * 2.0f, dim: 0); // [N]
            Tensor rankLoss = (pairLoss * hardNegWeights.unsqueeze(0)).sum(dim: 1).mean();
            totalLoss = totalLoss + RankingLossWeight * rankLoss;
        }

        // 3. Multi-task auxiliary cheat subtype classification (auto-enabled when >= 2 cheat subtypes exist)
        if (_hasMultipleCheatSubtypes && AuxSubtypeLossWeight > 0f && output.SubtypeLogits is not null)
        {
            Tensor subtypeTargets = tensor(host.ClassIndices, [host.BatchSize], dtype: ScalarType.Int64, device: dev);
            Tensor subtypeLoss = functional.cross_entropy(output.SubtypeLogits, subtypeTargets);
            totalLoss = totalLoss + AuxSubtypeLossWeight * subtypeLoss;
        }

        if (AuxWindowLossWeight <= 0f)
            return totalLoss.MoveToOuterDisposeScope();

        // 4. Fully vectorized MIL auxiliary window loss across [B, K] (ZERO nonzero() CUDA syncs):
        //    - Legit replay (y = 0): 0.5 * all-valid-windows BCE(0) + 0.5 * top-25% hardest windows BCE(0)
        //    - Cheated replay (y = 1): (0.5 * MIL-attention-weighted BCE(1) + 0.5 * top-K BCE(1)) * PositiveClassWeight
        Tensor winLogits = output.WindowLogits.squeeze(-1); // [B, K]
        Tensor validCounts = windowMask.sum(dim: 1).clamp_min(1f); // [B]

        // Sort valid logits descending per replay once (padded slots masked to -1e9 so they sort to the end)
        Tensor maskedForSort = winLogits.masked_fill(windowMask.eq(0f), -1e9f);
        (Tensor sortedLogits, Tensor _) = maskedForSort.sort(dim: 1, descending: true);

        // Legit path (y = 0)
        Tensor allNegBce = functional.binary_cross_entropy_with_logits(
            winLogits,
            zeros_like(winLogits),
            reduction: Reduction.None) * windowMask;
        Tensor allNegPerReplay = allNegBce.sum(dim: 1) / validCounts; // [B]

        Tensor sortedNegBce = functional.binary_cross_entropy_with_logits(
            sortedLogits,
            zeros_like(sortedLogits),
            reduction: Reduction.None);
        Tensor hardNegPerReplay = (sortedNegBce * hardNegTopMask).sum(dim: 1); // [B]
        Tensor legitAuxPerReplay = 0.5f * allNegPerReplay + 0.5f * hardNegPerReplay;

        // Cheat path (y = 1)
        Tensor validAttn = output.AttentionWeights.detach() * windowMask;
        Tensor normAttn = validAttn / validAttn.sum(dim: 1, keepdim: true).clamp_min(1e-6f);

        Tensor allPosBce = functional.binary_cross_entropy_with_logits(
            winLogits,
            ones_like(winLogits),
            reduction: Reduction.None);
        Tensor attnPosPerReplay = (allPosBce * normAttn).sum(dim: 1); // [B]

        Tensor sortedPosBce = functional.binary_cross_entropy_with_logits(
            sortedLogits,
            ones_like(sortedLogits),
            reduction: Reduction.None);
        Tensor topPosPerReplay = (sortedPosBce * topPosMask).sum(dim: 1); // [B]
        Tensor cheatAuxPerReplay = (0.5f * attnPosPerReplay + 0.5f * topPosPerReplay) * PositiveClassWeight;

        Tensor isCheatMask = replayTargets.squeeze(-1).gt(0.5f); // [B]
        Tensor perReplayAux = where(isCheatMask, cheatAuxPerReplay, legitAuxPerReplay);
        totalLoss = totalLoss + AuxWindowLossWeight * perReplayAux.mean();

        return totalLoss.MoveToOuterDisposeScope();
    }

    EpochStats ValidateEpoch(
        int epoch,
        int totalEpochs,
        float avgTrainLoss,
        double learningRate,
        DateTime epochStartTime,
        float bestSelectionScoreSoFar,
        float bestValLossSoFar,
        float bestMonitoredScoreSoFar,
        bool hasBestSoFar,
        int priorStaleEpochs,
        CancellationToken cancellationToken)
    {
        int totalVal = TestDatasetProvider.TotalReplays;
        List<float> scores = new(totalVal);
        List<bool> labels = new(totalVal);

        double valLossSum = 0;
        double probSum = 0;
        double normalProbSum = 0;
        double cheatProbSum = 0;
        int normalCount = 0;
        int cheatCount = 0;
        int tp = 0, tn = 0, fp = 0, fn = 0;
        DateTime valStartTime = DateTime.UtcNow;

        const int valBatchSize = 16;
        for (int start = 0; start < totalVal && !cancellationToken.IsCancellationRequested; start += valBatchSize)
        {
            int batchLen = Math.Min(valBatchSize, totalVal - start);
            List<ReplayTokens> batchTokens = new(batchLen);
            List<bool> batchIsCheat = new(batchLen);

            for (int j = 0; j < batchLen; j++)
            {
                ReplayDatasetEntry replay = TestDatasetProvider.GetReplay(start + j);
                if (!replay.ReplayTokens.HasFrames)
                    continue;

                batchTokens.Add(replay.ReplayTokens);
                batchIsCheat.Add(replay.Class != ReplayDatasetClass.Normal);
            }

            float lastBce = 0f;
            if (batchTokens.Count > 0)
            {
                // Batched single-view validation (parallel CPU extraction + batched GPU Stage 1/2/3)
                AntiCheatModelResult[] results = AntiCheatModel.RunInferenceBatch(batchTokens, useTta: false);

                for (int j = 0; j < results.Length; j++)
                {
                    AntiCheatModelResult result = results[j];
                    bool isCheat = batchIsCheat[j];
                    float p = Math.Clamp(result.ReplayProbability, 1e-6f, 1f - 1e-6f);
                    float bce = isCheat ? -MathF.Log(p) : -MathF.Log(1f - p);
                    lastBce = bce;

                    valLossSum += bce;
                    probSum += result.ReplayProbability;
                    scores.Add(result.ReplayProbability);
                    labels.Add(isCheat);

                    if (isCheat)
                    {
                        cheatProbSum += result.ReplayProbability;
                        cheatCount++;
                    }
                    else
                    {
                        normalProbSum += result.ReplayProbability;
                        normalCount++;
                    }

                    bool predictedCheat = result.ReplayProbability >= 0.5f;
                    if (predictedCheat)
                    {
                        if (isCheat) tp++;
                        else fp++;
                    }
                    else
                    {
                        if (isCheat) fn++;
                        else tn++;
                    }
                }
            }

            int processed = start + batchLen;
            TimeSpan valElapsed = DateTime.UtcNow - valStartTime;
            double valSec = Math.Max(1e-3, valElapsed.TotalSeconds);
            float runningValLoss = scores.Count > 0 ? (float)(valLossSum / scores.Count) : 0f;

            TrainingTracker.SetProgress(processed, Math.Max(1, totalVal));
            TrainingTracker.ReportStep(new TrainingStepUpdate(
                Epoch: epoch,
                TotalEpochs: totalEpochs,
                Phase: TrainingState.Testing,
                CurrentItem: processed,
                TotalItems: Math.Max(1, totalVal),
                CurrentStep: processed,
                TotalSteps: Math.Max(1, totalVal),
                LastLoss: lastBce,
                RunningLoss: runningValLoss,
                LearningRate: learningRate,
                StepsPerSecond: processed / valSec,
                ReplaysPerSecond: processed / valSec,
                PhaseElapsed: valElapsed));
        }

        int count = Math.Max(1, scores.Count);
        float valLoss = (float)(valLossSum / count);
        float f1 = F1Score.CalculateF1Score(tp, fp, fn);
        float rocAuc = AntiCheatMetrics.ComputeRocAuc(scores, labels);
        float prAuc = AntiCheatMetrics.ComputePrAuc(scores, labels);
        (float recallAt1Fpr, float thresholdAt1Fpr) = AntiCheatMetrics.ComputeRecallAndThresholdAtFpr(scores, labels, 0.01f);
        (float recallAtHalfFpr, float thresholdAtHalfFpr) = AntiCheatMetrics.ComputeRecallAndThresholdAtFpr(scores, labels, 0.005f);

        int valNegTotal = tn + fp;
        float valFpr = valNegTotal > 0 ? fp / (float)valNegTotal : 0f;
        float selectionScore = ComputeSelectionScore(prAuc, valFpr);
        bool metricsFinite = float.IsFinite(selectionScore) && float.IsFinite(valLoss);
        bool isBest = metricsFinite && (
            !hasBestSoFar ||
            selectionScore > bestSelectionScoreSoFar ||
            (selectionScore == bestSelectionScoreSoFar && valLoss < bestValLossSoFar));

        int staleCount = epoch < WarmupEpochs
            ? 0
            : metricsFinite && (!hasBestSoFar || selectionScore > bestMonitoredScoreSoFar + EarlyStoppingMinDelta)
                ? 0
                : priorStaleEpochs + 1;

        return new EpochStats(
            Epoch: epoch,
            TrainLoss: avgTrainLoss,
            ValLoss: valLoss,
            F1Score: f1,
            RocAuc: rocAuc,
            PrAuc: prAuc,
            RecallAt1PercentFpr: recallAt1Fpr,
            TruePositives: tp,
            TrueNegatives: tn,
            FalsePositives: fp,
            FalseNegatives: fn,
            AverageProbability: (float)(probSum / count),
            LearningRate: learningRate,
            Duration: DateTime.UtcNow - epochStartTime,
            AverageNormalProbability: normalCount > 0 ? (float)(normalProbSum / normalCount) : 0f,
            AverageCheatProbability: cheatCount > 0 ? (float)(cheatProbSum / cheatCount) : 0f,
            IsBest: isBest,
            EpochsWithoutImprovement: staleCount,
            ThresholdAt1PercentFpr: thresholdAt1Fpr,
            RecallAtHalfPercentFpr: recallAtHalfFpr,
            ThresholdAtHalfPercentFpr: thresholdAtHalfFpr);
    }

    static float ComputeSelectionScore(float prAuc, float fpr)
    {
        float clampedFpr = Math.Clamp(fpr, 0f, 1f);
        return SelectionPrAucWeight * prAuc + SelectionFprWeight * (1f - clampedFpr);
    }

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

    static void ShuffleInPlace(List<int> list)
    {
        for (int i = list.Count - 1; i > 0; i--)
        {
            int j = Random.Shared.Next(i + 1);
            (list[i], list[j]) = (list[j], list[i]);
        }
    }

    protected abstract OptimizerHelper CreateOptimizer();
    protected abstract LRScheduler? CreateScheduler(int totalEpochs);
}
