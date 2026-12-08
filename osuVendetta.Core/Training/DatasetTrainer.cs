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
/// Multi-replay mini-batch MIL trainer with class-balanced sampling, osu!-safe augmentation,
/// asymmetric window supervision, cosine LR scheduling, and anti-cheat validation metrics.
/// </summary>
public abstract class DatasetTrainer : IDatasetTrainer
{
    public const string BestCheckpointFileName = "model.best.bin";

    public LRScheduler? Scheduler { get; protected set; }
    public OptimizerHelper? Optimizer { get; protected set; }
    public IAntiCheatModel AntiCheatModel { get; init; }
    public IReplayDatasetProvider TrainingDatasetProvider { get; init; }
    public IReplayDatasetProvider TestDatasetProvider { get; init; }
    public ITrainingTracker TrainingTracker { get; init; }

    public float MaxGradNorm { get; init; }
    public int BatchSize { get; init; }
    public float AuxWindowLossWeight { get; init; }
    public float FocalGamma { get; init; }
    public float TopKCheatFraction { get; init; }
    public ReplayAugmentationOptions Augmentation { get; init; }
    public int EarlyStoppingPatience { get; init; }
    public float EarlyStoppingMinDelta { get; init; }
    public double MinLearningRate { get; init; }

    public bool StoppedEarly { get; private set; }
    public string? StopReason { get; private set; }
    public string? BestCheckpointPath { get; private set; }

    readonly List<int> _normalTrainIndices = [];
    readonly List<int> _cheatTrainIndices = [];

    protected DatasetTrainer(
        IAntiCheatModel antiCheatModel,
        IReplayDatasetProvider trainingDatasetProvider,
        IReplayDatasetProvider testDatasetProvider,
        ITrainingTracker trainingTracker,
        float maxGradNorm = 1.0f,
        float auxWindowLossWeight = 0.3f,
        float focalGamma = 1.5f,
        float topKCheatFraction = 0.25f,
        ReplayAugmentationOptions? augmentation = null,
        int earlyStoppingPatience = 0,
        float earlyStoppingMinDelta = 1e-4f,
        double minLearningRate = 1e-5)
    {
        AntiCheatModel = antiCheatModel;
        TrainingDatasetProvider = trainingDatasetProvider;
        TestDatasetProvider = testDatasetProvider;
        TrainingTracker = trainingTracker;
        MaxGradNorm = maxGradNorm;
        BatchSize = Math.Max(2, antiCheatModel.Config.TrainBatchSize);
        AuxWindowLossWeight = auxWindowLossWeight;
        FocalGamma = focalGamma;
        TopKCheatFraction = Math.Clamp(topKCheatFraction, 0.05f, 1.0f);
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

        for (int i = 0; i < TrainingDatasetProvider.TotalReplays; i++)
        {
            DatasetEntryMetadata meta = TrainingDatasetProvider.GetReplayMetadata(i);
            if (meta.FrameCount == 0)
                continue;

            if (meta.Class == ReplayDatasetClass.Normal)
                _normalTrainIndices.Add(i);
            else
                _cheatTrainIndices.Add(i);
        }
    }

    public void Train(int epochsToTrain = 0, CancellationToken cancellationToken = default)
    {
        StoppedEarly = false;
        StopReason = null;
        BestCheckpointPath = null;

        bool isInfiniteEpochs = epochsToTrain <= 0;
        int effectivePatience = EarlyStoppingPatience > 0
            ? EarlyStoppingPatience
            : (isInfiniteEpochs ? 7 : 0);

        AntiCheatModel.Reset();
        Optimizer?.Dispose();
        Optimizer = CreateOptimizer();
        Scheduler = isInfiniteEpochs ? null : CreateScheduler(epochsToTrain);

        CountValidationClasses(out int valNormal, out int valCheat);
        TrainingTracker.SetRunMetadata(new TrainingRunMetadata(
            ModelName: AntiCheatModel.Config.Version.ToString(),
            DeviceName: AntiCheatModel.Device.ToString(),
            TotalEpochs: isInfiniteEpochs ? 0 : epochsToTrain,
            BatchSize: BatchSize,
            MaxWindowsPerReplay: AntiCheatModel.Config.MaxWindowsPerReplayTrain,
            TrainReplays: _normalTrainIndices.Count + _cheatTrainIndices.Count,
            TrainNormalReplays: _normalTrainIndices.Count,
            TrainCheatReplays: _cheatTrainIndices.Count,
            ValidationReplays: valNormal + valCheat,
            ValidationNormalReplays: valNormal,
            ValidationCheatReplays: valCheat,
            InitialLearningRate: GetCurrentLearningRate(),
            EarlyStoppingPatience: effectivePatience,
            IsAutoEpochs: isInfiniteEpochs));

        float bestPrAuc = float.NegativeInfinity;
        float bestValLoss = float.PositiveInfinity;
        float bestMonitoredPrAuc = float.NegativeInfinity;
        int bestEpochIndex = -1;
        int epochsWithoutImprovement = 0;
        int lrPlateauInterval = Math.Max(2, effectivePatience / 2);

        for (int epoch = 0; (isInfiniteEpochs || epoch < epochsToTrain) && !cancellationToken.IsCancellationRequested; epoch++)
        {
            EpochStats stats = TrainEpoch(
                epoch,
                isInfiniteEpochs ? 0 : epochsToTrain,
                bestPrAuc,
                bestValLoss,
                bestMonitoredPrAuc,
                bestEpochIndex >= 0,
                epochsWithoutImprovement,
                cancellationToken);

            if (cancellationToken.IsCancellationRequested)
                break;

            // Always save the best epoch model and only overwrite it when an epoch strictly improves
            if (stats.IsBest)
            {
                bestPrAuc = stats.PrAuc;
                bestValLoss = stats.ValLoss;
                bestEpochIndex = epoch;
                SaveCheckpointAtomic(BestCheckpointFileName);
                BestCheckpointPath = Path.GetFullPath(BestCheckpointFileName);
            }

            if (float.IsFinite(stats.PrAuc) && (float.IsNegativeInfinity(bestMonitoredPrAuc) || stats.PrAuc > bestMonitoredPrAuc + EarlyStoppingMinDelta))
            {
                bestMonitoredPrAuc = stats.PrAuc;
                epochsWithoutImprovement = 0;
            }
            else
            {
                epochsWithoutImprovement++;

                // In infinite-epoch mode (no fixed cosine schedule), halve LR on plateau to refine convergence
                if (Scheduler is null &&
                    effectivePatience > 0 &&
                    epochsWithoutImprovement < effectivePatience &&
                    epochsWithoutImprovement % lrPlateauInterval == 0)
                {
                    ReduceLearningRateOnPlateau(factor: 0.5);
                }
            }

            if (effectivePatience > 0 && epochsWithoutImprovement >= effectivePatience)
            {
                StoppedEarly = true;
                StopReason = $"No PR-AUC improvement (≥ {EarlyStoppingMinDelta:0.####}) for {epochsWithoutImprovement} consecutive epochs (best: Epoch {bestEpochIndex + 1}, PR-AUC {bestPrAuc:F4}).";
                TrainingTracker.MarkStoppedEarly(StopReason);
                break;
            }
        }
    }

    void ReduceLearningRateOnPlateau(double factor)
    {
        if (Optimizer is null)
            return;

        foreach (var group in Optimizer.ParamGroups)
            group.LearningRate = Math.Max(MinLearningRate, group.LearningRate * factor);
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
        float bestPrAucSoFar,
        float bestValLossSoFar,
        float bestMonitoredPrAucSoFar,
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

        for (int b = 0; b < totalBatches && !cancellationToken.IsCancellationRequested; b++)
        {
            int[] batchIndices = batches[b];
            float batchLoss = TrainBatchStep(batchIndices);

            lossSum += batchLoss;
            batchCount++;
            totalReplaysProcessed += batchIndices.Length;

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
                $"Device: {AntiCheatModel.Device} | Batch size: {BatchSize} | Max windows/replay: {AntiCheatModel.Config.MaxWindowsPerReplayTrain}\n" +
                $"Train Loss: {runningLoss:F4} | Steps/s: {stepsPerSecond:n1} | Replays/s: {replaysPerSecond:n1}");
        }

        float avgTrainLoss = batchCount > 0 ? (float)(lossSum / batchCount) : 0f;

        Scheduler?.step();

        TrainingTracker.SetTrainingState(TrainingState.Testing);
        EpochStats stats = ValidateEpoch(
            epoch,
            totalEpochs,
            avgTrainLoss,
            currentLr,
            epochStartTime,
            bestPrAucSoFar,
            bestValLossSoFar,
            bestMonitoredPrAucSoFar,
            hasBestSoFar,
            priorStaleEpochs,
            cancellationToken);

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
        List<int> cheatPool = [.. _cheatTrainIndices];
        ShuffleInPlace(normalPool);
        ShuffleInPlace(cheatPool);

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

    float TrainBatchStep(int[] batchIndices)
    {
        using IDisposable scope = NewDisposeScope();

        (ModelBatchInput input, float[] labels) = CollateTrainingBatch(batchIndices);
        using ModelBatchInput batchInput = input;

        Optimizer!.zero_grad();

        using ModelBatchOutput output = AntiCheatModel.ForwardBatch(batchInput, isTraining: true);

        Device dev = torch.device(AntiCheatModel.Device);
        using Tensor targetTensor = tensor(labels, [labels.Length, 1], dtype: ScalarType.Float32, device: dev);

        using Tensor loss = ComputeAsymmetricMilLoss(output, batchInput.WindowMask, targetTensor, labels);
        loss.backward();

        nn.utils.clip_grad_norm_(AntiCheatModel.GetParameters(), MaxGradNorm);
        Optimizer.step();

        return loss.detach().cpu().item<float>();
    }

    (ModelBatchInput Input, float[] Labels) CollateTrainingBatch(int[] batchIndices)
    {
        int b = batchIndices.Length;
        AntiCheatModelConfig cfg = AntiCheatModel.Config;

        ReplayWindowData[] extracted = new ReplayWindowData[b];
        float[] labels = new float[b];

        // Extract features + sliding windows + osu!-safe augmentations in parallel on CPU
        Parallel.For(0, b, i =>
        {
            ReplayDatasetEntry entry = TrainingDatasetProvider.GetReplay(batchIndices[i]);
            labels[i] = entry.Class == ReplayDatasetClass.Normal ? 0f : 1f;

            extracted[i] = ReplayFeatureExtractor.ExtractWindows(
                entry.ReplayTokens.RawFrames,
                entry.ReplayTokens.Mods,
                windowSize: cfg.StepsPerChunk,
                stride: cfg.WindowStride,
                maxWindows: cfg.MaxWindowsPerReplayTrain,
                isTraining: true,
                augmentation: Augmentation);
        });

        int maxK = 1;
        for (int i = 0; i < b; i++)
            if (extracted[i].WindowCount > maxK)
                maxK = extracted[i].WindowCount;

        int w = cfg.StepsPerChunk;
        int f = cfg.FeaturesPerStep;
        int m = cfg.ModContextSize;

        float[] featuresBuf = new float[b * maxK * w * f];
        float[] frameMaskBuf = new float[b * maxK * w];
        float[] windowMaskBuf = new float[b * maxK];
        float[] relPosBuf = new float[b * maxK];
        float[] modCtxBuf = new float[b * m];

        for (int i = 0; i < b; i++)
        {
            ReplayWindowData data = extracted[i];
            int k = data.WindowCount;

            Array.Copy(data.Features, 0, featuresBuf, i * maxK * w * f, k * w * f);
            Array.Copy(data.FrameMask, 0, frameMaskBuf, i * maxK * w, k * w);
            Array.Fill(windowMaskBuf, 1f, i * maxK, k);
            Array.Copy(data.WindowRelativePositions, 0, relPosBuf, i * maxK, k);
            Array.Copy(data.ModContext, 0, modCtxBuf, i * m, m);
        }

        Device dev = torch.device(AntiCheatModel.Device);

        ModelBatchInput batchInput = new()
        {
            Features = tensor(featuresBuf, [b, maxK, w, f], dtype: ScalarType.Float32, device: dev).MoveToOuterDisposeScope(),
            FrameMask = tensor(frameMaskBuf, [b, maxK, w], dtype: ScalarType.Float32, device: dev).MoveToOuterDisposeScope(),
            WindowMask = tensor(windowMaskBuf, [b, maxK], dtype: ScalarType.Float32, device: dev).MoveToOuterDisposeScope(),
            WindowRelativePositions = tensor(relPosBuf, [b, maxK], dtype: ScalarType.Float32, device: dev).MoveToOuterDisposeScope(),
            ModContext = tensor(modCtxBuf, [b, m], dtype: ScalarType.Float32, device: dev).MoveToOuterDisposeScope()
        };

        return (batchInput, labels);
    }

    Tensor ComputeAsymmetricMilLoss(
        ModelBatchOutput output,
        Tensor windowMask,
        Tensor replayTargets,
        float[] labelsHost)
    {
        using IDisposable scope = NewDisposeScope();

        // 1. Primary replay-level Focal BCEWithLogits loss
        Tensor replayBce = functional.binary_cross_entropy_with_logits(
            output.ReplayLogits,
            replayTargets,
            reduction: Reduction.None);

        Tensor replayLoss = FocalGamma > 0f
            ? (pow(1f - exp(-replayBce), FocalGamma) * replayBce).mean()
            : replayBce.mean();

        if (AuxWindowLossWeight <= 0f)
            return replayLoss.MoveToOuterDisposeScope();

        // 2. Asymmetric MIL auxiliary window loss:
        //    - Legit replay (y = 0): supervise ALL valid windows toward 0
        //    - Cheated replay (y = 1): supervise only top-K most suspicious windows toward 1
        //      (never forces breaks/intros or untoggled segments to predict 1)
        int batchSize = labelsHost.Length;
        List<Tensor> auxLosses = new(batchSize);

        for (int i = 0; i < batchSize; i++)
        {
            Tensor validIdx = windowMask[i].nonzero().squeeze(-1);
            long nValid = validIdx.shape[0];
            if (nValid == 0)
                continue;

            Tensor validLogits = output.WindowLogits[i].index_select(0, validIdx).squeeze(-1); // [nValid]

            if (labelsHost[i] < 0.5f)
            {
                Tensor zerosTarget = zeros_like(validLogits);
                auxLosses.Add(functional.binary_cross_entropy_with_logits(validLogits, zerosTarget));
            }
            else
            {
                int topK = Math.Max(1, (int)Math.Ceiling(nValid * TopKCheatFraction));
                (Tensor topLogits, Tensor _) = validLogits.topk(topK);
                Tensor onesTarget = ones_like(topLogits);
                auxLosses.Add(functional.binary_cross_entropy_with_logits(topLogits, onesTarget));
            }
        }

        Tensor totalLoss = auxLosses.Count > 0
            ? replayLoss + AuxWindowLossWeight * stack(auxLosses).mean()
            : replayLoss;

        return totalLoss.MoveToOuterDisposeScope();
    }

    EpochStats ValidateEpoch(
        int epoch,
        int totalEpochs,
        float avgTrainLoss,
        double learningRate,
        DateTime epochStartTime,
        float bestPrAucSoFar,
        float bestValLossSoFar,
        float bestMonitoredPrAucSoFar,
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

        for (int i = 0; i < totalVal && !cancellationToken.IsCancellationRequested; i++)
        {
            ReplayDatasetEntry replay = TestDatasetProvider.GetReplay(i);
            float bce = 0f;

            if (replay.ReplayTokens.HasFrames)
            {
                AntiCheatModelResult result = AntiCheatModel.RunInference(replay.ReplayTokens);

                bool isCheat = replay.Class != ReplayDatasetClass.Normal;
                float p = Math.Clamp(result.ReplayProbability, 1e-6f, 1f - 1e-6f);
                bce = isCheat ? -MathF.Log(p) : -MathF.Log(1f - p);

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

            int processed = i + 1;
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
                LastLoss: bce,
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
        float recallAt1Fpr = AntiCheatMetrics.ComputeRecallAtFpr(scores, labels, 0.01f);

        bool metricsFinite = float.IsFinite(prAuc) && float.IsFinite(valLoss);
        bool isBest = metricsFinite && (
            !hasBestSoFar ||
            prAuc > bestPrAucSoFar ||
            (prAuc == bestPrAucSoFar && valLoss < bestValLossSoFar));

        int staleCount = metricsFinite && (!hasBestSoFar || prAuc > bestMonitoredPrAucSoFar + EarlyStoppingMinDelta)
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
            EpochsWithoutImprovement: staleCount);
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
