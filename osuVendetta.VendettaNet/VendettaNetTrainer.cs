using osuVendetta.Core.AntiCheat;
using osuVendetta.Core.IO.Dataset;
using osuVendetta.Core.Replays.Data;
using osuVendetta.Core.Training;
using TorchSharp.Modules;
using static TorchSharp.torch.optim;
using static TorchSharp.torch.optim.lr_scheduler;

namespace osuVendetta.VendettaNet;

public sealed class VendettaNetTrainer : DatasetTrainer
{
    readonly double _learningRate;
    readonly double _weightDecay;
    readonly double _minLearningRate;

    public VendettaNetTrainer(
        IAntiCheatModel model,
        IReplayDatasetProvider trainingDatasetProvider,
        IReplayDatasetProvider testDatasetProvider,
        ITrainingTracker trainingTracker,
        double learningRate = 1e-3,
        double weightDecay = 1e-2,
        double minLearningRate = 1e-5,
        float maxGradNorm = 1.0f,
        ReplayAugmentationOptions? augmentation = null,
        int earlyStoppingPatience = 7,
        float earlyStoppingMinDelta = 1e-4f)
        : base(
            model,
            trainingDatasetProvider,
            testDatasetProvider,
            trainingTracker,
            maxGradNorm: maxGradNorm,
            auxWindowLossWeight: 0.3f,
            focalGamma: 1.5f,
            topKCheatFraction: 0.25f,
            augmentation: augmentation,
            earlyStoppingPatience: earlyStoppingPatience,
            earlyStoppingMinDelta: earlyStoppingMinDelta,
            minLearningRate: minLearningRate)
    {
        _learningRate = learningRate;
        _weightDecay = weightDecay;
        _minLearningRate = minLearningRate;
    }

    protected override OptimizerHelper CreateOptimizer()
    {
        return new AdamW(AntiCheatModel.GetParameters(), lr: _learningRate, weight_decay: _weightDecay);
    }

    protected override LRScheduler? CreateScheduler(int totalEpochs)
    {
        int tMax = Math.Max(1, totalEpochs);
        return CosineAnnealingLR(Optimizer!, T_max: tMax, eta_min: _minLearningRate);
    }
}
