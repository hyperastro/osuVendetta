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
        int earlyStoppingPatience = 12,
        float earlyStoppingMinDelta = 1e-4f,
        float positiveClassWeight = 1.0f,
        float labelSmoothing = 0.0f,
        int warmupEpochs = 2,
        double emaDecay = 0.995,
        IReplayDatasetProvider? calibrationDatasetProvider = null)
        : base(
            model,
            trainingDatasetProvider,
            testDatasetProvider,
            trainingTracker,
            maxGradNorm: maxGradNorm,
            auxWindowLossWeight: 0.3f,
            focalGamma: 0.5f,
            topKCheatFraction: 0.25f,
            positiveClassWeight: positiveClassWeight,
            labelSmoothing: labelSmoothing,
            warmupEpochs: warmupEpochs,
            emaDecay: emaDecay,
            augmentation: augmentation,
            earlyStoppingPatience: earlyStoppingPatience,
            earlyStoppingMinDelta: earlyStoppingMinDelta,
            minLearningRate: minLearningRate,
            rankingLossWeight: 0.15f,
            auxSubtypeLossWeight: 0.15f,
            autoScaleEmaDecay: true,
            calibrationDatasetProvider: calibrationDatasetProvider)
    {
        _learningRate = learningRate;
        _weightDecay = weightDecay;
        _minLearningRate = minLearningRate;
    }

    protected override OptimizerHelper CreateOptimizer()
    {
        // Decoupled weight decay: never decay 1D normalization scales, biases, or scalar ALiBi slopes
        List<Parameter> decayParams = [];
        List<Parameter> noDecayParams = [];

        foreach ((string name, Parameter param) in AntiCheatModel.GetNamedParameters())
        {
            if (!param.requires_grad)
                continue;

            if (param.dim() < 2 ||
                name.EndsWith("bias", StringComparison.Ordinal) ||
                name.Contains("norm", StringComparison.OrdinalIgnoreCase) ||
                name.Contains("relDistSlopes", StringComparison.OrdinalIgnoreCase))
            {
                noDecayParams.Add(param);
            }
            else
            {
                decayParams.Add(param);
            }
        }

        List<AdamW.ParamGroup> groups = [];
        if (decayParams.Count > 0)
        {
            groups.Add(new AdamW.ParamGroup(decayParams, new AdamW.Options
            {
                LearningRate = _learningRate,
                beta1 = 0.9,
                beta2 = 0.999,
                eps = 1e-8,
                weight_decay = _weightDecay
            }));
        }

        if (noDecayParams.Count > 0)
        {
            groups.Add(new AdamW.ParamGroup(noDecayParams, new AdamW.Options
            {
                LearningRate = _learningRate,
                beta1 = 0.9,
                beta2 = 0.999,
                eps = 1e-8,
                weight_decay = 0.0
            }));
        }

        return new AdamW(groups, lr: _learningRate, weight_decay: _weightDecay);
    }

    protected override LRScheduler? CreateScheduler(int totalEpochs)
    {
        int tMax = Math.Max(1, totalEpochs - WarmupEpochs);
        return CosineAnnealingLR(Optimizer!, T_max: tMax, eta_min: _minLearningRate);
    }
}
