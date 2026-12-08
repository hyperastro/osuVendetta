using osuVendetta.Core.AntiCheat;
using osuVendetta.Core.IO.Dataset;
using TorchSharp.Modules;
using static TorchSharp.torch.optim.lr_scheduler;

namespace osuVendetta.Core.Training;

public interface IDatasetTrainer
{
    LRScheduler? Scheduler { get; }
    OptimizerHelper? Optimizer { get; }
    IAntiCheatModel AntiCheatModel { get; }
    IReplayDatasetProvider TrainingDatasetProvider { get; }
    IReplayDatasetProvider TestDatasetProvider { get; }
    ITrainingTracker TrainingTracker { get; }
    float MaxGradNorm { get; }

    void Train(int epochsToTrain = 0, CancellationToken cancellationToken = default);
}
