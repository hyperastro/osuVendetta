namespace osuVendetta.Core.Training;

public record class EpochStats(
    int Epoch,
    float TrainLoss,
    float ValLoss,
    float F1Score,
    float RocAuc,
    float PrAuc,
    float RecallAt1PercentFpr,
    int TruePositives,
    int TrueNegatives,
    int FalsePositives,
    int FalseNegatives,
    float AverageProbability,
    double LearningRate = 0,
    TimeSpan Duration = default,
    float AverageNormalProbability = 0f,
    float AverageCheatProbability = 0f,
    bool IsBest = false,
    int EpochsWithoutImprovement = 0,
    float ThresholdAt1PercentFpr = 0.5f,
    float RecallAtHalfPercentFpr = 0f,
    float ThresholdAtHalfPercentFpr = 0.5f);
