namespace osuVendetta.Core.Training;

public enum TrainingState
{
    Training,
    Testing,
    Calibrating
}

public sealed record class TrainingRunMetadata(
    string ModelName,
    string DeviceName,
    int TotalEpochs,
    int BatchSize,
    int MaxWindowsPerReplay,
    int TrainReplays,
    int TrainNormalReplays,
    int TrainCheatReplays,
    int ValidationReplays,
    int ValidationNormalReplays,
    int ValidationCheatReplays,
    double InitialLearningRate,
    int EarlyStoppingPatience = 0,
    bool IsAutoEpochs = false);

public sealed record class TrainingStepUpdate(
    int Epoch,
    int TotalEpochs,
    TrainingState Phase,
    int CurrentItem,
    int TotalItems,
    int CurrentStep,
    int TotalSteps,
    float LastLoss,
    float RunningLoss,
    double LearningRate,
    double StepsPerSecond,
    double ReplaysPerSecond,
    TimeSpan PhaseElapsed);

public interface ITrainingTracker
{
    int CurrentEpoch { get; }
    int CurrentProgress { get; }
    EpochStats? LastEpoch { get; }
    int MaxProgress { get; }
    IReadOnlyList<EpochStats> PreviousEpochs { get; }

    TrainingState TrainingState { get; }

    EpochStats this[int epochIndex] { get; }

    Task DisplayAsync(CancellationToken cancellationToken);

    void SetFooter(string footer);
    void SetTrainingState(TrainingState state);
    void IncrementProgress();
    void ResetProgress();
    void SetProgress(int current);
    void SetProgress(int current, int max);
    void SubmitEpoch(EpochStats stats);

    void SetRunMetadata(TrainingRunMetadata metadata) { }
    void ReportStep(TrainingStepUpdate update) { }
    void MarkStoppedEarly(string reason) { }
    void SetCalibrationResult(
        float temperature,
        float thresholdAt1PercentFpr,
        float recallAt1PercentFpr,
        float thresholdAtHalfPercentFpr,
        float recallAtHalfPercentFpr,
        float thresholdAt01PercentFpr = 1.0f,
        float recallAt01PercentFpr = 0f,
        float logitBias = 0f,
        bool isHeldOutCalibration = false) { }
}