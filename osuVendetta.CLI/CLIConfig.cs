using osuVendetta.Core.Configuration;

namespace osuVendetta.CLI;

public class CLIConfig : BaseConfig
{
    public string TrainingDataset { get; set; } = "Data/Training/V2/trainDataset.bin";
    public string? TestDataset { get; set; } = string.Empty;
    public float ValidationSplitFraction { get; set; } = 0.15f;
    public int MaxTrainingReplays { get; set; } = 0;
    public int? MaxEpochs { get; set; } = null;
    public int EarlyStoppingPatience { get; set; } = 12;
    public float EarlyStoppingMinDelta { get; set; } = 0.0001f;
    public string ModelBenchmarkNormalDatasetDirectory { get; set; } = "Data/Benchmark/V1/Normal";
    public string ModelBenchmarkRelaxDatasetDirectory { get; set; } = "Data/Benchmark/V1/Relax";
    public string GlobalBenchmarkDir { get; set; } = "Data/Benchmark";
    public string? ModelPath { get; set; } = string.Empty;
    public float ClassificationThreshold { get; set; } = 0.50f;
    public float SuspiciousThreshold { get; set; } = 0.30f;
}
