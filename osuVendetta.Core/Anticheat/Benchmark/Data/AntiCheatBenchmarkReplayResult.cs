namespace osuVendetta.Core.Anticheat.Benchmark.Data;

public class AntiCheatBenchmarkReplayResult
{
    /// <summary>
    /// How accurate was this result?
    /// </summary>
    public float Accuracy { get; init; }

    public string FileName { get; init; } = string.Empty;
    public string FilePath { get; init; } = string.Empty;
    public float Probability { get; init; }
    public float Logit { get; init; }
    public bool ExpectedCheat { get; init; }
    public bool PredictedCheat { get; init; }
    public int WindowCount { get; init; }
    public float MaxWindowProbability { get; init; }
    public double InferenceTimeMs { get; init; }
}
