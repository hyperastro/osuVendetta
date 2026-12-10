using osuVendetta.Core.Anticheat.Data;

namespace osuVendetta.Core.Anticheat.Benchmark.Data;

public class AntiCheatBenchmarkDirectorySetting
{
    /// <summary>
    /// Optional human-readable label for this dataset split (e.g. "Normal", "Relax").
    /// </summary>
    public string? Label { get; init; }

    /// <summary>
    /// Directory containing the subdirectories and their replays
    /// </summary>
    public required DirectoryInfo Directory { get; init; }

    /// <summary>
    /// Processing the inference result to a usable benchmark result
    /// </summary>
    public required Func<AntiCheatModelResult, AntiCheatBenchmarkReplayResult> ResultProcessor { get; init; }

    /// <summary>
    /// Optional detailed result processor receiving the replay file and elapsed inference time (ms).
    /// </summary>
    public Func<FileInfo, AntiCheatModelResult, double, AntiCheatBenchmarkReplayResult>? DetailedResultProcessor { get; init; }
}
