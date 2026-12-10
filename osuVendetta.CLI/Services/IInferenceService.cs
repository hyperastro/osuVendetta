using OsuParsers.Enums;
using osuVendetta.Core.Anticheat.Data;

namespace osuVendetta.CLI.Services;

public sealed record class ReplayInferenceEntry(
    string FileName,
    string FilePath,
    AntiCheatModelResult ModelResult,
    Mods Mods,
    int FrameCount,
    int DurationMs,
    double ElapsedMs);

public sealed record class ReplayInferenceFailure(
    string FileName,
    string FilePath,
    string Reason);

public sealed record class InferenceBatchResult(
    IReadOnlyList<ReplayInferenceEntry> Entries,
    IReadOnlyList<ReplayInferenceFailure> Failures,
    TimeSpan TotalElapsed);

public interface IInferenceService
{
    InferenceBatchResult RunBatch(
        IReadOnlyList<FileInfo> replayFiles,
        Action<int, int, string>? onProgress = null,
        CancellationToken cancellationToken = default);
}

