using osuVendetta.Core.Anticheat.Data;
using osuVendetta.Core.AntiCheat;
using osuVendetta.Core.Replays;
using osuVendetta.Core.Replays.Data;
using System.Collections.Concurrent;
using System.Diagnostics;

namespace osuVendetta.CLI.Services;

internal sealed class InferenceService : IInferenceService
{
    readonly IAntiCheatModel _model;
    readonly IReplayProcessor _replayProcessor;

    public InferenceService(IAntiCheatModel model, IReplayProcessor replayProcessor)
    {
        _model = model;
        _replayProcessor = replayProcessor;
    }

    public InferenceBatchResult RunBatch(
        IReadOnlyList<FileInfo> replayFiles,
        Action<int, int, string>? onProgress = null,
        CancellationToken cancellationToken = default)
    {
        Stopwatch totalSw = Stopwatch.StartNew();
        ConcurrentBag<ReplayInferenceEntry> entries = [];
        ConcurrentBag<ReplayInferenceFailure> failures = [];

        int total = replayFiles.Count;
        int completed = 0;

        ParallelOptions options = new()
        {
            CancellationToken = cancellationToken
        };

        try
        {
            Parallel.ForEach(replayFiles, options, replayFile =>
            {
                Stopwatch itemSw = Stopwatch.StartNew();
                try
                {
                    using FileStream replayStream = File.OpenRead(replayFile.FullName);
                    if (!_replayProcessor.TryCreateTokens(replayStream, out ReplayTokens? tokens, out ReplayValidationResult validation) || tokens is null)
                    {
                        failures.Add(new ReplayInferenceFailure(
                            replayFile.Name,
                            replayFile.FullName,
                            validation.ValidationError ?? "Invalid or unsupported replay"));
                    }
                    else
                    {
                        AntiCheatModelResult modelResult = _model.RunInference(tokens);
                        itemSw.Stop();

                        int durationMs = ComputeDurationMs(tokens.RawFrames);

                        entries.Add(new ReplayInferenceEntry(
                            FileName: replayFile.Name,
                            FilePath: replayFile.FullName,
                            ModelResult: modelResult,
                            Mods: tokens.Mods,
                            FrameCount: tokens.RawFrames.Length,
                            DurationMs: durationMs,
                            ElapsedMs: itemSw.Elapsed.TotalMilliseconds));
                    }
                }
                catch (OperationCanceledException)
                {
                    throw;
                }
                catch (Exception ex)
                {
                    failures.Add(new ReplayInferenceFailure(
                        replayFile.Name,
                        replayFile.FullName,
                        ex.Message));
                }
                finally
                {
                    int done = Interlocked.Increment(ref completed);
                    onProgress?.Invoke(done, total, replayFile.Name);
                }
            });
        }
        catch (OperationCanceledException)
        {
            // Return partial results collected before cancellation
        }

        totalSw.Stop();

        List<ReplayInferenceEntry> orderedEntries = entries
            .OrderByDescending(e => e.ModelResult.ReplayProbability)
            .ThenBy(e => e.FileName, StringComparer.OrdinalIgnoreCase)
            .ToList();

        List<ReplayInferenceFailure> orderedFailures = failures
            .OrderBy(f => f.FileName, StringComparer.OrdinalIgnoreCase)
            .ToList();

        return new InferenceBatchResult(orderedEntries, orderedFailures, totalSw.Elapsed);
    }

    static int ComputeDurationMs(RawReplayFrame[] frames)
    {
        long sum = 0;
        for (int i = 0; i < frames.Length; i++)
            sum += Math.Max(0, frames[i].TimeDiff);

        return (int)Math.Min(sum, int.MaxValue);
    }
}

