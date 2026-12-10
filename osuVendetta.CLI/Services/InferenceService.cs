using osuVendetta.Core.Anticheat.Data;
using osuVendetta.Core.AntiCheat;
using osuVendetta.Core.Replays;
using osuVendetta.Core.Replays.Data;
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
        List<ReplayInferenceEntry> entries = new(replayFiles.Count);
        List<ReplayInferenceFailure> failures = [];

        int total = replayFiles.Count;
        int completed = 0;
        const int inferenceBatchSize = 8;

        for (int start = 0; start < total && !cancellationToken.IsCancellationRequested; start += inferenceBatchSize)
        {
            int count = Math.Min(inferenceBatchSize, total - start);
            (FileInfo File, ReplayTokens? Tokens, string? Error, double ParseMs)[] parsed =
                new (FileInfo, ReplayTokens?, string?, double)[count];

            Parallel.For(0, count, i =>
            {
                FileInfo replayFile = replayFiles[start + i];
                Stopwatch parseSw = Stopwatch.StartNew();
                try
                {
                    using FileStream replayStream = File.OpenRead(replayFile.FullName);
                    if (!_replayProcessor.TryCreateTokens(replayStream, out ReplayTokens? tokens, out ReplayValidationResult validation) || tokens is null)
                    {
                        parsed[i] = (replayFile, null, validation.ValidationError ?? "Invalid or unsupported replay", parseSw.Elapsed.TotalMilliseconds);
                    }
                    else
                    {
                        parsed[i] = (replayFile, tokens, null, parseSw.Elapsed.TotalMilliseconds);
                    }
                }
                catch (Exception ex)
                {
                    parsed[i] = (replayFile, null, ex.Message, parseSw.Elapsed.TotalMilliseconds);
                }
            });

            List<int> validIndices = new(count);
            List<ReplayTokens> validTokens = new(count);
            for (int i = 0; i < count; i++)
            {
                if (parsed[i].Tokens is not null)
                {
                    validIndices.Add(i);
                    validTokens.Add(parsed[i].Tokens!);
                }
                else
                {
                    failures.Add(new ReplayInferenceFailure(
                        parsed[i].File.Name,
                        parsed[i].File.FullName,
                        parsed[i].Error ?? "Invalid or unsupported replay"));
                    completed++;
                    onProgress?.Invoke(completed, total, parsed[i].File.Name);
                }
            }

            if (validTokens.Count > 0 && !cancellationToken.IsCancellationRequested)
            {
                Stopwatch inferSw = Stopwatch.StartNew();
                AntiCheatModelResult[] batchResults = _model.RunInferenceBatch(validTokens);
                inferSw.Stop();
                double perReplayInferMs = inferSw.Elapsed.TotalMilliseconds / validTokens.Count;

                for (int j = 0; j < validIndices.Count; j++)
                {
                    var item = parsed[validIndices[j]];
                    ReplayTokens tok = item.Tokens!;
                    entries.Add(new ReplayInferenceEntry(
                        FileName: item.File.Name,
                        FilePath: item.File.FullName,
                        ModelResult: batchResults[j],
                        Mods: tok.Mods,
                        FrameCount: tok.RawFrames.Length,
                        DurationMs: ComputeDurationMs(tok.RawFrames),
                        ElapsedMs: item.ParseMs + perReplayInferMs));

                    completed++;
                    onProgress?.Invoke(completed, total, item.File.Name);
                }
            }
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

