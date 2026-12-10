using osuVendetta.Core.Anticheat.Benchmark.Data;
using osuVendetta.Core.Anticheat.Data;
using osuVendetta.Core.AntiCheat;
using osuVendetta.Core.Replays;
using osuVendetta.Core.Replays.Data;
using osuVendetta.Core.Utility;
using System.Diagnostics;

namespace osuVendetta.Core.Anticheat.Benchmark;

public class AntiCheatBenchmarkRunner : IAntiCheatBenchmarkRunner
{
    readonly IAntiCheatModel _antiCheatModel;
    readonly IReplayProcessor _replayProcessor;

    public AntiCheatBenchmarkRunner(IAntiCheatModel antiCheatModel, IReplayProcessor replayProcessor)
    {
        _antiCheatModel = antiCheatModel;
        _replayProcessor = replayProcessor;
    }

    public AntiCheatBenchmarkResult Run(AntiCheatBenchmarkSettings settings, IProgressReporter progressReporter)
    {
        List<(AntiCheatBenchmarkDirectorySetting Setting, List<FileInfo> Files)> work = new(settings.DirectorySettings.Length);
        int totalFiles = 0;

        for (int i = 0; i < settings.DirectorySettings.Length; i++)
        {
            AntiCheatBenchmarkDirectorySetting dirSetting = settings.DirectorySettings[i];
            List<FileInfo> files = dirSetting.Directory.Exists
                ? ReplayProcessor.EnumerateReplayFiles(dirSetting.Directory).ToList()
                : [];

            work.Add((dirSetting, files));
            totalFiles += files.Count;
        }

        progressReporter.SetMaxProgress(Math.Max(1, totalFiles));
        progressReporter.SetProgressTitle($"Benchmarking replays (0/{totalFiles})");

        List<AntiCheatBenchmarkDirectoryResult> results = new(work.Count);
        int completedCount = 0;

        foreach ((AntiCheatBenchmarkDirectorySetting setting, List<FileInfo> files) in work)
        {
            string label = string.IsNullOrWhiteSpace(setting.Label) ? setting.Directory.Name : setting.Label;
            List<AntiCheatBenchmarkReplayResult> replayResults = new(files.Count);
            const int batchSize = 8;

            for (int start = 0; start < files.Count; start += batchSize)
            {
                int count = Math.Min(batchSize, files.Count - start);
                (FileInfo File, ReplayTokens? Tokens, double ParseMs)[] parsed = new (FileInfo, ReplayTokens?, double)[count];

                Parallel.For(0, count, i =>
                {
                    FileInfo file = files[start + i];
                    Stopwatch sw = Stopwatch.StartNew();
                    try
                    {
                        using FileStream replayStream = File.OpenRead(file.FullName);
                        if (_replayProcessor.TryCreateTokens(replayStream, out ReplayTokens? tokens, out _) && tokens is not null)
                            parsed[i] = (file, tokens, sw.Elapsed.TotalMilliseconds);
                    }
                    catch
                    {
                        parsed[i] = (file, null, 0);
                    }
                });

                List<int> validIdx = new(count);
                List<ReplayTokens> validTokens = new(count);
                for (int i = 0; i < count; i++)
                {
                    if (parsed[i].Tokens is not null)
                    {
                        validIdx.Add(i);
                        validTokens.Add(parsed[i].Tokens!);
                    }
                    else
                    {
                        completedCount++;
                        progressReporter.Increment();
                    }
                }

                if (validTokens.Count > 0)
                {
                    Stopwatch inferSw = Stopwatch.StartNew();
                    AntiCheatModelResult[] batchResults = _antiCheatModel.RunInferenceBatch(validTokens);
                    inferSw.Stop();
                    double perReplayInferMs = inferSw.Elapsed.TotalMilliseconds / validTokens.Count;

                    for (int j = 0; j < validIdx.Count; j++)
                    {
                        var item = parsed[validIdx[j]];
                        AntiCheatModelResult modelRes = batchResults[j];
                        double elapsedMs = item.ParseMs + perReplayInferMs;

                        AntiCheatBenchmarkReplayResult res = setting.DetailedResultProcessor is not null
                            ? setting.DetailedResultProcessor(item.File, modelRes, elapsedMs)
                            : setting.ResultProcessor(modelRes);

                        replayResults.Add(res);
                        completedCount++;
                        progressReporter.Increment();
                    }
                }

                progressReporter.SetProgressTitle($"Benchmarking [{label}] ({completedCount}/{totalFiles})");
            }

            results.Add(new AntiCheatBenchmarkDirectoryResult(
                setting.Directory,
                replayResults.ToArray(),
                totalFilesFound: files.Count,
                label: label));
        }

        return new AntiCheatBenchmarkResult(results.ToArray());
    }
}
