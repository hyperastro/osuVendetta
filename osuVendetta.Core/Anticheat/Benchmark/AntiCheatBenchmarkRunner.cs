using osuVendetta.Core.Anticheat.Benchmark.Data;
using osuVendetta.Core.Anticheat.Data;
using osuVendetta.Core.AntiCheat;
using osuVendetta.Core.Replays;
using osuVendetta.Core.Replays.Data;
using osuVendetta.Core.Utility;
using System.Collections.Concurrent;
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
            ConcurrentBag<AntiCheatBenchmarkReplayResult> replayResults = [];

            Parallel.ForEach(files, replayFile =>
            {
                AntiCheatBenchmarkReplayResult? result = RunInference(replayFile, setting);
                int done = Interlocked.Increment(ref completedCount);

                progressReporter.Increment();
                if (done == totalFiles || done % 8 == 0)
                    progressReporter.SetProgressTitle($"Benchmarking [{label}] ({done}/{totalFiles})");

                if (result is not null)
                    replayResults.Add(result);
            });

            results.Add(new AntiCheatBenchmarkDirectoryResult(
                setting.Directory,
                replayResults.ToArray(),
                totalFilesFound: files.Count,
                label: label));
        }

        return new AntiCheatBenchmarkResult(results.ToArray());
    }

    AntiCheatBenchmarkReplayResult? RunInference(FileInfo file, AntiCheatBenchmarkDirectorySetting setting)
    {
        try
        {
            Stopwatch sw = Stopwatch.StartNew();
            using FileStream replayStream = File.OpenRead(file.FullName);
            if (!_replayProcessor.TryCreateTokens(replayStream, out ReplayTokens? tokens, out _) || tokens is null)
                return null;

            AntiCheatModelResult result = _antiCheatModel.RunInference(tokens);
            sw.Stop();

            if (setting.DetailedResultProcessor is not null)
                return setting.DetailedResultProcessor(file, result, sw.Elapsed.TotalMilliseconds);

            return setting.ResultProcessor(result);
        }
        catch
        {
            return null;
        }
    }
}
