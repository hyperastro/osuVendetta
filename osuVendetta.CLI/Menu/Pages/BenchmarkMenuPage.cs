using osuVendetta.CLI.Services;
using osuVendetta.CLI.UI;
using osuVendetta.CLI.UI.Renderers;
using osuVendetta.Core.Anticheat.Benchmark;
using osuVendetta.Core.Anticheat.Benchmark.Data;
using osuVendetta.Core.Anticheat.Data;
using osuVendetta.Core.Configuration;
using osuVendetta.Core.Training.Utility;
using osuVendetta.Core.Utility;
using Spectre.Console;
using System.Diagnostics;

namespace osuVendetta.CLI.Menu.Pages;

public sealed class BenchmarkMenuPage : MenuPage
{
    readonly IAntiCheatBenchmarkRunner _benchmarkRunner;
    readonly IModelSession _session;

    public override string Title => "Benchmark";

    public BenchmarkMenuPage(IAntiCheatBenchmarkRunner benchmarkRunner, IModelSession session)
    {
        _benchmarkRunner = benchmarkRunner;
        _session = session;
    }

    public override async Task<MenuPageResponse> DisplayAsync(CancellationToken cancellationToken = default)
    {
        CLIConfig config = BaseConfig.Load<CLIConfig>();
        float threshold = Math.Clamp(config.ClassificationThreshold, 0.01f, 0.9999f);

        ConsoleTheme.RenderPageHeader("Model Benchmark", _session);

        if (!ConsolePrompts.EnsureWeightsOrContinue(_session, config, out bool loadedNewWeights))
            return MenuPageResponse.PreviousPage();

        if (loadedNewWeights)
        {
            AnsiConsole.Clear();
            ConsoleTheme.RenderPageHeader("Model Benchmark", _session);
        }

        (DirectoryInfo? normalDir, DirectoryInfo? relaxDir, bool cancelled) = ResolveBenchmarkDirectories(config);
        if (cancelled || (normalDir is null && relaxDir is null))
            return MenuPageResponse.PreviousPage();

        while (true)
        {
            AnsiConsole.Clear();
            ConsoleTheme.RenderPageHeader("Model Benchmark", _session);

            AntiCheatBenchmarkResult? result = null;
            Stopwatch stopwatch = new();

            await AnsiConsole.Progress()
                .AutoClear(true)
                .Columns(
                    new SpinnerColumn(),
                    new TaskDescriptionColumn(),
                    new ProgressBarColumn(),
                    new PercentageColumn(),
                    new ElapsedTimeColumn(),
                    new RemainingTimeColumn())
                .StartAsync(async progressContext =>
                {
                    ProgressTask progress = progressContext.AddTask("[cyan1]Scanning benchmark directories...[/]");
                    ProgressReporter progressReporter = new(
                        value => progress.Increment(value),
                        value => progress.Value(value),
                        value => progress.MaxValue(Math.Max(1, value)),
                        title => progress.Description($"[cyan1]{Markup.Escape(title)}[/]"));

                    AntiCheatBenchmarkSettings settings = CreateSettings(normalDir, relaxDir, threshold);

                    stopwatch.Start();
                    result = await Task.Run(() => _benchmarkRunner.Run(settings, progressReporter), cancellationToken);
                    stopwatch.Stop();

                    progress.Value = progress.MaxValue;
                });

            if (result is null)
                return MenuPageResponse.PreviousPage();

            // Allow instant threshold exploration, snapping to target FPR, saving, re-run, or switching directories
            bool shouldRerun = false;
            string? statusNote = null;
            List<AntiCheatBenchmarkReplayResult> allReplays = result.DirectoryResults
                .SelectMany(d => d.ReplayResults)
                .ToList();
            bool hasBothClasses = allReplays.Any(r => !r.ExpectedCheat) && allReplays.Any(r => r.ExpectedCheat);

            while (true)
            {
                AnsiConsole.Clear();
                ConsoleTheme.RenderPageHeader("Model Benchmark", _session);
                BenchmarkRenderer.RenderReport(result, stopwatch.Elapsed, threshold);

                if (!string.IsNullOrWhiteSpace(statusNote))
                {
                    AnsiConsole.WriteLine();
                    AnsiConsole.MarkupLine(statusNote);
                    statusNote = null;
                }

                AnsiConsole.WriteLine();

                List<string> choices = ["Evaluate at a different threshold"];
                if (hasBothClasses)
                    choices.Add("Snap threshold to target FPR (0% / 0.1% / 0.5% / 1%)");
                choices.Add($"Save threshold ({threshold:F4}) to CLIConfig");
                choices.Add("Change benchmark directories");
                choices.Add("Re-run benchmark");
                choices.Add("Back to Main Menu");

                string action = AnsiConsole.Prompt(
                    new SelectionPrompt<string>()
                        .Title("[cyan1]Action:[/]")
                        .AddChoices(choices));

                if (action == "Evaluate at a different threshold")
                {
                    float newThr = AnsiConsole.Prompt(
                        new TextPrompt<float>("[cyan1]Classification threshold (0.01 – 0.9999):[/]")
                            .DefaultValue(threshold)
                            .Validate(v => v is >= 0.01f and <= 0.9999f
                                ? ValidationResult.Success()
                                : ValidationResult.Error("[indianred1]Enter a value between 0.01 and 0.9999.[/]")));

                    threshold = newThr;
                    continue;
                }

                if (action == "Snap threshold to target FPR (0% / 0.1% / 0.5% / 1%)")
                {
                    List<float> scores = allReplays.Select(r => r.Probability).ToList();
                    List<bool> labels = allReplays.Select(r => r.ExpectedCheat).ToList();

                    (string Label, float TargetFpr)[] presets =
                    [
                        ("≤ 0.0% FPR (zero false positives)", 0.0f),
                        ("≤ 0.1% FPR (1 in 1,000)", 0.001f),
                        ("≤ 0.5% FPR (1 in 200)", 0.005f),
                        ("≤ 1.0% FPR (1 in 100)", 0.01f),
                        ("≤ 2.0% FPR (1 in 50)", 0.02f)
                    ];

                    Dictionary<string, float> presetThresholds = new();
                    List<string> presetChoices = [];
                    foreach ((string label, float targetFpr) in presets)
                    {
                        AntiCheatMetrics.ThresholdOperatingPoint op = AntiCheatMetrics.ComputeOperatingPointAtFpr(scores, labels, targetFpr);
                        float clampedThr = Math.Clamp(op.Threshold, 0.01f, 0.9999f);
                        string item = $"{label}  →  thr {clampedThr:F4} (Rec {op.Recall * 100f:F1}%, FP {op.FalsePositives})";
                        presetChoices.Add(item);
                        presetThresholds[item] = clampedThr;
                    }
                    presetChoices.Add("Cancel");

                    string picked = AnsiConsole.Prompt(
                        new SelectionPrompt<string>()
                            .Title("[cyan1]Select target FPR operating point:[/]")
                            .AddChoices(presetChoices));

                    if (presetThresholds.TryGetValue(picked, out float snappedThr))
                    {
                        threshold = snappedThr;
                        statusNote = $"[cyan1]Switched active threshold to {threshold:F4} ({threshold * 100f:F2}%).[/]";
                    }

                    continue;
                }

                if (action.StartsWith("Save threshold", StringComparison.Ordinal))
                {
                    config.ClassificationThreshold = threshold;
                    if (config.SuspiciousThreshold > threshold)
                        config.SuspiciousThreshold = MathF.Round(Math.Max(0.01f, threshold * 0.6f), 4);
                    BaseConfig.Save(config);
                    statusNote = $"[springgreen2]Saved ClassificationThreshold = {threshold:F4} ({threshold * 100f:F2}%) to CLIConfig.json.[/]";
                    continue;
                }

                if (action == "Change benchmark directories")
                {
                    (DirectoryInfo? newNormal, DirectoryInfo? newRelax, bool changeCancelled) = PromptBothBenchmarkDirectories(config);
                    if (!changeCancelled && (newNormal is not null || newRelax is not null))
                    {
                        normalDir = newNormal;
                        relaxDir = newRelax;
                        shouldRerun = true;
                        break;
                    }

                    continue;
                }

                if (action == "Re-run benchmark")
                {
                    shouldRerun = true;
                    break;
                }

                return MenuPageResponse.PreviousPage();
            }

            if (!shouldRerun)
                return MenuPageResponse.PreviousPage();
        }
    }

    static (DirectoryInfo? NormalDir, DirectoryInfo? RelaxDir, bool Cancelled) ResolveBenchmarkDirectories(CLIConfig config)
    {
        bool normalValid = ConsolePrompts.IsValidReplayDirectory(config.ModelBenchmarkNormalDatasetDirectory, requireReplayFiles: true);
        bool relaxValid = ConsolePrompts.IsValidReplayDirectory(config.ModelBenchmarkRelaxDatasetDirectory, requireReplayFiles: true);

        if (normalValid && relaxValid)
        {
            return (
                new DirectoryInfo(config.ModelBenchmarkNormalDatasetDirectory),
                new DirectoryInfo(config.ModelBenchmarkRelaxDatasetDirectory),
                false);
        }

        string normalStatus = DescribeDirectoryStatus(config.ModelBenchmarkNormalDatasetDirectory);
        string relaxStatus = DescribeDirectoryStatus(config.ModelBenchmarkRelaxDatasetDirectory);

        string headerText = !normalValid && !relaxValid
            ? "[indianred1 bold] Missing Benchmark Directories [/]"
            : "[gold1 bold] Incomplete Benchmark Directories [/]";

        Color borderColor = !normalValid && !relaxValid ? Color.IndianRed1 : Color.Gold1;

        Panel panel = new Panel(new Markup(
            $"[grey]Normal:[/] {Markup.Escape(ConsolePrompts.FormatSafeFullPath(config.ModelBenchmarkNormalDatasetDirectory))}  {normalStatus}\n" +
            $"[grey]Relax: [/] {Markup.Escape(ConsolePrompts.FormatSafeFullPath(config.ModelBenchmarkRelaxDatasetDirectory))}  {relaxStatus}\n\n" +
            $"[grey]Supply valid folder(s) containing .osr or .txt replays below without leaving this screen.[/]"))
            .Header(headerText)
            .Border(BoxBorder.Rounded)
            .BorderStyle(new Style(borderColor));

        AnsiConsole.Write(panel);
        AnsiConsole.WriteLine();

        while (true)
        {
            List<string> choices = [];
            if (!normalValid && !relaxValid)
            {
                choices.Add("Enter Normal & Relax benchmark folders");
            }
            else if (!normalValid)
            {
                choices.Add("Provide missing Normal folder");
                choices.Add("Continue with Relax folder only");
                choices.Add("Change both benchmark folders");
            }
            else
            {
                choices.Add("Provide missing Relax folder");
                choices.Add("Continue with Normal folder only");
                choices.Add("Change both benchmark folders");
            }

            choices.Add("Cancel & return");

            string choice = AnsiConsole.Prompt(
                new SelectionPrompt<string>()
                    .Title("[cyan1]How would you like to proceed?[/]")
                    .AddChoices(choices));

            if (choice == "Cancel & return")
                return (null, null, true);

            if (choice == "Continue with Relax folder only")
                return (null, new DirectoryInfo(config.ModelBenchmarkRelaxDatasetDirectory), false);

            if (choice == "Continue with Normal folder only")
                return (new DirectoryInfo(config.ModelBenchmarkNormalDatasetDirectory), null, false);

            if (choice == "Provide missing Normal folder")
            {
                string? path = ConsolePrompts.PromptReplayDirectoryPath(
                    "Benchmark Normal (.osr / .txt) folder path",
                    requireReplayFiles: true,
                    allowEmptyToCancel: true);

                if (path is null)
                {
                    AnsiConsole.WriteLine();
                    continue;
                }

                DirectoryInfo pickedNormal = new(path);
                ConsolePrompts.OfferSaveConfig(
                    config,
                    "Normal benchmark folder",
                    cfg => cfg.ModelBenchmarkNormalDatasetDirectory = pickedNormal.FullName,
                    defaultValue: true);

                return (pickedNormal, new DirectoryInfo(config.ModelBenchmarkRelaxDatasetDirectory), false);
            }

            if (choice == "Provide missing Relax folder")
            {
                string? path = ConsolePrompts.PromptReplayDirectoryPath(
                    "Benchmark Relax / Cheat (.osr / .txt) folder path",
                    requireReplayFiles: true,
                    allowEmptyToCancel: true);

                if (path is null)
                {
                    AnsiConsole.WriteLine();
                    continue;
                }

                DirectoryInfo pickedRelax = new(path);
                ConsolePrompts.OfferSaveConfig(
                    config,
                    "Relax benchmark folder",
                    cfg => cfg.ModelBenchmarkRelaxDatasetDirectory = pickedRelax.FullName,
                    defaultValue: true);

                return (new DirectoryInfo(config.ModelBenchmarkNormalDatasetDirectory), pickedRelax, false);
            }

            (DirectoryInfo? newNormal, DirectoryInfo? newRelax, bool cancelled) = PromptBothBenchmarkDirectories(config);
            if (!cancelled && (newNormal is not null || newRelax is not null))
                return (newNormal, newRelax, false);

            AnsiConsole.WriteLine();
        }
    }

    static (DirectoryInfo? NormalDir, DirectoryInfo? RelaxDir, bool Cancelled) PromptBothBenchmarkDirectories(CLIConfig config)
    {
        AnsiConsole.MarkupLine("[grey]Provide folders containing .osr or .txt replays. Leave one blank to skip that split, or leave both blank to cancel.[/]");

        string? normalPath = ConsolePrompts.PromptReplayDirectoryPath(
            "Benchmark Normal (.osr / .txt) folder path",
            requireReplayFiles: true,
            allowEmptyToCancel: true);

        string? relaxPath = ConsolePrompts.PromptReplayDirectoryPath(
            "Benchmark Relax / Cheat (.osr / .txt) folder path",
            requireReplayFiles: true,
            allowEmptyToCancel: true);

        if (normalPath is null && relaxPath is null)
            return (null, null, true);

        DirectoryInfo? normalDir = normalPath is not null ? new DirectoryInfo(normalPath) : null;
        DirectoryInfo? relaxDir = relaxPath is not null ? new DirectoryInfo(relaxPath) : null;

        ConsolePrompts.OfferSaveConfig(
            config,
            "benchmark directory path(s)",
            cfg =>
            {
                if (normalDir is not null)
                    cfg.ModelBenchmarkNormalDatasetDirectory = normalDir.FullName;
                if (relaxDir is not null)
                    cfg.ModelBenchmarkRelaxDatasetDirectory = relaxDir.FullName;
            },
            defaultValue: true);

        return (normalDir, relaxDir, false);
    }

    static string DescribeDirectoryStatus(string? path)
    {
        if (string.IsNullOrWhiteSpace(path))
            return "[grey](Not set)[/]";

        if (!ConsolePrompts.TryValidatePathSyntax(path, out _))
            return "[indianred1](Invalid path)[/]";

        if (!Directory.Exists(path))
            return "[indianred1](Missing)[/]";

        int count = ConsolePrompts.CountReplayFiles(path);
        return count > 0
            ? $"[springgreen2]({count:N0} replay files)[/]"
            : "[gold1](No .osr / .txt files found)[/]";
    }

    static AntiCheatBenchmarkSettings CreateSettings(
        DirectoryInfo? normalDir,
        DirectoryInfo? relaxDir,
        float threshold)
    {
        List<AntiCheatBenchmarkDirectorySetting> dirs = [];

        if (normalDir is not null && normalDir.Exists)
        {
            dirs.Add(new AntiCheatBenchmarkDirectorySetting
            {
                Label = "Normal",
                Directory = normalDir,
                ResultProcessor = m => BuildReplayResult(null, m, 0, isCheat: false, threshold),
                DetailedResultProcessor = (file, m, ms) => BuildReplayResult(file, m, ms, isCheat: false, threshold)
            });
        }

        if (relaxDir is not null && relaxDir.Exists)
        {
            dirs.Add(new AntiCheatBenchmarkDirectorySetting
            {
                Label = "Relax / Cheat",
                Directory = relaxDir,
                ResultProcessor = m => BuildReplayResult(null, m, 0, isCheat: true, threshold),
                DetailedResultProcessor = (file, m, ms) => BuildReplayResult(file, m, ms, isCheat: true, threshold)
            });
        }

        return new AntiCheatBenchmarkSettings
        {
            DirectorySettings = dirs.ToArray()
        };
    }

    static AntiCheatBenchmarkReplayResult BuildReplayResult(
        FileInfo? file,
        AntiCheatModelResult modelResult,
        double inferenceTimeMs,
        bool isCheat,
        float threshold)
    {
        bool predictedCheat = modelResult.ReplayProbability >= threshold;
        bool isCorrect = predictedCheat == isCheat;
        float maxWinProb = modelResult.Segments.Length > 0 ? modelResult.Segments.Max() : 0f;

        return new AntiCheatBenchmarkReplayResult
        {
            Accuracy = isCorrect ? 1f : 0f,
            FileName = file?.Name ?? string.Empty,
            FilePath = file?.FullName ?? string.Empty,
            Probability = modelResult.ReplayProbability,
            Logit = modelResult.ReplayLogit,
            ExpectedCheat = isCheat,
            PredictedCheat = predictedCheat,
            WindowCount = modelResult.Segments.Length,
            MaxWindowProbability = maxWinProb,
            InferenceTimeMs = inferenceTimeMs
        };
    }
}