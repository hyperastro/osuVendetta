using osuVendetta.CLI.Services;
using osuVendetta.CLI.UI;
using osuVendetta.CLI.UI.Renderers;
using osuVendetta.Core.Configuration;
using osuVendetta.Core.Replays;
using Spectre.Console;

namespace osuVendetta.CLI.Menu.Pages;

public sealed class InferenceMenuPage : MenuPage
{
    readonly IModelSession _session;
    readonly IInferenceService _inferenceService;

    public override string Title => "Inference";

    public InferenceMenuPage(IModelSession session, IInferenceService inferenceService)
    {
        _session = session;
        _inferenceService = inferenceService;
    }

    public override async Task<MenuPageResponse> DisplayAsync(CancellationToken cancellationToken = default)
    {
        CLIConfig config = BaseConfig.Load<CLIConfig>();
        float cheatThreshold = Math.Clamp(config.ClassificationThreshold, 0.01f, 0.9999f);
        float suspiciousThreshold = Math.Clamp(config.SuspiciousThreshold, 0.01f, cheatThreshold);

        ConsoleTheme.RenderPageHeader("Replay Inference", _session);

        if (!ConsolePrompts.EnsureWeightsOrContinue(_session, config, out bool loadedNewWeights))
            return MenuPageResponse.PreviousPage();

        if (loadedNewWeights)
        {
            AnsiConsole.Clear();
            ConsoleTheme.RenderPageHeader("Replay Inference", _session);
        }

        string? inputPath = ConsolePrompts.PromptPath(
            "Replay file (.osr / .txt) or folder path",
            allowFileOrDirectory: true,
            allowEmptyToCancel: true,
            customValidator: path =>
            {
                if (File.Exists(path))
                {
                    return ReplayProcessor.IsSupportedReplayFile(path)
                        ? ValidationResult.Success()
                        : ValidationResult.Error($"[indianred1]Expected an .osr or .txt replay file:[/] {Markup.Escape(Path.GetFileName(path))}");
                }

                if (Directory.Exists(path) && !ConsolePrompts.ContainsReplayFiles(path))
                    return ValidationResult.Error($"[indianred1]No .osr or .txt replay files found in:[/] {Markup.Escape(path)}");

                return ValidationResult.Success();
            });

        if (string.IsNullOrWhiteSpace(inputPath))
            return MenuPageResponse.PreviousPage();

        List<FileInfo> files = DiscoverReplays(inputPath);
        if (files.Count == 0)
        {
            AnsiConsole.MarkupLine($"[gold1]No .osr or .txt replay files found at:[/] {Markup.Escape(inputPath)}");
            ConsoleTheme.WaitForReturn();
            return MenuPageResponse.Retry();
        }

        InferenceBatchResult batchResult = null!;

        AnsiConsole.WriteLine();
        await AnsiConsole.Progress()
            .AutoClear(true)
            .Columns(
                new SpinnerColumn(),
                new TaskDescriptionColumn(),
                new ProgressBarColumn(),
                new PercentageColumn(),
                new ElapsedTimeColumn(),
                new RemainingTimeColumn())
            .StartAsync(async ctx =>
            {
                ProgressTask task = ctx.AddTask(
                    $"[cyan1]Analyzing {files.Count} replay(s)...[/]",
                    maxValue: Math.Max(1, files.Count));

                batchResult = await Task.Run(
                    () => _inferenceService.RunBatch(
                        files,
                        onProgress: (done, total, fileName) =>
                        {
                            task.Value = done;
                            if (done == total || total <= 10 || done % 4 == 0)
                                task.Description = $"[cyan1]Analyzing[/] [grey]({done}/{total})[/] {Markup.Escape(ConsoleTheme.Truncate(fileName, 32))}";
                        },
                        cancellationToken: cancellationToken),
                    cancellationToken);

                task.Value = task.MaxValue;
            });

        if (batchResult.Entries.Count == 1 && batchResult.Failures.Count == 0)
            return ShowSingleReplayLoop(batchResult.Entries[0], cheatThreshold, suspiciousThreshold);

        return ShowBatchLoop(batchResult, cheatThreshold, suspiciousThreshold);
    }

    MenuPageResponse ShowSingleReplayLoop(
        ReplayInferenceEntry entry,
        float cheatThreshold,
        float suspiciousThreshold)
    {
        bool showAllWindows = false;

        while (true)
        {
            AnsiConsole.Clear();
            ConsoleTheme.RenderPageHeader("Replay Inference", _session);
            InferenceRenderer.RenderSingleReplayReport(entry, cheatThreshold, suspiciousThreshold, showAllWindows);
            AnsiConsole.WriteLine();

            List<string> actions = [];
            if (entry.ModelResult.Segments.Length > 12)
                actions.Add(showAllWindows ? "Show top 12 windows" : $"Show all {entry.ModelResult.Segments.Length} windows");

            actions.Add("Analyze another replay / folder");
            actions.Add("Back to Main Menu");

            string selected = AnsiConsole.Prompt(
                new SelectionPrompt<string>()
                    .Title("[cyan1]Action:[/]")
                    .AddChoices(actions));

            if (selected.StartsWith("Show ", StringComparison.Ordinal))
            {
                showAllWindows = !showAllWindows;
                continue;
            }

            return selected == "Analyze another replay / folder"
                ? MenuPageResponse.Retry()
                : MenuPageResponse.PreviousPage();
        }
    }

    MenuPageResponse ShowBatchLoop(
        InferenceBatchResult batchResult,
        float cheatThreshold,
        float suspiciousThreshold)
    {
        while (true)
        {
            AnsiConsole.Clear();
            ConsoleTheme.RenderPageHeader("Replay Inference", _session);
            InferenceRenderer.RenderBatchSummary(batchResult, cheatThreshold, suspiciousThreshold);
            AnsiConsole.WriteLine();

            List<string> actions = [];
            if (batchResult.Entries.Count > 0)
                actions.Add("Inspect a replay in detail");

            actions.Add("Analyze another replay / folder");
            actions.Add("Back to Main Menu");

            string selected = AnsiConsole.Prompt(
                new SelectionPrompt<string>()
                    .Title("[cyan1]Action:[/]")
                    .AddChoices(actions));

            if (selected == "Inspect a replay in detail")
            {
                InspectReplayFromBatch(batchResult.Entries, cheatThreshold, suspiciousThreshold);
                continue;
            }

            return selected == "Analyze another replay / folder"
                ? MenuPageResponse.Retry()
                : MenuPageResponse.PreviousPage();
        }
    }

    void InspectReplayFromBatch(
        IReadOnlyList<ReplayInferenceEntry> entries,
        float cheatThreshold,
        float suspiciousThreshold)
    {
        const string backChoice = "← Back to batch summary";

        Dictionary<string, ReplayInferenceEntry> lookup = new();
        List<string> choices = [backChoice];

        for (int i = 0; i < entries.Count; i++)
        {
            ReplayInferenceEntry e = entries[i];
            string label = $"{i + 1,3}. {e.ModelResult.ReplayProbability * 100f,6:F2}%  |  {Markup.Escape(ConsoleTheme.Truncate(e.FileName, 56))}";
            lookup[label] = e;
            choices.Add(label);
        }

        string picked = AnsiConsole.Prompt(
            new SelectionPrompt<string>()
                .Title("[cyan1]Select replay to inspect:[/]")
                .PageSize(18)
                .AddChoices(choices));

        if (picked == backChoice || !lookup.TryGetValue(picked, out ReplayInferenceEntry? entry))
            return;

        bool showAllWindows = false;
        while (true)
        {
            AnsiConsole.Clear();
            ConsoleTheme.RenderPageHeader("Replay Inspection", _session);
            InferenceRenderer.RenderSingleReplayReport(entry, cheatThreshold, suspiciousThreshold, showAllWindows);
            AnsiConsole.WriteLine();

            List<string> subActions = [];
            if (entry.ModelResult.Segments.Length > 12)
                subActions.Add(showAllWindows ? "Show top 12 windows" : $"Show all {entry.ModelResult.Segments.Length} windows");

            subActions.Add("Back to batch summary");

            string action = AnsiConsole.Prompt(
                new SelectionPrompt<string>()
                    .Title("[cyan1]Action:[/]")
                    .AddChoices(subActions));

            if (action.StartsWith("Show ", StringComparison.Ordinal))
            {
                showAllWindows = !showAllWindows;
                continue;
            }

            break;
        }
    }

    static List<FileInfo> DiscoverReplays(string path)
    {
        if (File.Exists(path))
        {
            FileInfo file = new(path);
            return ReplayProcessor.IsSupportedReplayFile(file)
                ? [file]
                : [];
        }

        if (Directory.Exists(path))
        {
            DirectoryInfo dir = new(path);
            return ReplayProcessor.EnumerateReplayFiles(dir)
                .OrderBy(f => f.Name, StringComparer.OrdinalIgnoreCase)
                .ToList();
        }

        return [];
    }
}
