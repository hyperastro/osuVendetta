using osuVendetta.CLI.Services;
using osuVendetta.CLI.UI;
using osuVendetta.Core.Configuration;
using osuVendetta.Core.IO.Dataset;
using osuVendetta.Core.Replays;
using Spectre.Console;
using System.Diagnostics;

namespace osuVendetta.CLI.Menu.Pages;

public sealed class CreateDatasetPage : MenuPage
{
    readonly IReplayProcessor _replayProcessor;
    readonly IModelSession _session;

    public override string Title => "Create Dataset";

    public CreateDatasetPage(IReplayProcessor replayProcessor, IModelSession session)
    {
        _replayProcessor = replayProcessor;
        _session = session;
    }

    public override async Task<MenuPageResponse> DisplayAsync(CancellationToken cancellationToken = default)
    {
        ConsoleTheme.RenderPageHeader("Create DatasetArchive v2", _session, "Sanitized raw frames + player/beatmap/mod metadata");

        string? normalDatasetPath = ConsolePrompts.PromptReplayDirectoryPath(
            "Normal (.osr / .txt) folder path",
            requireReplayFiles: true,
            allowEmptyToCancel: true);

        if (string.IsNullOrWhiteSpace(normalDatasetPath))
            return MenuPageResponse.PreviousPage();

        string? cheatDatasetPath = ConsolePrompts.PromptReplayDirectoryPath(
            "Cheated / Relax (.osr / .txt) folder path",
            requireReplayFiles: true,
            allowEmptyToCancel: true);

        if (string.IsNullOrWhiteSpace(cheatDatasetPath))
            return MenuPageResponse.PreviousPage();

        string? destinationPath = ConsolePrompts.PromptOutputFilePath(
            "Output archive (.bin) path",
            allowEmptyToCancel: true);

        if (string.IsNullOrWhiteSpace(destinationPath))
            return MenuPageResponse.PreviousPage();

        List<FileInfo> normalFiles = GatherFiles(normalDatasetPath);
        List<FileInfo> cheatFiles = GatherFiles(cheatDatasetPath);

        Dictionary<ReplayDatasetClass, List<FileInfo>> datasets = new()
        {
            { ReplayDatasetClass.Normal, normalFiles },
            { ReplayDatasetClass.Relax, cheatFiles }
        };

        int totalEntries = normalFiles.Count + cheatFiles.Count;
        if (totalEntries == 0)
        {
            AnsiConsole.MarkupLine("[gold1]No .osr or .txt replay files found in either folder.[/]");
            ConsoleTheme.WaitForReturn();
            return MenuPageResponse.Retry();
        }

        AnsiConsole.WriteLine();
        AnsiConsole.MarkupLine(
            $"[grey]Discovered:[/] [white bold]{totalEntries:N0}[/] replay files  " +
            $"([springgreen2]{normalFiles.Count:N0} Normal[/] / [indianred1]{cheatFiles.Count:N0} Relax[/])");
        AnsiConsole.WriteLine();

        FileInfo outputFile = new(destinationPath);
        DatasetCreationSummary summary = default;
        Stopwatch sw = Stopwatch.StartNew();

        await AnsiConsole.Progress()
            .AutoClear(true)
            .Columns(
                new SpinnerColumn(),
                new TaskDescriptionColumn(),
                new ProgressBarColumn(),
                new PercentageColumn(),
                new ElapsedTimeColumn(),
                new RemainingTimeColumn())
            .StartAsync(async context =>
            {
                ProgressTask progressTask = context.AddTask(
                    "[cyan1]Decoding & archiving .osr / .txt replays[/]",
                    maxValue: Math.Max(1, totalEntries));

                summary = await Task.Run(
                    () => DatasetArchive.Create(outputFile, datasets, _replayProcessor, progressTask),
                    cancellationToken);

                progressTask.Value = progressTask.MaxValue;
            });

        sw.Stop();

        AnsiConsole.Clear();
        ConsoleTheme.RenderPageHeader("Create DatasetArchive v2", _session);
        RenderCreationSummary(outputFile, summary, sw.Elapsed);

        if (summary.TotalWritten > 0 && outputFile.Exists)
        {
            AnsiConsole.WriteLine();
            string nextAction = AnsiConsole.Prompt(
                new SelectionPrompt<string>()
                    .Title("[cyan1]What would you like to do next?[/]")
                    .AddChoices(
                        "Train model with this dataset (saves as default TrainingDataset)",
                        "Save as default TrainingDataset & return to Main Menu",
                        "Return to Main Menu"));

            if (nextAction.StartsWith("Train model", StringComparison.Ordinal))
            {
                SaveAsDefaultTrainingDataset(outputFile);
                return MenuPageResponse.NextPage<TrainingMenuPage>();
            }

            if (nextAction.StartsWith("Save as default", StringComparison.Ordinal))
            {
                SaveAsDefaultTrainingDataset(outputFile);
                return MenuPageResponse.ToMainMenu();
            }

            return MenuPageResponse.ToMainMenu();
        }

        ConsoleTheme.WaitForReturn("Press Enter to return to Main Menu...");
        return MenuPageResponse.ToMainMenu();
    }

    static void SaveAsDefaultTrainingDataset(FileInfo outputFile)
    {
        CLIConfig config = BaseConfig.Load<CLIConfig>();
        config.TrainingDataset = outputFile.FullName;
        BaseConfig.Save(config);
    }

    static void RenderCreationSummary(FileInfo outputFile, DatasetCreationSummary summary, TimeSpan elapsed)
    {
        outputFile.Refresh();
        int totalAttempted = summary.TotalWritten + summary.TotalSkipped;
        double keepRate = totalAttempted > 0 ? summary.TotalWritten * 100.0 / totalAttempted : 0;

        Table overview = new Table()
            .Border(TableBorder.Rounded)
            .BorderStyle(new Style(Color.SpringGreen2))
            .Title("[springgreen2 bold]DatasetArchive v2 Created[/]")
            .AddColumns("[grey]Property[/]", "[grey]Value[/]");

        overview.AddRow("Output File", $"[white]{Markup.Escape(outputFile.FullName)}[/]");
        overview.AddRow("Archive Size", outputFile.Exists ? $"[cyan1]{ConsoleTheme.FormatBytes(outputFile.Length)}[/]" : "[grey]-[/]");
        overview.AddRow("Replays Written", $"[springgreen2 bold]{summary.TotalWritten:N0}[/] [grey]({keepRate:F1}% kept)[/]");
        overview.AddRow("Replays Skipped", summary.TotalSkipped > 0 ? $"[gold1]{summary.TotalSkipped:N0}[/]" : "[grey]0[/]");
        overview.AddRow("Elapsed Time", $"[white]{ConsoleTheme.FormatDuration(elapsed)}[/]");

        AnsiConsole.Write(overview);

        if (summary.CountsByClass.Count > 0)
        {
            AnsiConsole.WriteLine();
            int maxClass = Math.Max(1, summary.CountsByClass.Values.Max());

            Table dist = new Table()
                .Border(TableBorder.Rounded)
                .BorderStyle(new Style(Color.Grey35))
                .Title("[bold]Class Distribution[/]")
                .AddColumns(
                    new TableColumn("[grey]Class[/]"),
                    new TableColumn("[grey]Replays[/]").RightAligned(),
                    new TableColumn("[grey]Share[/]").RightAligned(),
                    new TableColumn("[grey]Distribution[/]"));

            foreach (KeyValuePair<ReplayDatasetClass, int> kv in summary.CountsByClass)
            {
                double share = summary.TotalWritten > 0 ? kv.Value * 100.0 / summary.TotalWritten : 0;
                string color = kv.Key == ReplayDatasetClass.Normal ? "springgreen2" : "indianred1";

                dist.AddRow(
                    $"[{color} bold]{kv.Key}[/]",
                    $"[white]{kv.Value:N0}[/]",
                    $"[grey]{share:F1}%[/]",
                    ConsoleTheme.RenderBar(kv.Value / (double)maxClass, 28, color));
            }

            AnsiConsole.Write(dist);
        }
    }

    static List<FileInfo> GatherFiles(string path)
    {
        DirectoryInfo dir = new(ConsolePrompts.CleanPath(path));
        return ReplayProcessor.EnumerateReplayFiles(dir).ToList();
    }
}
