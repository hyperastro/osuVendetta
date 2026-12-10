using osuVendetta.CLI.Services;
using osuVendetta.CLI.UI;
using osuVendetta.Core.Configuration;
using osuVendetta.Core.IO.Dataset;
using Spectre.Console;

namespace osuVendetta.CLI.Menu.Pages;

public sealed class SettingsMenuPage : MenuPage
{
    readonly IModelSession _session;

    public override string Title => "Settings";

    public SettingsMenuPage(IModelSession session)
    {
        _session = session;
    }

    public override Task<MenuPageResponse> DisplayAsync(CancellationToken cancellationToken = default)
    {
        CLIConfig config = BaseConfig.Load<CLIConfig>();
        string? statusBanner = null;

        while (true)
        {
            AnsiConsole.Clear();
            ConsoleTheme.RenderPageHeader("Settings & Configuration", _session, $"Config root: {Path.Combine(BaseConfig.BasePath, BaseConfig.ConfigDirectory)}");

            RenderConfigTable(config);

            if (!string.IsNullOrWhiteSpace(statusBanner))
            {
                AnsiConsole.WriteLine();
                AnsiConsole.MarkupLine(statusBanner);
                statusBanner = null;
            }

            AnsiConsole.WriteLine();
            string choice = AnsiConsole.Prompt(
                new SelectionPrompt<string>()
                    .Title("[cyan1]Select a setting to edit:[/]")
                    .AddChoices(
                        "Model Weights Path (and reload)",
                        "Training Dataset Path",
                        "Test Dataset Path (optional)",
                        "Max Epochs (default Infinite)",
                        "Early Stopping Patience (0 = off)",
                        "Validation Split Fraction",
                        "Max Training Replays (0 = all)",
                        "Benchmark Normal Directory",
                        "Benchmark Relax Directory",
                        "Classification & Suspicious Thresholds",
                        "Reload Model Weights Now",
                        "Back to Main Menu"));

            switch (choice)
            {
                case "Model Weights Path (and reload)":
                {
                    statusBanner = PromptUpdateModelWeightsPath(config);
                    break;
                }

                case "Training Dataset Path":
                {
                    string? path = ConsolePrompts.PromptDatasetArchivePath(
                        "Training dataset (.bin) path",
                        defaultValue: config.TrainingDataset,
                        allowEmptyToCancel: true);

                    if (path is not null)
                    {
                        config.TrainingDataset = Path.GetFullPath(path);
                        BaseConfig.Save(config);
                        statusBanner = $"[springgreen2]Updated TrainingDataset:[/] {Markup.Escape(config.TrainingDataset)}";
                    }
                    break;
                }

                case "Test Dataset Path (optional)":
                {
                    string raw = AnsiConsole.Prompt(
                        new TextPrompt<string>("[cyan1]Test dataset (.bin) path[/] [grey](enter '-' to clear, leave blank to cancel)[/]:")
                            .AllowEmpty()
                            .Validate(input =>
                            {
                                string cleaned = ConsolePrompts.CleanPath(input);
                                if (string.IsNullOrWhiteSpace(cleaned) || cleaned == "-")
                                    return ValidationResult.Success();

                                return DatasetArchive.TryValidate(cleaned, out string? error, out _)
                                    ? ValidationResult.Success()
                                    : ValidationResult.Error($"[indianred1]{Markup.Escape(error ?? "Invalid DatasetArchive v2 file.")}[/]");
                            }));

                    string cleaned = ConsolePrompts.CleanPath(raw);
                    if (cleaned == "-")
                    {
                        config.TestDataset = string.Empty;
                        BaseConfig.Save(config);
                        statusBanner = "[springgreen2]Cleared TestDataset (will use grouped stratified split).[/]";
                    }
                    else if (!string.IsNullOrWhiteSpace(cleaned))
                    {
                        config.TestDataset = Path.GetFullPath(cleaned);
                        BaseConfig.Save(config);
                        statusBanner = $"[springgreen2]Updated TestDataset:[/] {Markup.Escape(config.TestDataset)}";
                    }
                    break;
                }

                case "Max Epochs (default Infinite)":
                {
                    string raw = AnsiConsole.Prompt(
                        new TextPrompt<string>("[cyan1]Max epochs[/] [grey](enter 0 or leave blank for Infinite)[/]:")
                            .AllowEmpty()
                            .DefaultValue(config.MaxEpochs is > 0 ? config.MaxEpochs.Value.ToString() : string.Empty)
                            .Validate(input =>
                            {
                                string trimmed = input.Trim();
                                if (string.IsNullOrEmpty(trimmed) ||
                                    trimmed.Equals("inf", StringComparison.OrdinalIgnoreCase) ||
                                    trimmed.Equals("infinite", StringComparison.OrdinalIgnoreCase))
                                    return ValidationResult.Success();

                                return int.TryParse(trimmed, out int parsed) && parsed >= 0
                                    ? ValidationResult.Success()
                                    : ValidationResult.Error("[indianred1]Enter 0 / blank for Infinite, or a positive integer.[/]");
                            }));

                    string cleaned = raw.Trim();
                    int? newMax = string.IsNullOrEmpty(cleaned) ||
                                  cleaned.Equals("inf", StringComparison.OrdinalIgnoreCase) ||
                                  cleaned.Equals("infinite", StringComparison.OrdinalIgnoreCase) ||
                                  (int.TryParse(cleaned, out int n) && n <= 0)
                        ? null
                        : int.Parse(cleaned);

                    config.MaxEpochs = newMax;
                    if (newMax is null && config.EarlyStoppingPatience <= 0)
                        config.EarlyStoppingPatience = 12;

                    BaseConfig.Save(config);
                    statusBanner = newMax is null
                        ? $"[springgreen2]Updated MaxEpochs to Infinite (stops after {config.EarlyStoppingPatience} stale epochs).[/]"
                        : $"[springgreen2]Updated MaxEpochs limit to {newMax.Value:N0}.[/]";
                    break;
                }

                case "Early Stopping Patience (0 = off)":
                {
                    int minPatience = config.MaxEpochs is null or <= 0 ? 1 : 0;
                    int patience = AnsiConsole.Prompt(
                        new TextPrompt<int>($"[cyan1]Early stopping patience ({minPatience}–100, 0 = off):[/]")
                            .DefaultValue(Math.Max(minPatience, config.EarlyStoppingPatience))
                            .Validate(v => v >= minPatience && v <= 100
                                ? ValidationResult.Success()
                                : ValidationResult.Error($"[indianred1]Enter an integer between {minPatience} and 100.[/]")));

                    config.EarlyStoppingPatience = patience;
                    BaseConfig.Save(config);
                    statusBanner = patience > 0
                        ? $"[springgreen2]Updated EarlyStoppingPatience to {patience} epochs.[/]"
                        : "[springgreen2]Disabled early stopping.[/]";
                    break;
                }

                case "Validation Split Fraction":
                {
                    float split = AnsiConsole.Prompt(
                        new TextPrompt<float>("[cyan1]Validation split fraction (0.05 – 0.50):[/]")
                            .DefaultValue(config.ValidationSplitFraction)
                            .Validate(v => v is >= 0.05f and <= 0.50f
                                ? ValidationResult.Success()
                                : ValidationResult.Error("[indianred1]Enter a value between 0.05 and 0.50.[/]")));

                    config.ValidationSplitFraction = split;
                    BaseConfig.Save(config);
                    statusBanner = $"[springgreen2]Updated ValidationSplitFraction to {split:F2}.[/]";
                    break;
                }

                case "Max Training Replays (0 = all)":
                {
                    int maxReplays = AnsiConsole.Prompt(
                        new TextPrompt<int>("[cyan1]Max training replays (0 = unlimited):[/]")
                            .DefaultValue(config.MaxTrainingReplays)
                            .Validate(v => v >= 0
                                ? ValidationResult.Success()
                                : ValidationResult.Error("[indianred1]Enter 0 or a positive integer.[/]")));

                    config.MaxTrainingReplays = maxReplays;
                    BaseConfig.Save(config);
                    statusBanner = $"[springgreen2]Updated MaxTrainingReplays to {maxReplays}.[/]";
                    break;
                }

                case "Benchmark Normal Directory":
                {
                    string? path = ConsolePrompts.PromptReplayDirectoryPath(
                        "Benchmark Normal (.osr / .txt) folder",
                        requireReplayFiles: true,
                        defaultValue: config.ModelBenchmarkNormalDatasetDirectory,
                        allowEmptyToCancel: true);

                    if (path is not null)
                    {
                        config.ModelBenchmarkNormalDatasetDirectory = Path.GetFullPath(path);
                        BaseConfig.Save(config);
                        statusBanner = $"[springgreen2]Updated Benchmark Normal directory:[/] {Markup.Escape(config.ModelBenchmarkNormalDatasetDirectory)}";
                    }
                    break;
                }

                case "Benchmark Relax Directory":
                {
                    string? path = ConsolePrompts.PromptReplayDirectoryPath(
                        "Benchmark Relax / Cheat (.osr / .txt) folder",
                        requireReplayFiles: true,
                        defaultValue: config.ModelBenchmarkRelaxDatasetDirectory,
                        allowEmptyToCancel: true);

                    if (path is not null)
                    {
                        config.ModelBenchmarkRelaxDatasetDirectory = Path.GetFullPath(path);
                        BaseConfig.Save(config);
                        statusBanner = $"[springgreen2]Updated Benchmark Relax directory:[/] {Markup.Escape(config.ModelBenchmarkRelaxDatasetDirectory)}";
                    }
                    break;
                }

                case "Classification & Suspicious Thresholds":
                {
                    float cheatThr = AnsiConsole.Prompt(
                        new TextPrompt<float>("[cyan1]Cheat classification threshold (0.05 – 0.9999):[/]")
                            .DefaultValue(config.ClassificationThreshold)
                            .Validate(v => v is >= 0.05f and <= 0.9999f
                                ? ValidationResult.Success()
                                : ValidationResult.Error("[indianred1]Enter a value between 0.05 and 0.9999.[/]")));

                    float suspThr = AnsiConsole.Prompt(
                        new TextPrompt<float>($"[cyan1]Suspicious warning threshold (0.01 – {cheatThr:F4}):[/]")
                            .DefaultValue(Math.Min(config.SuspiciousThreshold, cheatThr))
                            .Validate(v => v >= 0.01f && v <= cheatThr
                                ? ValidationResult.Success()
                                : ValidationResult.Error($"[indianred1]Enter a value between 0.01 and {cheatThr:F4}.[/]")));

                    config.ClassificationThreshold = cheatThr;
                    config.SuspiciousThreshold = suspThr;
                    BaseConfig.Save(config);
                    statusBanner = $"[springgreen2]Updated thresholds: Suspicious ≥ {suspThr * 100f:F2}%, Cheat ≥ {cheatThr * 100f:F2}%.[/]";
                    break;
                }

                case "Reload Model Weights Now":
                {
                    if (_session.ReloadConfiguredWeights(out string? err))
                    {
                        statusBanner = "[springgreen2]Model weights reloaded successfully.[/]";
                    }
                    else
                    {
                        AnsiConsole.MarkupLine($"[gold1]{Markup.Escape(err ?? "No ModelPath configured.")}[/]");
                        if (AnsiConsole.Confirm("[cyan1]Would you like to choose a model weights (.bin) path now?[/]", defaultValue: true))
                        {
                            statusBanner = ConsolePrompts.PromptAndLoadWeights(_session, config, offerSaveToConfig: true)
                                ? $"[springgreen2]Loaded model weights:[/] {Markup.Escape(_session.LoadedModelPath ?? string.Empty)}"
                                : "[grey]Cancelled weight selection.[/]";
                        }
                        else
                        {
                            statusBanner = $"[gold1]{Markup.Escape(err ?? "No ModelPath configured.")}[/]";
                        }
                    }
                    break;
                }

                default:
                    return Task.FromResult(MenuPageResponse.PreviousPage());
            }
        }
    }

    string? PromptUpdateModelWeightsPath(CLIConfig config)
    {
        while (true)
        {
            string raw = AnsiConsole.Prompt(
                new TextPrompt<string>("[cyan1]Model checkpoint (.bin) path[/] [grey](enter '-' to clear, leave blank to cancel)[/]:")
                    .AllowEmpty()
                    .Validate(input =>
                    {
                        string cleaned = ConsolePrompts.CleanPath(input);
                        if (string.IsNullOrWhiteSpace(cleaned) || cleaned == "-")
                            return ValidationResult.Success();

                        if (!ConsolePrompts.TryValidatePathSyntax(cleaned, out string? syntaxErr))
                            return ValidationResult.Error($"[indianred1]Invalid path:[/] {Markup.Escape(syntaxErr!)}");

                        if (!File.Exists(cleaned))
                            return ValidationResult.Error($"[indianred1]File not found:[/] {Markup.Escape(cleaned)}");

                        return ValidationResult.Success();
                    }));

            string cleaned = ConsolePrompts.CleanPath(raw);
            if (string.IsNullOrWhiteSpace(cleaned))
                return null;

            if (cleaned == "-")
            {
                config.ModelPath = string.Empty;
                BaseConfig.Save(config);
                _session.ReloadConfiguredWeights(out _);
                return "[springgreen2]Cleared ModelPath.[/]";
            }

            if (_session.TryLoadWeights(cleaned, out string? err))
            {
                string fullPath = Path.GetFullPath(cleaned);
                config.ModelPath = fullPath;
                BaseConfig.Save(config);
                return $"[springgreen2]Saved & loaded weights:[/] {Markup.Escape(fullPath)}";
            }

            AnsiConsole.MarkupLine($"[indianred1]Failed to load weights:[/] {Markup.Escape(err ?? "Invalid checkpoint file.")}");
            AnsiConsole.MarkupLine("[grey]Please choose another weights file or leave blank to cancel.[/]");
            AnsiConsole.WriteLine();
        }
    }

    void RenderConfigTable(CLIConfig config)
    {
        Table table = new Table()
            .Border(TableBorder.Rounded)
            .BorderStyle(new Style(Color.Grey35))
            .Title("[bold]Current CLIConfig[/]")
            .AddColumns("[grey]Setting[/]", "[grey]Value[/]", "[grey]Status[/]");

        table.AddRow("ModelPath", FormatPathCell(config.ModelPath), WeightsStatus(config.ModelPath));
        table.AddRow("TrainingDataset", FormatPathCell(config.TrainingDataset), DatasetStatus(config.TrainingDataset));
        table.AddRow("TestDataset", FormatPathCell(config.TestDataset, "(grouped split)"), string.IsNullOrWhiteSpace(config.TestDataset) ? "[grey]Auto split[/]" : DatasetStatus(config.TestDataset));
        table.AddRow("Max Epochs", config.MaxEpochs is > 0 ? $"[white]{config.MaxEpochs.Value:N0}[/]" : "[cyan1]Infinite (∞)[/]", "[grey]-[/]");
        table.AddRow("Early Stopping Patience", config.EarlyStoppingPatience > 0 ? $"[springgreen2]{config.EarlyStoppingPatience} epochs[/]" : "[grey]Off (0)[/]", "[grey]-[/]");
        table.AddRow("ValidationSplitFraction", $"[white]{config.ValidationSplitFraction * 100f:F0}%[/]", "[grey]-[/]");
        table.AddRow("MaxTrainingReplays", config.MaxTrainingReplays > 0 ? $"[white]{config.MaxTrainingReplays:N0}[/]" : "[grey]Unlimited (0)[/]", "[grey]-[/]");
        table.AddRow("Benchmark Normal Dir", FormatPathCell(config.ModelBenchmarkNormalDatasetDirectory), DirStatus(config.ModelBenchmarkNormalDatasetDirectory));
        table.AddRow("Benchmark Relax Dir", FormatPathCell(config.ModelBenchmarkRelaxDatasetDirectory), DirStatus(config.ModelBenchmarkRelaxDatasetDirectory));
        table.AddRow("Thresholds (Susp / Cheat)", $"[gold1]{config.SuspiciousThreshold * 100f:F2}%[/] [grey]/[/] [indianred1]{config.ClassificationThreshold * 100f:F2}%[/]", "[grey]-[/]");

        AnsiConsole.Write(table);
    }

    static string FormatPathCell(string? path, string emptyText = "(not set)")
    {
        return string.IsNullOrWhiteSpace(path)
            ? $"[grey]{emptyText}[/]"
            : $"[white]{Markup.Escape(path)}[/]";
    }

    string WeightsStatus(string? path)
    {
        if (string.IsNullOrWhiteSpace(path))
            return "[grey]Unset[/]";

        if (!ConsolePrompts.TryValidatePathSyntax(path, out _))
            return "[indianred1]Invalid path[/]";

        if (!File.Exists(path))
            return "[indianred1]Missing[/]";

        if (_session.HasLoadedWeights &&
            string.Equals(Path.GetFullPath(path), _session.LoadedModelPath, StringComparison.OrdinalIgnoreCase))
        {
            return "[springgreen2]Loaded[/]";
        }

        return string.IsNullOrEmpty(_session.LastLoadError)
            ? "[gold1]Found[/]"
            : "[indianred1]Load failed[/]";
    }

    static string DatasetStatus(string? path)
    {
        if (string.IsNullOrWhiteSpace(path))
            return "[grey]Unset[/]";

        if (!ConsolePrompts.TryValidatePathSyntax(path, out _))
            return "[indianred1]Invalid path[/]";

        if (!File.Exists(path))
            return "[indianred1]Missing[/]";

        return DatasetArchive.TryValidate(path, out _, out int count)
            ? $"[springgreen2]Valid ({count:N0})[/]"
            : "[indianred1]Invalid archive[/]";
    }

    static string DirStatus(string? path)
    {
        if (string.IsNullOrWhiteSpace(path))
            return "[grey]Unset[/]";

        if (!ConsolePrompts.TryValidatePathSyntax(path, out _))
            return "[indianred1]Invalid path[/]";

        if (!Directory.Exists(path))
            return "[indianred1]Missing[/]";

        return ConsolePrompts.ContainsReplayFiles(path)
            ? "[springgreen2]Found[/]"
            : "[gold1]No replay files[/]";
    }
}
