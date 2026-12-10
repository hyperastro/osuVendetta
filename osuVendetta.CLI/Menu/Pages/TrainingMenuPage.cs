using osuVendetta.CLI.Services;
using osuVendetta.CLI.UI;
using osuVendetta.CLI.UI.Renderers;
using osuVendetta.Core.Configuration;
using osuVendetta.Core.IO.Dataset;
using osuVendetta.Core.Training;
using osuVendetta.VendettaNet;
using Spectre.Console;

namespace osuVendetta.CLI.Menu.Pages;

public sealed class TrainingMenuPage : MenuPage
{
    readonly IModelSession _session;

    public override string Title => "Training";

    public TrainingMenuPage(IModelSession session)
    {
        _session = session;
    }

    public override async Task<MenuPageResponse> DisplayAsync(CancellationToken cancellationToken = default)
    {
        CLIConfig config = BaseConfig.Load<CLIConfig>();
        ConsoleTheme.RenderPageHeader("Model Training", _session);

        DatasetArchive? archiveTrain = null;
        DatasetArchive? archiveTest = null;

        try
        {
            (DatasetArchive? resolvedTrain, MenuPageResponse? earlyNavigation) = ResolveTrainingArchive(config);
            if (earlyNavigation is not null)
                return earlyNavigation;

            if (resolvedTrain is null)
                return MenuPageResponse.PreviousPage();

            archiveTrain = resolvedTrain;

            (DatasetArchive? resolvedTest, bool cancelledTest) = ResolveOptionalTestArchive(config, archiveTrain);
            if (cancelledTest)
                return MenuPageResponse.PreviousPage();

            archiveTest = resolvedTest;

            ReplayDatasetProvider providerTrain;
            ReplayDatasetProvider providerTest;
            ReplayDatasetProvider? providerCal;
            int? runMaxEpochs = config.MaxEpochs is > 0 ? config.MaxEpochs : null;

            // Interactive pre-flight loop: user can review splits and limit max epochs / swap datasets before starting
            while (true)
            {
                (providerTrain, providerTest, providerCal, string valSourceDesc) = BuildProviders(archiveTrain, archiveTest, config);

                AnsiConsole.Clear();
                ConsoleTheme.RenderPageHeader("Model Training", _session);
                RenderPreFlightSummary(config, runMaxEpochs, archiveTrain.File, valSourceDesc, providerTrain, providerTest, providerCal);

                string maxEpochsChoice = runMaxEpochs is int limit
                    ? $"Limit max epochs [grey](currently {limit:N0})[/]"
                    : "Limit max epochs [grey](currently Infinite)[/]";

                string startChoice = AnsiConsole.Prompt(
                    new SelectionPrompt<string>()
                        .Title("[cyan1]Ready to train?[/]")
                        .AddChoices(
                            "Start training",
                            maxEpochsChoice,
                            "Change early stopping patience",
                            "Change training dataset",
                            "Change validation / test dataset",
                            "Cancel & return"));

                if (startChoice == "Start training")
                    break;

                if (startChoice == maxEpochsChoice)
                {
                    runMaxEpochs = PromptMaxEpochLimit(config, runMaxEpochs);
                    continue;
                }

                if (startChoice == "Change early stopping patience")
                {
                    PromptEarlyStoppingPatience(config, runMaxEpochs);
                    continue;
                }

                if (startChoice == "Change training dataset")
                {
                    DatasetArchive? replacement = PromptLoadArchive(
                        "Training dataset (.bin) path",
                        config,
                        saveDescription: "as default TrainingDataset",
                        applySave: (cfg, fullPath) => cfg.TrainingDataset = fullPath);

                    if (replacement is not null)
                    {
                        archiveTrain.Dispose();
                        archiveTrain = replacement;

                        if (archiveTest is not null &&
                            string.Equals(archiveTrain.File.FullName, archiveTest.File.FullName, StringComparison.OrdinalIgnoreCase))
                        {
                            AnsiConsole.MarkupLine("[gold1]Test dataset matches the new training archive — switching to a disjoint train/val split to prevent leakage.[/]");
                            archiveTest.Dispose();
                            archiveTest = null;
                        }
                    }

                    continue;
                }

                if (startChoice == "Change validation / test dataset")
                {
                    string valChoice = AnsiConsole.Prompt(
                        new SelectionPrompt<string>()
                            .Title("[cyan1]Select validation dataset source:[/]")
                            .AddChoices(
                                "Use a separate test dataset (.bin) file",
                                "Use disjoint split from training archive",
                                "Cancel"));

                    if (valChoice == "Use a separate test dataset (.bin) file")
                    {
                        DatasetArchive? replacementTest = PromptLoadArchive(
                            "Test dataset (.bin) path",
                            config,
                            saveDescription: "as default TestDataset",
                            applySave: (cfg, fullPath) => cfg.TestDataset = fullPath);

                        if (replacementTest is not null)
                        {
                            if (string.Equals(replacementTest.File.FullName, archiveTrain.File.FullName, StringComparison.OrdinalIgnoreCase))
                            {
                                AnsiConsole.MarkupLine("[gold1]That is the same file as the training archive — using a disjoint train/val split instead so validation replays never overlap.[/]");
                                replacementTest.Dispose();
                                archiveTest?.Dispose();
                                archiveTest = null;
                                ConsoleTheme.WaitForReturn("Press Enter to continue...");
                            }
                            else
                            {
                                archiveTest?.Dispose();
                                archiveTest = replacementTest;
                            }
                        }
                    }
                    else if (valChoice == "Use disjoint split from training archive")
                    {
                        archiveTest?.Dispose();
                        archiveTest = null;

                        if (!string.IsNullOrWhiteSpace(config.TestDataset))
                        {
                            ConsolePrompts.OfferSaveConfig(
                                config,
                                "clearing TestDataset (use disjoint split)",
                                cfg => cfg.TestDataset = string.Empty,
                                defaultValue: true);
                        }
                    }

                    continue;
                }

                return MenuPageResponse.PreviousPage();
            }

            AnsiConsole.Clear();

            TrainingProgressDisplay progressDisplay = new();
            VendettaNetTrainer trainer = new(
                _session.Model,
                providerTrain,
                providerTest,
                progressDisplay,
                earlyStoppingPatience: config.EarlyStoppingPatience,
                earlyStoppingMinDelta: config.EarlyStoppingMinDelta,
                calibrationDatasetProvider: providerCal);

            using CancellationTokenSource trainCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            using CancellationTokenSource displayCts = new();
            bool stoppedByUser = false;

            ConsoleCancelEventHandler cancelHandler = (_, e) =>
            {
                e.Cancel = true;
                stoppedByUser = true;
                progressDisplay.MarkStopRequested();
                trainCts.Cancel();
            };

            Console.CancelKeyPress += cancelHandler;

            try
            {
                Task trackerTask = progressDisplay.DisplayAsync(displayCts.Token);

                int epochsArg = runMaxEpochs ?? 0;
                await Task.Run(() => trainer.Train(epochsArg, trainCts.Token), CancellationToken.None);

                displayCts.Cancel();
                try { await trackerTask; } catch (OperationCanceledException) { }
            }
            finally
            {
                Console.CancelKeyPress -= cancelHandler;
                _session.RestoreConsoleTitle();
            }

            progressDisplay.RenderFinalSummary(stoppedByUser);

            string bestModelPath = trainer.BestCheckpointPath ?? Path.GetFullPath(DatasetTrainer.BestCheckpointFileName);
            if (progressDisplay.BestEpoch is not null && File.Exists(bestModelPath))
            {
                AnsiConsole.WriteLine();
                if (AnsiConsole.Confirm($"[cyan1]Load best checkpoint ([bold]{Markup.Escape(Path.GetFileName(bestModelPath))}[/], Epoch #{progressDisplay.BestEpoch.Epoch + 1}) into the active session?[/]", defaultValue: true))
                {
                    if (_session.TryLoadWeights(bestModelPath, out string? loadErr))
                    {
                        AnsiConsole.MarkupLine($"[springgreen2]Loaded {Markup.Escape(Path.GetFileName(bestModelPath))} into active session.[/]");

                        if (AnsiConsole.Confirm("[grey]Save as default ModelPath in CLIConfig?[/]", defaultValue: false))
                        {
                            config.ModelPath = bestModelPath;
                            BaseConfig.Save(config);
                            AnsiConsole.MarkupLine("[springgreen2]Saved ModelPath to CLIConfig.json.[/]");
                        }

                        if (trainer.CalibratedThresholdAtHalfPercentFpr is > 0f and <= 1f &&
                            (trainer.CalibratedRecallAtHalfPercentFpr > 0f || trainer.CalibratedRecallAt1PercentFpr > 0f))
                        {
                            float thr05 = Math.Clamp(trainer.CalibratedThresholdAtHalfPercentFpr, 0.01f, 0.9999f);
                            float thr10 = Math.Clamp(trainer.CalibratedThresholdAt1PercentFpr, 0.01f, 0.9999f);
                            float thr01 = Math.Clamp(trainer.CalibratedThresholdAt01PercentFpr, 0.01f, 0.9999f);

                            string opt05 = $"Use ≤ 0.5% FPR threshold ({thr05:F4}, Rec {trainer.CalibratedRecallAtHalfPercentFpr * 100f:F1}%) [Recommended]";
                            string opt01 = $"Use ≤ 0.1% FPR threshold ({thr01:F4}, Rec {trainer.CalibratedRecallAt01PercentFpr * 100f:F1}%)";
                            string opt10 = $"Use ≤ 1.0% FPR threshold ({thr10:F4}, Rec {trainer.CalibratedRecallAt1PercentFpr * 100f:F1}%)";
                            string optKeep = $"Keep current CLIConfig threshold ({config.ClassificationThreshold:F4})";

                            string thrChoice = AnsiConsole.Prompt(
                                new SelectionPrompt<string>()
                                    .Title("[cyan1]Apply calibrated low-FPR threshold to CLIConfig?[/]")
                                    .AddChoices(opt05, opt01, opt10, optKeep));

                            float? selectedThr = thrChoice == opt05 ? thr05
                                : thrChoice == opt01 ? thr01
                                : thrChoice == opt10 ? thr10
                                : null;

                            if (selectedThr is float chosen)
                            {
                                config.ClassificationThreshold = chosen;
                                if (config.SuspiciousThreshold > chosen)
                                    config.SuspiciousThreshold = MathF.Round(Math.Max(0.01f, chosen * 0.6f), 4);
                                BaseConfig.Save(config);
                                AnsiConsole.MarkupLine($"[springgreen2]Saved ClassificationThreshold = {chosen:F4} ({chosen * 100f:F2}%) to CLIConfig.json.[/]");
                            }
                        }
                    }
                    else if (!string.IsNullOrEmpty(loadErr))
                    {
                        AnsiConsole.MarkupLine($"[indianred1]{Markup.Escape(loadErr)}[/]");
                    }
                }
            }
        }
        finally
        {
            archiveTest?.Dispose();
            archiveTrain?.Dispose();
        }

        ConsoleTheme.WaitForReturn("Press Enter to return to Main Menu...");
        return MenuPageResponse.ToMainMenu();
    }

    static (DatasetArchive? Archive, MenuPageResponse? Navigation) ResolveTrainingArchive(CLIConfig config)
    {
        if (TryLoadArchive(config.TrainingDataset, out DatasetArchive? configuredArchive, out string? error))
            return (configuredArchive, null);

        string displayPath = ConsolePrompts.FormatSafeFullPath(config.TrainingDataset);

        Panel issuePanel = new Panel(new Markup(
            $"[indianred1]Configured training dataset could not be loaded:[/]\n" +
            $"  [grey]Path:[/]   {Markup.Escape(displayPath)}\n" +
            $"  [grey]Reason:[/] {Markup.Escape(error ?? "File not found or invalid archive.")}\n\n" +
            $"[grey]You can select another DatasetArchive v2 (.bin) file now or create a new one.[/]"))
            .Header("[indianred1 bold] Training Dataset Unavailable [/]")
            .Border(BoxBorder.Rounded)
            .BorderStyle(new Style(Color.IndianRed1));

        AnsiConsole.Write(issuePanel);
        AnsiConsole.WriteLine();

        while (true)
        {
            string choice = AnsiConsole.Prompt(
                new SelectionPrompt<string>()
                    .Title("[cyan1]How would you like to proceed?[/]")
                    .AddChoices(
                        "Enter training dataset (.bin) path",
                        "Create a new dataset now",
                        "Cancel & return"));

            if (choice == "Create a new dataset now")
                return (null, MenuPageResponse.NextPage<CreateDatasetPage>());

            if (choice == "Cancel & return")
                return (null, null);

            DatasetArchive? picked = PromptLoadArchive(
                "Training dataset (.bin) path",
                config,
                saveDescription: "as default TrainingDataset",
                applySave: (cfg, fullPath) => cfg.TrainingDataset = fullPath);

            if (picked is not null)
                return (picked, null);

            AnsiConsole.WriteLine();
        }
    }

    static (DatasetArchive? Archive, bool Cancelled) ResolveOptionalTestArchive(CLIConfig config, DatasetArchive archiveTrain)
    {
        if (string.IsNullOrWhiteSpace(config.TestDataset))
            return (null, false);

        if (ConsolePrompts.TryValidatePathSyntax(config.TestDataset, out _) &&
            string.Equals(Path.GetFullPath(config.TestDataset), archiveTrain.File.FullName, StringComparison.OrdinalIgnoreCase))
        {
            Panel sameFilePanel = new Panel(new Markup(
                $"[gold1]Configured TestDataset points to the same file as TrainingDataset:[/]\n" +
                $"  {Markup.Escape(archiveTrain.File.FullName)}\n\n" +
                $"[grey]Using a disjoint train/validation split instead so validation replays are never seen during training.[/]"))
                .Header("[gold1 bold] Prevented Train/Val Overlap [/]")
                .Border(BoxBorder.Rounded)
                .BorderStyle(new Style(Color.Gold1));

            AnsiConsole.Write(sameFilePanel);
            AnsiConsole.WriteLine();

            ConsolePrompts.OfferSaveConfig(
                config,
                "clearing duplicate TestDataset (use disjoint split)",
                cfg => cfg.TestDataset = string.Empty,
                defaultValue: true);

            return (null, false);
        }

        if (TryLoadArchive(config.TestDataset, out DatasetArchive? configuredTest, out string? error))
            return (configuredTest, false);

        string displayPath = ConsolePrompts.FormatSafeFullPath(config.TestDataset);

        Panel warningPanel = new Panel(new Markup(
            $"[gold1]Configured test dataset could not be loaded:[/]\n" +
            $"  [grey]Path:[/]   {Markup.Escape(displayPath)}\n" +
            $"  [grey]Reason:[/] {Markup.Escape(error ?? "File not found or invalid archive.")}\n\n" +
            $"[grey]Supply a valid test archive (.bin) or fall back to a grouped stratified split of the training dataset.[/]"))
            .Header("[gold1 bold] Test Dataset Unavailable [/]")
            .Border(BoxBorder.Rounded)
            .BorderStyle(new Style(Color.Gold1));

        AnsiConsole.Write(warningPanel);
        AnsiConsole.WriteLine();

        while (true)
        {
            string choice = AnsiConsole.Prompt(
                new SelectionPrompt<string>()
                    .Title("[cyan1]Validation dataset option:[/]")
                    .AddChoices(
                        "Enter test dataset (.bin) path",
                        "Use grouped stratified split instead",
                        "Cancel & return"));

            if (choice == "Cancel & return")
                return (null, true);

            if (choice == "Use grouped stratified split instead")
            {
                ConsolePrompts.OfferSaveConfig(
                    config,
                    "clearing invalid TestDataset (use grouped split)",
                    cfg => cfg.TestDataset = string.Empty,
                    defaultValue: true);

                return (null, false);
            }

            DatasetArchive? picked = PromptLoadArchive(
                "Test dataset (.bin) path",
                config,
                saveDescription: "as default TestDataset",
                applySave: (cfg, fullPath) => cfg.TestDataset = fullPath);

            if (picked is not null)
                return (picked, false);

            AnsiConsole.WriteLine();
        }
    }

    static DatasetArchive? PromptLoadArchive(
        string promptLabel,
        CLIConfig config,
        string saveDescription,
        Action<CLIConfig, string> applySave)
    {
        while (true)
        {
            string? path = ConsolePrompts.PromptDatasetArchivePath(promptLabel, allowEmptyToCancel: true);
            if (path is null)
                return null;

            if (TryLoadArchive(path, out DatasetArchive? archive, out string? error) && archive is not null)
            {
                ConsolePrompts.OfferSaveConfig(
                    config,
                    saveDescription,
                    cfg => applySave(cfg, archive.File.FullName),
                    defaultValue: true);

                return archive;
            }

            AnsiConsole.MarkupLine($"[indianred1]Failed to open dataset archive:[/] {Markup.Escape(error ?? "Unknown error.")}");
            AnsiConsole.MarkupLine("[grey]Please enter another path or leave blank to cancel.[/]");
            AnsiConsole.WriteLine();
        }
    }

    static bool TryLoadArchive(string? path, out DatasetArchive? archive, out string? errorMessage)
    {
        archive = null;

        if (!DatasetArchive.TryValidate(path, out errorMessage, out _))
            return false;

        try
        {
            archive = DatasetArchive.Load(new FileInfo(path!));
            errorMessage = null;
            return true;
        }
        catch (Exception ex)
        {
            errorMessage = ex.Message;
            return false;
        }
    }

    static (ReplayDatasetProvider Train, ReplayDatasetProvider Val, ReplayDatasetProvider? Cal, string ValSource) BuildProviders(
        DatasetArchive archiveTrain,
        DatasetArchive? archiveTest,
        CLIConfig config)
    {
        if (archiveTest is not null)
        {
            ReplayDatasetProvider providerTrain;
            if (config.MaxTrainingReplays > 0 && config.MaxTrainingReplays < archiveTrain.Count)
            {
                (int[] subsetTrain, _) = archiveTrain.CreateGroupedSplit(
                    validationFraction: 0.01f,
                    maxTotalReplays: config.MaxTrainingReplays);
                providerTrain = new ReplayDatasetProvider(archiveTrain, shuffle: true, subsetTrain);
            }
            else
            {
                providerTrain = new ReplayDatasetProvider(archiveTrain, shuffle: true);
            }

            ReplayDatasetProvider providerTest = new(archiveTest, shuffle: false);
            return (providerTrain, providerTest, null, archiveTest.File.FullName);
        }

        int effectiveTotal = config.MaxTrainingReplays > 0
            ? Math.Min(archiveTrain.Count, config.MaxTrainingReplays)
            : archiveTrain.Count;

        // When enough replays exist, carve an untouched player-grouped calibration holdout
        // so Platt scaling & low-FPR thresholds are never fit on the early-stopping validation split
        float calFraction = effectiveTotal >= 2000
            ? Math.Clamp(config.ValidationSplitFraction * 0.5f, 0.05f, 0.10f)
            : 0f;

        (int[] trainIdx, int[] valIdx, int[] calIdx) = archiveTrain.CreateGroupedThreeWaySplit(
            validationFraction: config.ValidationSplitFraction,
            calibrationFraction: calFraction,
            maxTotalReplays: config.MaxTrainingReplays);

        ReplayDatasetProvider splitTrain = new(archiveTrain, shuffle: true, trainIdx);
        ReplayDatasetProvider splitVal = new(archiveTrain, shuffle: false, valIdx);
        ReplayDatasetProvider? splitCal = calIdx.Length >= 8
            ? new ReplayDatasetProvider(archiveTrain, shuffle: false, calIdx)
            : null;

        string desc = splitCal is not null
            ? $"Disjoint 3-way player-grouped split ({config.ValidationSplitFraction * 100f:F0}% val + {calFraction * 100f:F0}% untouched cal, 0 overlap)"
            : $"Disjoint player-grouped split ({config.ValidationSplitFraction * 100f:F0}% held out, 0 overlap)";

        return (splitTrain, splitVal, splitCal, desc);
    }

    static int? PromptMaxEpochLimit(CLIConfig config, int? currentLimit)
    {
        string raw = AnsiConsole.Prompt(
            new TextPrompt<string>("[cyan1]Max epoch limit[/] [grey](enter 0 or leave blank for Infinite)[/]:")
                .AllowEmpty()
                .DefaultValue(currentLimit?.ToString() ?? string.Empty)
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
        int? newLimit = string.IsNullOrEmpty(cleaned) ||
                        cleaned.Equals("inf", StringComparison.OrdinalIgnoreCase) ||
                        cleaned.Equals("infinite", StringComparison.OrdinalIgnoreCase) ||
                        (int.TryParse(cleaned, out int n) && n <= 0)
            ? null
            : int.Parse(cleaned);

        if (newLimit is null && config.EarlyStoppingPatience <= 0)
            config.EarlyStoppingPatience = 12;

        ConsolePrompts.OfferSaveConfig(
            config,
            newLimit is int lim ? $"MaxEpochs = {lim}" : "MaxEpochs = Infinite",
            cfg =>
            {
                cfg.MaxEpochs = newLimit;
                if (newLimit is null && cfg.EarlyStoppingPatience <= 0)
                    cfg.EarlyStoppingPatience = 12;
            },
            defaultValue: false);

        return newLimit;
    }

    static void PromptEarlyStoppingPatience(CLIConfig config, int? currentMaxEpochs)
    {
        int minPatience = currentMaxEpochs is null ? 1 : 0;
        int defaultPatience = currentMaxEpochs is null && config.EarlyStoppingPatience <= 0 ? 12 : config.EarlyStoppingPatience;
        string patiencePrompt = currentMaxEpochs is null
            ? "[cyan1]Early stopping patience in epochs (1–100):[/]"
            : "[cyan1]Early stopping patience in epochs (0 = off, 1–100):[/]";

        int patience = AnsiConsole.Prompt(
            new TextPrompt<int>(patiencePrompt)
                .DefaultValue(defaultPatience)
                .Validate(v => v >= minPatience && v <= 100
                    ? ValidationResult.Success()
                    : ValidationResult.Error($"[indianred1]Enter an integer between {minPatience} and 100.[/]")));

        config.EarlyStoppingPatience = patience;

        ConsolePrompts.OfferSaveConfig(
            config,
            patience > 0 ? $"EarlyStoppingPatience = {patience}" : "disabling early stopping",
            cfg => cfg.EarlyStoppingPatience = patience,
            defaultValue: true);
    }

    void RenderPreFlightSummary(
        CLIConfig config,
        int? runMaxEpochs,
        FileInfo trainFile,
        string valSourceDesc,
        ReplayDatasetProvider trainProvider,
        ReplayDatasetProvider valProvider,
        ReplayDatasetProvider? calProvider)
    {
        (int trainN, int trainC) = CountClasses(trainProvider);
        (int valN, int valC) = CountClasses(valProvider);

        Table table = new Table()
            .Border(TableBorder.Rounded)
            .BorderStyle(new Style(Color.Grey35))
            .Title("[bold cyan1]Training Run Configuration[/]")
            .AddColumns("[grey]Setting[/]", "[grey]Value[/]");

        table.AddRow("Training Archive", $"[white]{Markup.Escape(trainFile.FullName)}[/]");
        table.AddRow("Validation Source", $"[white]{Markup.Escape(valSourceDesc)}[/]");
        table.AddRow(
            "Train Split",
            $"[white bold]{trainN + trainC:N0}[/] replays  ([springgreen2]{trainN:N0} Normal[/] / [indianred1]{trainC:N0} Cheat[/])");
        table.AddRow(
            "Validation Split",
            $"[white bold]{valN + valC:N0}[/] replays  ([springgreen2]{valN:N0} Normal[/] / [indianred1]{valC:N0} Cheat[/])");
        if (calProvider is not null)
        {
            (int calN, int calC) = CountClasses(calProvider);
            table.AddRow(
                "Calibration Holdout",
                $"[white bold]{calN + calC:N0}[/] replays  ([springgreen2]{calN:N0} Normal[/] / [indianred1]{calC:N0} Cheat[/]) [grey](untouched by early stopping)[/]");
        }
        int effectivePatience = config.EarlyStoppingPatience > 0
            ? config.EarlyStoppingPatience
            : (runMaxEpochs is null ? 12 : 0);

        string epochsDisplay = runMaxEpochs is int limit
            ? $"[cyan1 bold]{limit:N0}[/] [grey](capped)[/]"
            : "[cyan1 bold]Infinite (∞)[/] [grey](trains until early stopping)[/]";

        string earlyStopDisplay = effectivePatience > 0
            ? $"[springgreen2]Enabled[/] [grey](stop after {effectivePatience} epochs without PR-AUC/FPR gain ≥ {config.EarlyStoppingMinDelta:0.####})[/]"
            : "[grey]Disabled[/]";

        table.AddRow("Max Epochs", epochsDisplay);
        table.AddRow("Early Stopping", earlyStopDisplay);
        int microBatch = _session.Model.Config.TrainBatchSize;
        int gradAccum = Math.Max(1, _session.Model.Config.GradAccumSteps);
        string batchDisplay = gradAccum > 1
            ? $"[white]{microBatch * gradAccum}[/] eff. ([grey]{microBatch}×{gradAccum}[/])"
            : $"[white]{microBatch}[/]";

        table.AddRow(
            "Batch / Windows",
            $"{batchDisplay} replays/step  [grey]|[/]  max [white]{_session.Model.Config.MaxWindowsPerReplayTrain}[/] windows/replay");
        table.AddRow("Best Checkpoint", $"[springgreen2]{Markup.Escape(Path.GetFullPath(DatasetTrainer.BestCheckpointFileName))}[/] [grey](saved on Epoch 1, overwritten only on improvement)[/]");

        AnsiConsole.Write(table);
        AnsiConsole.WriteLine();
    }

    static (int Normal, int Cheat) CountClasses(IReplayDatasetProvider provider)
    {
        int normal = 0;
        int cheat = 0;

        for (int i = 0; i < provider.TotalReplays; i++)
        {
            DatasetEntryMetadata meta = provider.GetReplayMetadata(i);
            if (meta.FrameCount == 0)
                continue;

            if (meta.Class == ReplayDatasetClass.Normal)
                normal++;
            else
                cheat++;
        }

        return (normal, cheat);
    }
}
