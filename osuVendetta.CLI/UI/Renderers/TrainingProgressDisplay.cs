using osuVendetta.Core.Training;
using Spectre.Console;
using Spectre.Console.Rendering;

namespace osuVendetta.CLI.UI.Renderers;

/// <summary>
/// Thread-safe, live Spectre.Console training dashboard implementing <see cref="ITrainingTracker"/>.
/// Renders run configuration, active phase progress & ETA, latest epoch metrics with deltas,
/// confusion matrix, best checkpoint status, and rolling epoch history.
/// </summary>
public sealed class TrainingProgressDisplay : ITrainingTracker
{
    readonly object _sync = new();
    readonly List<EpochStats> _epochStats = [];
    readonly DateTime _runStartedUtc = DateTime.UtcNow;

    TrainingRunMetadata? _runMetadata;
    TrainingStepUpdate? _lastStep;
    EpochStats? _bestEpoch;
    string _footer = string.Empty;
    bool _stopRequested;
    string? _earlyStopReason;
    CalibrationSummary? _calibration;

    public EpochStats? LastEpoch
    {
        get { lock (_sync) return _epochStats.Count > 0 ? _epochStats[^1] : null; }
    }

    public int CurrentEpoch
    {
        get { lock (_sync) return _epochStats.Count; }
    }

    public int CurrentProgress { get; private set; }
    public int MaxProgress { get; private set; } = 1;
    public TrainingState TrainingState { get; private set; }

    public IReadOnlyList<EpochStats> PreviousEpochs
    {
        get { lock (_sync) return _epochStats.ToArray(); }
    }

    public EpochStats? BestEpoch
    {
        get { lock (_sync) return _bestEpoch; }
    }

    public EpochStats this[int epochIndex]
    {
        get { lock (_sync) return _epochStats[epochIndex]; }
    }

    public void MarkStopRequested()
    {
        lock (_sync)
            _stopRequested = true;
    }

    public void MarkStoppedEarly(string reason)
    {
        lock (_sync)
            _earlyStopReason = reason;
    }

    public void SetCalibrationResult(
        float temperature,
        float thresholdAt1PercentFpr,
        float recallAt1PercentFpr,
        float thresholdAtHalfPercentFpr,
        float recallAtHalfPercentFpr,
        float thresholdAt01PercentFpr = 1.0f,
        float recallAt01PercentFpr = 0f,
        float logitBias = 0f,
        bool isHeldOutCalibration = false)
    {
        lock (_sync)
            _calibration = new CalibrationSummary(
                temperature,
                logitBias,
                isHeldOutCalibration,
                thresholdAt1PercentFpr,
                recallAt1PercentFpr,
                thresholdAtHalfPercentFpr,
                recallAtHalfPercentFpr,
                thresholdAt01PercentFpr,
                recallAt01PercentFpr);
    }

    public void SetRunMetadata(TrainingRunMetadata metadata)
    {
        lock (_sync)
            _runMetadata = metadata;
    }

    public void ReportStep(TrainingStepUpdate update)
    {
        lock (_sync)
        {
            _lastStep = update;
            TrainingState = update.Phase;
            CurrentProgress = update.CurrentItem;
            MaxProgress = Math.Max(1, update.TotalItems);
        }
    }

    public void SetFooter(string footer)
    {
        lock (_sync)
            _footer = footer;
    }

    public void SetTrainingState(TrainingState state)
    {
        lock (_sync)
            TrainingState = state;
    }

    public void IncrementProgress() => SetProgress(CurrentProgress + 1);
    public void ResetProgress() => SetProgress(0);
    public void SetProgress(int current) => SetProgress(current, MaxProgress);

    public void SetProgress(int current, int max)
    {
        lock (_sync)
        {
            CurrentProgress = current;
            MaxProgress = Math.Max(1, max);
        }
    }

    public void SubmitEpoch(EpochStats stats)
    {
        lock (_sync)
        {
            _epochStats.Add(stats);
            if (_bestEpoch is null || stats.IsBest)
                _bestEpoch = stats;
        }
    }

    public async Task DisplayAsync(CancellationToken cancellationToken)
    {
        LiveDisplay display = AnsiConsole.Live(BuildDashboardRenderable())
            .AutoClear(false)
            .Overflow(VerticalOverflow.Ellipsis);

        await display.StartAsync(async ctx =>
        {
            while (!cancellationToken.IsCancellationRequested)
            {
                ctx.UpdateTarget(BuildDashboardRenderable());
                ctx.Refresh();

                try
                {
                    await Task.Delay(100, cancellationToken);
                }
                catch (OperationCanceledException)
                {
                    break;
                }
            }

            // Final refresh so the user sees the completed state before live mode closes
            ctx.UpdateTarget(BuildDashboardRenderable());
            ctx.Refresh();
        });
    }

    public void RenderFinalSummary(bool wasCancelled)
    {
        Snapshot snap = CaptureSnapshot();
        TimeSpan totalElapsed = DateTime.UtcNow - _runStartedUtc;

        AnsiConsole.Clear();

        string statusBadge = wasCancelled
            ? "[black on gold1 bold] STOPPED BY USER [/]"
            : !string.IsNullOrEmpty(snap.EarlyStopReason)
                ? "[black on cyan1 bold] AUTO-STOPPED (CONVERGED) [/]"
                : "[black on springgreen2 bold] TRAINING COMPLETE [/]";

        Rule rule = new Rule($"[bold cyan1]osu!Vendetta[/] [grey]•[/] [bold white]Training Summary[/]  {statusBadge}")
        {
            Justification = Justify.Left,
            Style = new Style(Color.Grey35)
        };
        AnsiConsole.Write(rule);
        AnsiConsole.WriteLine();

        if (!string.IsNullOrEmpty(snap.EarlyStopReason))
        {
            AnsiConsole.MarkupLine($"[cyan1]Early stopping:[/] [white]{Markup.Escape(snap.EarlyStopReason)}[/]");
            AnsiConsole.WriteLine();
        }

        Table summary = new Table()
            .Border(TableBorder.Rounded)
            .BorderStyle(new Style(Color.Grey35))
            .AddColumns(
                new TableColumn("[grey]Epochs Completed[/]").RightAligned(),
                new TableColumn("[grey]Total Duration[/]").RightAligned(),
                new TableColumn("[grey]Best Epoch[/]").RightAligned(),
                new TableColumn("[grey]Best PR-AUC[/]").RightAligned(),
                new TableColumn("[grey]Best ROC-AUC[/]").RightAligned(),
                new TableColumn("[grey]Best Rec@1%FPR[/]").RightAligned(),
                new TableColumn("[grey]Best Val Loss[/]").RightAligned());

        int targetEpochs = snap.Metadata?.TotalEpochs ?? 0;
        EpochStats? best = snap.BestEpoch;
        string epochsCompletedCell = targetEpochs > 0
            ? $"[white bold]{snap.Epochs.Count} / {targetEpochs}[/]"
            : $"[white bold]{snap.Epochs.Count} / ∞[/]";

        summary.AddRow(
            epochsCompletedCell,
            $"[white]{ConsoleTheme.FormatDuration(totalElapsed)}[/]",
            best is not null ? $"[gold1 bold]★ #{best.Epoch + 1}[/]" : "[grey]-[/]",
            best is not null ? $"[cyan1 bold]{best.PrAuc:F4}[/]" : "[grey]-[/]",
            best is not null ? $"[cyan1]{best.RocAuc:F4}[/]" : "[grey]-[/]",
            best is not null ? $"[springgreen2 bold]{best.RecallAt1PercentFpr * 100f:F2}%[/]" : "[grey]-[/]",
            best is not null ? $"[white]{best.ValLoss:F4}[/]" : "[grey]-[/]");

        AnsiConsole.Write(summary);

        if (snap.Epochs.Count > 0)
        {
            AnsiConsole.WriteLine();
            AnsiConsole.Write(BuildEpochHistoryTable(snap.Epochs, snap.BestEpoch, maxRows: 15));
        }

        if (best is not null)
        {
            AnsiConsole.WriteLine();
            AnsiConsole.MarkupLine($"[grey]Best checkpoint saved (Epoch #{best.Epoch + 1}, EMA weights, overwritten only on improvement):[/] [springgreen2]{Markup.Escape(Path.GetFullPath(DatasetTrainer.BestCheckpointFileName))}[/]");
        }

        if (snap.Calibration is { } cal)
        {
            string sourceTag = cal.IsHeldOutCalibration ? "untouched holdout" : "validation split";
            AnsiConsole.MarkupLine(
                $"[cyan1]Platt Calibration (TTA-matched, {sourceTag}):[/] Temp [white bold]{cal.Temperature:F3}[/], Bias [white bold]{cal.LogitBias:+0.000;-0.000;0.000}[/] (embedded in checkpoint)\n" +
                $"  [grey]≤ 1.0% FPR:[/] thr [springgreen2 bold]{cal.ThresholdAt1PercentFpr:F4}[/] [grey]({cal.ThresholdAt1PercentFpr * 100f:F2}%, Rec {cal.RecallAt1PercentFpr * 100f:F1}%)[/]  [grey]|[/]  " +
                $"[grey]≤ 0.5% FPR:[/] thr [gold1 bold]{cal.ThresholdAtHalfPercentFpr:F4}[/] [grey]({cal.ThresholdAtHalfPercentFpr * 100f:F2}%, Rec {cal.RecallAtHalfPercentFpr * 100f:F1}%)[/]  [grey]|[/]  " +
                $"[grey]≤ 0.1% FPR:[/] thr [cyan1 bold]{cal.ThresholdAt01PercentFpr:F4}[/] [grey]({cal.ThresholdAt01PercentFpr * 100f:F2}%, Rec {cal.RecallAt01PercentFpr * 100f:F1}%)[/]");
        }
    }

    IRenderable BuildDashboardRenderable()
    {
        Snapshot snap = CaptureSnapshot();
        List<IRenderable> sections =
        [
            BuildHeaderPanel(snap),
            BuildActiveProgressPanel(snap)
        ];

        if (snap.Epochs.Count > 0)
        {
            sections.Add(BuildLatestEpochSection(snap));
            sections.Add(BuildEpochHistoryTable(snap.Epochs, snap.BestEpoch, maxRows: 8));
        }
        else
        {
            sections.Add(new Panel(new Markup("[grey]Validation metrics, confusion matrix, and epoch history will appear once Epoch 1 finishes.[/]"))
                .Border(BoxBorder.Rounded)
                .BorderStyle(new Style(Color.Grey27)));
        }

        return new Rows(sections);
    }

    IRenderable BuildHeaderPanel(Snapshot snap)
    {
        TimeSpan totalElapsed = DateTime.UtcNow - _runStartedUtc;
        TrainingRunMetadata? meta = snap.Metadata;

        string modelInfo = meta is not null
            ? $"[white bold]{Markup.Escape(meta.ModelName)}[/]  [grey]|[/]  [grey]Device:[/] [cyan1 bold]{Markup.Escape(meta.DeviceName)}[/]  [grey]|[/]  [grey]Batch:[/] [white]{meta.BatchSize}[/]  [grey]|[/]  [grey]Max Win/Replay:[/] [white]{(meta.MaxWindowsPerReplay > 0 ? meta.MaxWindowsPerReplay.ToString() : "All")}[/]"
            : "[white bold]Initializing trainer...[/]";

        string datasetInfo = meta is not null
            ? $"[grey]Train:[/] [white]{meta.TrainReplays:N0}[/] [grey]([/][springgreen2]{meta.TrainNormalReplays:N0}N[/][grey]/[/][indianred1]{meta.TrainCheatReplays:N0}C[/][grey])[/]  " +
              $"[grey]|[/]  [grey]Val:[/] [white]{meta.ValidationReplays:N0}[/] [grey]([/][springgreen2]{meta.ValidationNormalReplays:N0}N[/][grey]/[/][indianred1]{meta.ValidationCheatReplays:N0}C[/][grey])[/]"
            : "[grey]Preparing datasets...[/]";

        string totalEta = ComputeTotalEta(snap);
        string stopNote = snap.StopRequested
            ? "[gold1 bold]Stopping after current step...[/]"
            : "[grey]Ctrl+C to stop gracefully[/]";

        string bestNote;
        if (snap.BestEpoch is not null)
        {
            int bestNeg = snap.BestEpoch.TrueNegatives + snap.BestEpoch.FalsePositives;
            float bestFpr = bestNeg > 0 ? snap.BestEpoch.FalsePositives / (float)bestNeg : 0f;
            bestNote = $"[gold1 bold]★ Best: Ep {snap.BestEpoch.Epoch + 1}[/] [grey](PR-AUC {snap.BestEpoch.PrAuc:F4} | FPR {bestFpr * 100f:F2}%)[/]";
        }
        else
        {
            bestNote = "[grey]Best: awaiting Epoch 1[/]";
        }

        string patienceNote = string.Empty;
        if (meta is { EarlyStoppingPatience: > 0 })
        {
            int stale = snap.Epochs.Count > 0 ? snap.Epochs[^1].EpochsWithoutImprovement : 0;
            string pColor = stale == 0
                ? "springgreen2"
                : stale >= meta.EarlyStoppingPatience - 2
                    ? "indianred1"
                    : "gold1";

            patienceNote = $"  [grey]|[/]  [grey]Patience:[/] [{pColor}]{stale}/{meta.EarlyStoppingPatience}[/]";
        }

        string rightTopCell = meta is { IsAutoEpochs: true }
            ? $"[grey]Elapsed:[/] [white]{ConsoleTheme.FormatDuration(totalElapsed)}[/]  [grey]|[/]  [grey]Max Epochs:[/] [cyan1]∞ (auto-stop)[/]"
            : $"[grey]Elapsed:[/] [white]{ConsoleTheme.FormatDuration(totalElapsed)}[/]  [grey]|[/]  [grey]Total ETA:[/] [cyan1]{totalEta}[/]";

        Grid grid = new Grid()
            .AddColumn(new GridColumn().NoWrap())
            .AddColumn(new GridColumn().RightAligned());

        grid.AddRow(modelInfo, rightTopCell);
        grid.AddRow(datasetInfo, $"{bestNote}{patienceNote}  [grey]|[/]  {stopNote}");

        return new Panel(grid)
            .Header("[bold cyan1] osu!Vendetta Training Dashboard [/]")
            .Border(BoxBorder.Rounded)
            .BorderStyle(new Style(Color.Cyan1));
    }

    IRenderable BuildActiveProgressPanel(Snapshot snap)
    {
        TrainingStepUpdate? step = snap.LastStep;
        int totalEpochs = snap.Metadata?.TotalEpochs ?? step?.TotalEpochs ?? 0;
        int displayEpoch = (step?.Epoch ?? snap.Epochs.Count) + 1;
        if (totalEpochs > 0)
            displayEpoch = Math.Min(displayEpoch, totalEpochs);

        TrainingState phase = step?.Phase ?? snap.State;
        string phaseBadge = phase switch
        {
            TrainingState.Training => "[black on cyan1 bold] TRAINING [/]",
            TrainingState.Calibrating => "[black on gold1 bold] CALIBRATING [/]",
            _ => "[black on mediumpurple1 bold] VALIDATING [/]"
        };

        int current = step?.CurrentItem ?? snap.CurrentProgress;
        int max = Math.Max(1, step?.TotalItems ?? snap.MaxProgress);
        double pct = Math.Clamp(current / (double)max, 0.0, 1.0);
        string barColor = phase switch
        {
            TrainingState.Training => "cyan1",
            TrainingState.Calibrating => "gold1",
            _ => "mediumpurple1"
        };
        string bar = ConsoleTheme.RenderBar(pct, 46, barColor);

        string epochText = phase == TrainingState.Calibrating
            ? "[white bold]Temperature & Low-FPR Calibration[/]"
            : totalEpochs > 0
                ? $"[white bold]Epoch {displayEpoch} / {totalEpochs}[/]"
                : $"[white bold]Epoch {displayEpoch} / ∞[/]";

        string stepText = step is not null
            ? phase switch
            {
                TrainingState.Training => $"[grey]Batch:[/] [white]{step.CurrentStep}/{step.TotalSteps}[/]  [grey]Replays:[/] [white]{current:N0}/{max:N0}[/]",
                TrainingState.Calibrating => $"[grey]Cal Replays:[/] [white]{current:N0}/{max:N0}[/]",
                _ => $"[grey]Val Replays:[/] [white]{current:N0}/{max:N0}[/]"
            }
            : $"[grey]Progress:[/] [white]{current:N0}/{max:N0}[/]";

        string phaseEta = "--";
        if (step is not null && current > 0 && current < max && step.PhaseElapsed.TotalSeconds > 0.2)
        {
            double remainingSec = step.PhaseElapsed.TotalSeconds * ((max - current) / (double)current);
            phaseEta = ConsoleTheme.FormatDuration(TimeSpan.FromSeconds(Math.Max(0, remainingSec)));
        }
        else if (current >= max && step is not null)
        {
            phaseEta = "0.0s";
        }

        string lossLabel = phase == TrainingState.Training ? "Train Loss" : "Val Loss";
        string lossText = step is not null && phase != TrainingState.Calibrating
            ? (phase == TrainingState.Training
                ? $"[white bold]{step.RunningLoss:F4}[/] [grey](batch {step.LastLoss:F4})[/]"
                : $"[white bold]{step.RunningLoss:F4}[/]")
            : "[grey]-[/]";

        string lrText = step is not null && step.LearningRate > 0
            ? $"[white]{step.LearningRate:0.00e+0}[/]"
            : "[grey]-[/]";

        string speedText = step is not null
            ? (phase == TrainingState.Training
                ? $"[cyan1]{step.ReplaysPerSecond:F1} rep/s[/] [grey]({step.StepsPerSecond:F1} step/s)[/]"
                : phase == TrainingState.Calibrating
                    ? $"[gold1]{step.ReplaysPerSecond:F1} rep/s[/]"
                    : $"[mediumpurple1]{step.ReplaysPerSecond:F1} rep/s[/]")
            : "[grey]-[/]";

        string elapsedText = step is not null
            ? ConsoleTheme.FormatDuration(step.PhaseElapsed)
            : "--";

        Table layout = new Table()
            .HideHeaders()
            .NoBorder()
            .AddColumn(new TableColumn(string.Empty));

        layout.AddRow($"{phaseBadge}  {epochText}  [grey]|[/]  {stepText}");
        layout.AddRow($"{bar}  [white bold]{pct * 100.0,5:F1}%[/]");

        string telemetry =
            $"[grey]{lossLabel}:[/] {lossText}  [grey]|[/]  " +
            $"[grey]LR:[/] {lrText}  [grey]|[/]  " +
            $"[grey]Speed:[/] {speedText}  [grey]|[/]  " +
            $"[grey]Phase:[/] [white]{elapsedText}[/]  [grey]ETA:[/] [cyan1]{phaseEta}[/]";

        layout.AddRow(telemetry);

        if (step is null && !string.IsNullOrWhiteSpace(snap.Footer))
            layout.AddRow($"[grey]{Markup.Escape(snap.Footer.Replace('\n', ' '))}[/]");

        return new Panel(layout)
            .Border(BoxBorder.Rounded)
            .BorderStyle(new Style(Color.Grey35));
    }

    IRenderable BuildLatestEpochSection(Snapshot snap)
    {
        EpochStats latest = snap.Epochs[^1];
        EpochStats? prev = snap.Epochs.Count >= 2 ? snap.Epochs[^2] : null;

        int total = Math.Max(1, latest.TruePositives + latest.TrueNegatives + latest.FalsePositives + latest.FalseNegatives);
        int actualNormal = latest.TrueNegatives + latest.FalsePositives;
        int actualCheat = latest.TruePositives + latest.FalseNegatives;

        float accuracy = (latest.TruePositives + latest.TrueNegatives) / (float)total;
        float precision = latest.TruePositives + latest.FalsePositives > 0
            ? latest.TruePositives / (float)(latest.TruePositives + latest.FalsePositives)
            : 0f;
        float recall = actualCheat > 0 ? latest.TruePositives / (float)actualCheat : 0f;
        float fpr = actualNormal > 0 ? latest.FalsePositives / (float)actualNormal : 0f;

        string bestTag = latest.IsBest ? " [gold1 bold]★ NEW BEST[/]" : string.Empty;

        // Left: Confusion Matrix + Derived Rates
        Table cm = new Table()
            .Border(TableBorder.Rounded)
            .BorderStyle(new Style(Color.Grey35))
            .ShowRowSeparators()
            .Title($"[bold]Epoch {latest.Epoch + 1} Confusion Matrix[/]")
            .AddColumns(
                new TableColumn(string.Empty),
                new TableColumn("[springgreen2]Pred N[/]").RightAligned(),
                new TableColumn("[indianred1]Pred C[/]").RightAligned());

        string tnPct = actualNormal > 0 ? $"{latest.TrueNegatives * 100.0 / actualNormal:F1}%" : "-";
        string fpPct = actualNormal > 0 ? $"{latest.FalsePositives * 100.0 / actualNormal:F1}%" : "-";
        string fnPct = actualCheat > 0 ? $"{latest.FalseNegatives * 100.0 / actualCheat:F1}%" : "-";
        string tpPct = actualCheat > 0 ? $"{latest.TruePositives * 100.0 / actualCheat:F1}%" : "-";

        cm.AddRow(
            "[white bold]Actual Normal[/]",
            $"[springgreen2 bold]{latest.TrueNegatives:N0}[/] [grey]({tnPct})[/]",
            latest.FalsePositives > 0 ? $"[indianred1 bold]{latest.FalsePositives:N0}[/] [grey]({fpPct})[/]" : "[grey]0 (0.0%)[/]");

        cm.AddRow(
            "[white bold]Actual Cheat[/]",
            latest.FalseNegatives > 0 ? $"[indianred1 bold]{latest.FalseNegatives:N0}[/] [grey]({fnPct})[/]" : "[grey]0 (0.0%)[/]",
            $"[springgreen2 bold]{latest.TruePositives:N0}[/] [grey]({tpPct})[/]");

        string fprColor = fpr <= 0.01f ? "springgreen2" : fpr <= 0.03f ? "gold1" : "indianred1";
        cm.AddRow(
            "[grey]Acc / Prec[/]",
            $"[white]{accuracy * 100f:F1}%[/]",
            $"[white]{precision * 100f:F1}%[/]");
        cm.AddRow(
            "[grey]Rec / FPR[/]",
            $"[white]{recall * 100f:F1}%[/]",
            $"[{fprColor} bold]{fpr * 100f:F2}%[/]");

        // Right: Anti-Cheat Quality Metrics with Deltas
        Table stats = new Table()
            .Border(TableBorder.Rounded)
            .BorderStyle(new Style(Color.Grey35))
            .Title($"[bold]Epoch {latest.Epoch + 1} Metrics[/]{bestTag}")
            .AddColumns(
                new TableColumn("[grey]Metric[/]"),
                new TableColumn("[grey]Value[/]").RightAligned(),
                new TableColumn("[grey]Δ Prev[/]").RightAligned());

        stats.AddRow(
            "[grey]Train Loss[/]",
            $"[white]{latest.TrainLoss:F4}[/]",
            prev is not null ? ConsoleTheme.FormatDelta(latest.TrainLoss, prev.TrainLoss, higherIsBetter: false) : "[grey]-[/]");

        stats.AddRow(
            "[grey]Val Loss[/]",
            $"[white bold]{latest.ValLoss:F4}[/]",
            prev is not null ? ConsoleTheme.FormatDelta(latest.ValLoss, prev.ValLoss, higherIsBetter: false) : "[grey]-[/]");

        stats.AddRow(
            "[grey]PR-AUC[/]",
            $"[cyan1 bold]{latest.PrAuc:F4}[/]",
            prev is not null ? ConsoleTheme.FormatDelta(latest.PrAuc, prev.PrAuc, higherIsBetter: true) : "[grey]-[/]");

        stats.AddRow(
            "[grey]ROC-AUC[/]",
            $"[cyan1]{latest.RocAuc:F4}[/]",
            prev is not null ? ConsoleTheme.FormatDelta(latest.RocAuc, prev.RocAuc, higherIsBetter: true) : "[grey]-[/]");

        stats.AddRow(
            "[grey]Recall @ 1% FPR[/]",
            $"[springgreen2 bold]{latest.RecallAt1PercentFpr * 100f:F2}%[/] [grey](≥{latest.ThresholdAt1PercentFpr:F3})[/]",
            prev is not null ? ConsoleTheme.FormatDelta(latest.RecallAt1PercentFpr, prev.RecallAt1PercentFpr, higherIsBetter: true, format: "F2", scale: 100f) + "[grey]%[/]" : "[grey]-[/]");

        stats.AddRow(
            "[grey]Recall @ 0.5% FPR[/]",
            $"[springgreen2]{latest.RecallAtHalfPercentFpr * 100f:F2}%[/] [grey](≥{latest.ThresholdAtHalfPercentFpr:F3})[/]",
            prev is not null ? ConsoleTheme.FormatDelta(latest.RecallAtHalfPercentFpr, prev.RecallAtHalfPercentFpr, higherIsBetter: true, format: "F2", scale: 100f) + "[grey]%[/]" : "[grey]-[/]");

        stats.AddRow(
            "[grey]Replay F1[/]",
            $"[white]{latest.F1Score:F4}[/]",
            prev is not null ? ConsoleTheme.FormatDelta(latest.F1Score, prev.F1Score, higherIsBetter: true) : "[grey]-[/]");

        stats.AddRow(
            "[grey]Prob Sep (N / C)[/]",
            $"[springgreen2]{latest.AverageNormalProbability * 100f:F1}%[/] [grey]/[/] [indianred1]{latest.AverageCheatProbability * 100f:F1}%[/]",
            $"[grey]avg {latest.AverageProbability * 100f:F1}%[/]");

        return new Columns(cm, stats).Collapse();
    }

    static Table BuildEpochHistoryTable(IReadOnlyList<EpochStats> epochs, EpochStats? bestEpoch, int maxRows)
    {
        int start = Math.Max(0, epochs.Count - maxRows);
        string title = start > 0
            ? $"[bold]Recent Epoch History (last {epochs.Count - start} of {epochs.Count})[/]"
            : $"[bold]Epoch History ({epochs.Count})[/]";

        Table history = new Table()
            .Border(TableBorder.Rounded)
            .BorderStyle(new Style(Color.Grey35))
            .Title(title)
            .AddColumns(
                new TableColumn("[grey]Ep[/]").RightAligned(),
                new TableColumn("[grey]Train[/]").RightAligned(),
                new TableColumn("[grey]Val[/]").RightAligned(),
                new TableColumn("[grey]F1[/]").RightAligned(),
                new TableColumn("[grey]ROC-AUC[/]").RightAligned(),
                new TableColumn("[grey]PR-AUC[/]").RightAligned(),
                new TableColumn("[grey]Rec@1%[/]").RightAligned(),
                new TableColumn("[grey]FPR[/]").RightAligned(),
                new TableColumn("[grey]N / C Prob[/]").RightAligned(),
                new TableColumn("[grey]LR[/]").RightAligned(),
                new TableColumn("[grey]Time[/]").RightAligned());

        for (int i = start; i < epochs.Count; i++)
        {
            EpochStats e = epochs[i];
            bool isBestRow = bestEpoch is not null && e.Epoch == bestEpoch.Epoch;
            int actualNormal = e.TrueNegatives + e.FalsePositives;
            float fpr = actualNormal > 0 ? e.FalsePositives / (float)actualNormal : 0f;
            string fprColor = fpr <= 0.01f ? "springgreen2" : fpr <= 0.03f ? "gold1" : "indianred1";

            string epCell = isBestRow
                ? $"[gold1 bold]★ {e.Epoch + 1}[/]"
                : $"[white]{e.Epoch + 1}[/]";

            string prCell = isBestRow
                ? $"[gold1 bold]{e.PrAuc:F4}[/]"
                : $"[cyan1]{e.PrAuc:F4}[/]";

            string lrCell = e.LearningRate > 0 ? $"{e.LearningRate:0.0e+0}" : "-";
            string timeCell = e.Duration > TimeSpan.Zero ? ConsoleTheme.FormatDuration(e.Duration) : "-";

            history.AddRow(
                epCell,
                $"[grey]{e.TrainLoss:F4}[/]",
                $"[white]{e.ValLoss:F4}[/]",
                $"[white]{e.F1Score:F4}[/]",
                $"[cyan1]{e.RocAuc:F4}[/]",
                prCell,
                $"[springgreen2]{e.RecallAt1PercentFpr * 100f:F1}%[/]",
                $"[{fprColor}]{fpr * 100f:F2}%[/]",
                $"[springgreen2]{e.AverageNormalProbability * 100f:F0}%[/][grey]/[/][indianred1]{e.AverageCheatProbability * 100f:F0}%[/]",
                $"[grey]{lrCell}[/]",
                $"[grey]{timeCell}[/]");
        }

        return history;
    }

    string ComputeTotalEta(Snapshot snap)
    {
        int totalEpochs = snap.Metadata?.TotalEpochs ?? 0;
        if (totalEpochs <= 0 || snap.Epochs.Count == 0)
            return "--";

        int remainingEpochs = Math.Max(0, totalEpochs - snap.Epochs.Count);
        if (remainingEpochs == 0)
            return "0.0s";

        double avgEpochSec = snap.Epochs
            .Where(e => e.Duration > TimeSpan.Zero)
            .Select(e => e.Duration.TotalSeconds)
            .DefaultIfEmpty((DateTime.UtcNow - _runStartedUtc).TotalSeconds / snap.Epochs.Count)
            .Average();

        // Subtract progress already made in the current in-flight epoch
        double inFlightElapsed = snap.LastStep?.PhaseElapsed.TotalSeconds ?? 0;
        double estRemainingSec = Math.Max(0, remainingEpochs * avgEpochSec - inFlightElapsed);

        return ConsoleTheme.FormatDuration(TimeSpan.FromSeconds(estRemainingSec));
    }

    Snapshot CaptureSnapshot()
    {
        lock (_sync)
        {
            return new Snapshot(
                _runMetadata,
                _lastStep,
                _epochStats.ToArray(),
                _bestEpoch,
                TrainingState,
                CurrentProgress,
                MaxProgress,
                _footer,
                _stopRequested,
                _earlyStopReason,
                _calibration);
        }
    }

    readonly record struct CalibrationSummary(
        float Temperature,
        float LogitBias,
        bool IsHeldOutCalibration,
        float ThresholdAt1PercentFpr,
        float RecallAt1PercentFpr,
        float ThresholdAtHalfPercentFpr,
        float RecallAtHalfPercentFpr,
        float ThresholdAt01PercentFpr,
        float RecallAt01PercentFpr);

    readonly record struct Snapshot(
        TrainingRunMetadata? Metadata,
        TrainingStepUpdate? LastStep,
        IReadOnlyList<EpochStats> Epochs,
        EpochStats? BestEpoch,
        TrainingState State,
        int CurrentProgress,
        int MaxProgress,
        string Footer,
        bool StopRequested,
        string? EarlyStopReason,
        CalibrationSummary? Calibration);
}

