using osuVendetta.Core.Anticheat.Benchmark.Data;
using osuVendetta.Core.Training.Utility;
using Spectre.Console;

namespace osuVendetta.CLI.UI.Renderers;

public static class BenchmarkRenderer
{
    public static void RenderReport(
        AntiCheatBenchmarkResult result,
        TimeSpan totalElapsed,
        float threshold)
    {
        List<AntiCheatBenchmarkReplayResult> allReplays = result.DirectoryResults
            .SelectMany(d => d.ReplayResults)
            .ToList();

        int totalFound = result.DirectoryResults.Sum(d => d.TotalFilesFound);
        int totalProcessed = allReplays.Count;
        int totalSkipped = result.DirectoryResults.Sum(d => d.SkippedCount);

        RenderPerformanceSummary(totalFound, totalProcessed, totalSkipped, totalElapsed, threshold, allReplays);

        if (totalProcessed == 0)
        {
            AnsiConsole.WriteLine();
            AnsiConsole.MarkupLine("[gold1]No valid replays were processed. Check your benchmark directories in Settings.[/]");
            return;
        }

        AnsiConsole.WriteLine();
        RenderMetricsAndConfusionMatrix(allReplays, threshold);

        RenderOperatingPointsTable(allReplays);

        AnsiConsole.WriteLine();
        RenderDirectoryBreakdown(result.DirectoryResults, threshold);

        AnsiConsole.WriteLine();
        RenderScoreDistribution(allReplays);

        RenderWorstErrors(allReplays, threshold);
    }

    static void RenderPerformanceSummary(
        int totalFound,
        int totalProcessed,
        int totalSkipped,
        TimeSpan totalElapsed,
        float threshold,
        List<AntiCheatBenchmarkReplayResult> allReplays)
    {
        double throughput = totalElapsed.TotalSeconds > 0 ? totalProcessed / totalElapsed.TotalSeconds : 0;
        double[] latencies = allReplays
            .Select(r => r.InferenceTimeMs)
            .Where(ms => ms > 0)
            .OrderBy(ms => ms)
            .ToArray();

        double avgMs = latencies.Length > 0 ? latencies.Average() : (totalProcessed > 0 ? totalElapsed.TotalMilliseconds / totalProcessed : 0);
        double p50Ms = Percentile(latencies, 0.50);
        double p95Ms = Percentile(latencies, 0.95);

        Table perf = new Table()
            .Border(TableBorder.Rounded)
            .BorderStyle(new Style(Color.Grey35))
            .Title($"[bold cyan1]Benchmark Execution Summary[/] [grey](Threshold: {threshold * 100f:F2}%)[/]")
            .AddColumns(
                new TableColumn("[grey]Discovered[/]").RightAligned(),
                new TableColumn("[grey]Processed[/]").RightAligned(),
                new TableColumn("[grey]Skipped[/]").RightAligned(),
                new TableColumn("[grey]Total Time[/]").RightAligned(),
                new TableColumn("[grey]Throughput[/]").RightAligned(),
                new TableColumn("[grey]Avg Latency[/]").RightAligned(),
                new TableColumn("[grey]p50 / p95[/]").RightAligned());

        perf.AddRow(
            $"[white]{totalFound:N0}[/]",
            $"[white bold]{totalProcessed:N0}[/]",
            totalSkipped > 0 ? $"[gold1]{totalSkipped:N0}[/]" : "[grey]0[/]",
            $"[white]{ConsoleTheme.FormatDuration(totalElapsed)}[/]",
            $"[cyan1 bold]{throughput:F1} replays/s[/]",
            $"[white]{avgMs:F1} ms[/]",
            $"[grey]{p50Ms:F1} / {p95Ms:F1} ms[/]");

        AnsiConsole.Write(perf);
    }

    static void RenderMetricsAndConfusionMatrix(List<AntiCheatBenchmarkReplayResult> allReplays, float threshold)
    {
        int tp = 0, tn = 0, fp = 0, fn = 0;
        List<float> scores = new(allReplays.Count);
        List<bool> labels = new(allReplays.Count);

        double normalProbSum = 0, cheatProbSum = 0;
        int normalCount = 0, cheatCount = 0;

        foreach (AntiCheatBenchmarkReplayResult r in allReplays)
        {
            bool predictedCheat = r.Probability >= threshold;
            scores.Add(r.Probability);
            labels.Add(r.ExpectedCheat);

            if (r.ExpectedCheat)
            {
                cheatCount++;
                cheatProbSum += r.Probability;
                if (predictedCheat) tp++;
                else fn++;
            }
            else
            {
                normalCount++;
                normalProbSum += r.Probability;
                if (predictedCheat) fp++;
                else tn++;
            }
        }

        int total = Math.Max(1, allReplays.Count);
        float accuracy = (tp + tn) / (float)total;
        float precision = tp + fp > 0 ? tp / (float)(tp + fp) : 0f;
        float recall = tp + fn > 0 ? tp / (float)(tp + fn) : 0f;
        float specificity = tn + fp > 0 ? tn / (float)(tn + fp) : 0f;
        float fpr = tn + fp > 0 ? fp / (float)(tn + fp) : 0f;
        float balancedAcc = (recall + specificity) * 0.5f;
        float f1 = F1Score.CalculateF1Score(tp, fp, fn);

        float rocAuc = AntiCheatMetrics.ComputeRocAuc(scores, labels);
        float prAuc = AntiCheatMetrics.ComputePrAuc(scores, labels);
        (float recAt1Fpr, float thrAt1Fpr) = AntiCheatMetrics.ComputeRecallAndThresholdAtFpr(scores, labels, 0.01f);
        (float recAt05Fpr, float thrAt05Fpr) = AntiCheatMetrics.ComputeRecallAndThresholdAtFpr(scores, labels, 0.005f);
        (float recAt01Fpr, float thrAt01Fpr) = AntiCheatMetrics.ComputeRecallAndThresholdAtFpr(scores, labels, 0.001f);

        float normalMean = normalCount > 0 ? (float)(normalProbSum / normalCount) : 0f;
        float cheatMean = cheatCount > 0 ? (float)(cheatProbSum / cheatCount) : 0f;

        // Left: Confusion Matrix
        string tnPct = normalCount > 0 ? $"{tn * 100.0 / normalCount:F1}%" : "-";
        string fpPct = normalCount > 0 ? $"{fp * 100.0 / normalCount:F1}%" : "-";
        string fnPct = cheatCount > 0 ? $"{fn * 100.0 / cheatCount:F1}%" : "-";
        string tpPct = cheatCount > 0 ? $"{tp * 100.0 / cheatCount:F1}%" : "-";

        Table cmTable = new Table()
            .Border(TableBorder.Rounded)
            .BorderStyle(new Style(Color.Grey35))
            .ShowRowSeparators()
            .Title("[bold]Confusion Matrix[/]")
            .AddColumns(
                new TableColumn(string.Empty),
                new TableColumn("[springgreen2]Pred Normal[/]").RightAligned(),
                new TableColumn("[indianred1]Pred Cheat[/]").RightAligned(),
                new TableColumn("[grey]Total[/]").RightAligned());

        cmTable.AddRow(
            "[white bold]Actual Normal[/]",
            $"[springgreen2 bold]{tn:N0}[/] [grey]({tnPct})[/]",
            fp > 0 ? $"[indianred1 bold]{fp:N0}[/] [grey]({fpPct})[/]" : $"[grey]0 ({fpPct})[/]",
            $"[grey]{normalCount:N0}[/]");

        cmTable.AddRow(
            "[white bold]Actual Cheat[/]",
            fn > 0 ? $"[indianred1 bold]{fn:N0}[/] [grey]({fnPct})[/]" : $"[grey]0 ({fnPct})[/]",
            $"[springgreen2 bold]{tp:N0}[/] [grey]({tpPct})[/]",
            $"[grey]{cheatCount:N0}[/]");

        cmTable.AddRow(
            "[grey]Mean Prob[/]",
            $"[springgreen2]Normal: {normalMean * 100f:F2}%[/]",
            $"[indianred1]Cheat: {cheatMean * 100f:F2}%[/]",
            $"[cyan1]Δ {(cheatMean - normalMean) * 100f:F1}%[/]");

        // Right: Classification & Anti-Cheat Ranking Metrics
        string fprColor = fpr <= 0.01f ? "springgreen2" : fpr <= 0.03f ? "gold1" : "indianred1";

        Table metricsTable = new Table()
            .Border(TableBorder.Rounded)
            .BorderStyle(new Style(Color.Grey35))
            .Title("[bold]Anti-Cheat Quality Metrics[/]")
            .AddColumns(
                new TableColumn("[grey]Metric[/]"),
                new TableColumn("[grey]Value[/]").RightAligned(),
                new TableColumn("[grey]Metric[/]"),
                new TableColumn("[grey]Value[/]").RightAligned());

        metricsTable.AddRow(
            "[grey]Accuracy[/]",
            $"[white bold]{accuracy * 100f:F2}%[/]",
            "[grey]ROC-AUC[/]",
            $"[cyan1 bold]{rocAuc:F4}[/]");

        metricsTable.AddRow(
            "[grey]Balanced Acc[/]",
            $"[white]{balancedAcc * 100f:F2}%[/]",
            "[grey]PR-AUC[/]",
            $"[cyan1 bold]{prAuc:F4}[/]");

        metricsTable.AddRow(
            "[grey]Precision[/]",
            $"[white]{precision * 100f:F2}%[/]",
            "[grey]F1 Score[/]",
            $"[white bold]{f1:F4}[/]");

        metricsTable.AddRow(
            "[grey]Recall (TPR)[/]",
            $"[white]{recall * 100f:F2}%[/]",
            "[grey]Rec @ 1.0% FPR[/]",
            $"[springgreen2 bold]{recAt1Fpr * 100f:F2}%[/] [grey](≥{thrAt1Fpr:F4})[/]");

        metricsTable.AddRow(
            "[grey]False Pos Rate[/]",
            $"[{fprColor} bold]{fpr * 100f:F2}%[/]",
            "[grey]Rec @ 0.5% FPR[/]",
            $"[springgreen2]{recAt05Fpr * 100f:F2}%[/] [grey](≥{thrAt05Fpr:F4})[/]");

        metricsTable.AddRow(
            "[grey]Active Thr[/]",
            $"[cyan1]{threshold:F4}[/] [grey]({threshold * 100f:F2}%)[/]",
            "[grey]Rec @ 0.1% FPR[/]",
            $"[cyan1]{recAt01Fpr * 100f:F2}%[/] [grey](≥{thrAt01Fpr:F4})[/]");

        AnsiConsole.Write(new Columns(cmTable, metricsTable).Collapse());
    }

    static void RenderOperatingPointsTable(List<AntiCheatBenchmarkReplayResult> allReplays)
    {
        bool hasNormal = false;
        bool hasCheat = false;
        List<float> scores = new(allReplays.Count);
        List<bool> labels = new(allReplays.Count);

        foreach (AntiCheatBenchmarkReplayResult r in allReplays)
        {
            scores.Add(r.Probability);
            labels.Add(r.ExpectedCheat);
            if (r.ExpectedCheat) hasCheat = true;
            else hasNormal = true;
        }

        if (!hasNormal || !hasCheat)
            return;

        float[] targetFprs = [0.0f, 0.001f, 0.005f, 0.01f, 0.02f];

        Table table = new Table()
            .Border(TableBorder.Rounded)
            .BorderStyle(new Style(Color.Grey35))
            .Title("[bold]Low-FPR Operating Points (Threshold Sweep)[/]")
            .AddColumns(
                new TableColumn("[grey]Target FPR[/]").RightAligned(),
                new TableColumn("[grey]Threshold[/]").RightAligned(),
                new TableColumn("[grey]Actual FPR[/]").RightAligned(),
                new TableColumn("[grey]FPs / Legit[/]").RightAligned(),
                new TableColumn("[grey]Recall (TPR)[/]").RightAligned(),
                new TableColumn("[grey]Precision[/]").RightAligned(),
                new TableColumn("[grey]F1[/]").RightAligned());

        foreach (float target in targetFprs)
        {
            AntiCheatMetrics.ThresholdOperatingPoint op = AntiCheatMetrics.ComputeOperatingPointAtFpr(scores, labels, target);
            int totalLegit = op.TrueNegatives + op.FalsePositives;
            string fprColor = op.ActualFpr <= 0.005f ? "springgreen2" : op.ActualFpr <= 0.01f ? "gold1" : "indianred1";

            table.AddRow(
                $"[white]≤ {target * 100f:F1}%[/]",
                $"[cyan1 bold]{op.Threshold:F4}[/] [grey]({op.Threshold * 100f:F2}%)[/]",
                $"[{fprColor}]{op.ActualFpr * 100f:F2}%[/]",
                op.FalsePositives > 0 ? $"[gold1]{op.FalsePositives:N0}[/] [grey]/ {totalLegit:N0}[/]" : $"[springgreen2]0[/] [grey]/ {totalLegit:N0}[/]",
                $"[springgreen2 bold]{op.Recall * 100f:F2}%[/]",
                $"[white]{op.Precision * 100f:F2}%[/]",
                $"[grey]{op.F1:F4}[/]");
        }

        AnsiConsole.WriteLine();
        AnsiConsole.Write(table);
    }

    static void RenderDirectoryBreakdown(AntiCheatBenchmarkDirectoryResult[] directoryResults, float threshold)
    {
        Table table = new Table()
            .Border(TableBorder.Rounded)
            .BorderStyle(new Style(Color.Grey35))
            .Title("[bold]Per-Directory Breakdown[/]")
            .AddColumns(
                new TableColumn("[grey]Split[/]"),
                new TableColumn("[grey]Directory[/]"),
                new TableColumn("[grey]Processed[/]").RightAligned(),
                new TableColumn("[grey]Skipped[/]").RightAligned(),
                new TableColumn("[grey]Accuracy[/]").RightAligned(),
                new TableColumn("[grey]Mean Prob[/]").RightAligned(),
                new TableColumn("[grey]Median[/]").RightAligned(),
                new TableColumn("[grey]Min – Max[/]").RightAligned(),
                new TableColumn("[grey]Avg ms[/]").RightAligned());

        foreach (AntiCheatBenchmarkDirectoryResult dir in directoryResults)
        {
            float[] probs = dir.ReplayResults.Select(r => r.Probability).OrderBy(p => p).ToArray();
            int correct = dir.ReplayResults.Count(r => (r.Probability >= threshold) == r.ExpectedCheat);
            float acc = dir.ReplayResults.Length > 0 ? correct / (float)dir.ReplayResults.Length : 0f;
            float mean = probs.Length > 0 ? probs.Average() : 0f;
            float median = probs.Length > 0 ? probs[probs.Length / 2] : 0f;
            float min = probs.Length > 0 ? probs[0] : 0f;
            float max = probs.Length > 0 ? probs[^1] : 0f;
            double avgMs = dir.ReplayResults.Length > 0 ? dir.ReplayResults.Average(r => r.InferenceTimeMs) : 0;

            string accColor = acc >= 0.95f ? "springgreen2" : acc >= 0.85f ? "gold1" : "indianred1";
            string dirDisplay = ConsoleTheme.Truncate(dir.Directory.FullName, 44);

            table.AddRow(
                $"[cyan1 bold]{Markup.Escape(dir.Label)}[/]",
                $"[grey]{Markup.Escape(dirDisplay)}[/]",
                $"[white]{dir.ReplayResults.Length:N0}/{dir.TotalFilesFound:N0}[/]",
                dir.SkippedCount > 0 ? $"[gold1]{dir.SkippedCount:N0}[/]" : "[grey]0[/]",
                $"[{accColor} bold]{acc * 100f:F2}%[/]",
                $"[white]{mean * 100f:F2}%[/]",
                $"[grey]{median * 100f:F2}%[/]",
                $"[grey]{min * 100f:F1}% – {max * 100f:F1}%[/]",
                $"[grey]{avgMs:F1}[/]");
        }

        AnsiConsole.Write(table);
    }

    static void RenderScoreDistribution(List<AntiCheatBenchmarkReplayResult> allReplays)
    {
        const int bins = 10;
        int[] normalBins = new int[bins];
        int[] cheatBins = new int[bins];

        foreach (AntiCheatBenchmarkReplayResult r in allReplays)
        {
            int idx = Math.Clamp((int)(r.Probability * bins), 0, bins - 1);
            if (r.ExpectedCheat) cheatBins[idx]++;
            else normalBins[idx]++;
        }

        int maxBin = Math.Max(1, Math.Max(normalBins.Max(), cheatBins.Max()));

        Table dist = new Table()
            .Border(TableBorder.Rounded)
            .BorderStyle(new Style(Color.Grey35))
            .Title("[bold]Score Calibration & Class Separation (10% Bins)[/]")
            .AddColumns(
                new TableColumn("[grey]Prob Bin[/]").RightAligned(),
                new TableColumn("[springgreen2]Normal[/]").RightAligned(),
                new TableColumn("[springgreen2]Normal Distribution[/]"),
                new TableColumn("[indianred1]Cheat[/]").RightAligned(),
                new TableColumn("[indianred1]Cheat Distribution[/]"));

        for (int i = 0; i < bins; i++)
        {
            string range = $"{i * 10,2}–{(i + 1) * 10,3}%";
            dist.AddRow(
                $"[grey]{range}[/]",
                normalBins[i] > 0 ? $"[springgreen2]{normalBins[i]:N0}[/]" : "[grey]0[/]",
                ConsoleTheme.RenderBar(normalBins[i] / (double)maxBin, 22, "springgreen2"),
                cheatBins[i] > 0 ? $"[indianred1]{cheatBins[i]:N0}[/]" : "[grey]0[/]",
                ConsoleTheme.RenderBar(cheatBins[i] / (double)maxBin, 22, "indianred1"));
        }

        AnsiConsole.Write(dist);
    }

    static void RenderWorstErrors(List<AntiCheatBenchmarkReplayResult> allReplays, float threshold)
    {
        const int maxItems = 8;

        List<AntiCheatBenchmarkReplayResult> falsePositives = allReplays
            .Where(r => !r.ExpectedCheat && r.Probability >= threshold)
            .OrderByDescending(r => r.Probability)
            .Take(maxItems)
            .ToList();

        List<AntiCheatBenchmarkReplayResult> falseNegatives = allReplays
            .Where(r => r.ExpectedCheat && r.Probability < threshold)
            .OrderBy(r => r.Probability)
            .Take(maxItems)
            .ToList();

        if (falsePositives.Count == 0 && falseNegatives.Count == 0)
            return;

        AnsiConsole.WriteLine();

        List<Table> errorTables = [];

        if (falsePositives.Count > 0)
            errorTables.Add(BuildErrorTable("Top False Positives (Legit Flagged)", falsePositives, "gold1"));

        if (falseNegatives.Count > 0)
            errorTables.Add(BuildErrorTable("Top False Negatives (Cheats Missed)", falseNegatives, "indianred1"));

        if (errorTables.Count == 2)
            AnsiConsole.Write(new Columns(errorTables[0], errorTables[1]).Collapse());
        else
            AnsiConsole.Write(errorTables[0]);
    }

    static Table BuildErrorTable(string title, List<AntiCheatBenchmarkReplayResult> items, string accentColor)
    {
        Table table = new Table()
            .Border(TableBorder.Rounded)
            .BorderStyle(new Style(Color.Grey35))
            .Title($"[{accentColor} bold]{Markup.Escape(title)}[/]")
            .AddColumns(
                new TableColumn("[grey]Replay[/]"),
                new TableColumn("[grey]Prob[/]").RightAligned(),
                new TableColumn("[grey]Peak Win[/]").RightAligned(),
                new TableColumn("[grey]Wins[/]").RightAligned());

        foreach (AntiCheatBenchmarkReplayResult item in items)
        {
            string name = string.IsNullOrWhiteSpace(item.FileName) ? "(unnamed)" : ConsoleTheme.Truncate(item.FileName, 36);
            table.AddRow(
                $"[white]{Markup.Escape(name)}[/]",
                $"[{accentColor} bold]{item.Probability * 100f:F2}%[/]",
                $"[grey]{item.MaxWindowProbability * 100f:F1}%[/]",
                $"[grey]{item.WindowCount}[/]");
        }

        return table;
    }

    static double Percentile(double[] sorted, double p)
    {
        if (sorted.Length == 0)
            return 0;

        double rank = Math.Clamp(p, 0, 1) * (sorted.Length - 1);
        int lo = (int)Math.Floor(rank);
        int hi = Math.Min(sorted.Length - 1, lo + 1);
        double frac = rank - lo;

        return sorted[lo] + (sorted[hi] - sorted[lo]) * frac;
    }
}

