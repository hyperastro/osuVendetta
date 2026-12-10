using osuVendetta.CLI.Services;
using osuVendetta.Core.Anticheat.Data;
using Spectre.Console;
using System.Text;

namespace osuVendetta.CLI.UI.Renderers;

public static class InferenceRenderer
{
    public static void RenderSingleReplayReport(
        ReplayInferenceEntry entry,
        float cheatThreshold,
        float suspiciousThreshold,
        bool showAllWindows = false)
    {
        AntiCheatModelResult r = entry.ModelResult;
        float prob = r.ReplayProbability;
        string probColor = ConsoleTheme.GetProbabilityColor(prob, cheatThreshold, suspiciousThreshold);
        float maxWinProb = r.Segments.Length > 0 ? r.Segments.Max() : 0f;
        float meanWinProb = r.Segments.Length > 0 ? r.Segments.Average() : 0f;
        int flaggedWindows = r.Segments.Count(p => p >= cheatThreshold);

        int peakAttnIdx = -1;
        float peakAttnVal = -1f;
        for (int i = 0; i < r.SegmentAttentionWeights.Length; i++)
        {
            if (r.SegmentAttentionWeights[i] > peakAttnVal)
            {
                peakAttnVal = r.SegmentAttentionWeights[i];
                peakAttnIdx = i;
            }
        }

        // Top summary grid inside a bordered panel
        Table summaryGrid = new Table()
            .HideHeaders()
            .NoBorder()
            .AddColumn(new TableColumn(string.Empty).NoWrap())
            .AddColumn(new TableColumn(string.Empty))
            .AddColumn(new TableColumn(string.Empty).NoWrap())
            .AddColumn(new TableColumn(string.Empty));

        string probBar = ConsoleTheme.RenderBar(prob, 24, probColor);
        string peakTime = FormatWindowRange(r, peakAttnIdx);

        summaryGrid.AddRow(
            "[grey]Replay[/]",
            $"[white bold]{Markup.Escape(entry.FileName)}[/]",
            "[grey]Verdict[/]",
            ConsoleTheme.FormatVerdictBadge(prob, cheatThreshold, suspiciousThreshold));

        summaryGrid.AddRow(
            "[grey]Cheat Probability[/]",
            $"{ConsoleTheme.FormatProbability(prob, cheatThreshold, suspiciousThreshold)}  {probBar}",
            "[grey]Raw Logit[/]",
            $"[white]{r.ReplayLogit:+0.000;-0.000;0.000}[/] [grey](thr {cheatThreshold * 100f:F2}%)[/]");

        summaryGrid.AddRow(
            "[grey]Mods / Duration[/]",
            $"[cyan1]{Markup.Escape(ConsoleTheme.FormatMods(entry.Mods))}[/]  [grey]•[/]  [white]{ConsoleTheme.FormatTimestampMs(entry.DurationMs)}[/]  [grey]({entry.FrameCount:N0} frames)[/]",
            "[grey]Inference Time[/]",
            $"[white]{entry.ElapsedMs:F1} ms[/]  [grey]({r.Segments.Length} windows)[/]");

        summaryGrid.AddRow(
            "[grey]Window Stats[/]",
            $"[grey]Peak:[/] {ConsoleTheme.FormatProbability(maxWinProb, cheatThreshold, suspiciousThreshold).Trim()}  [grey]Mean:[/] [white]{meanWinProb * 100f:F2}%[/]  [grey]Flagged:[/] [white]{flaggedWindows}/{r.Segments.Length}[/]",
            "[grey]Top MIL Focus[/]",
            peakAttnIdx >= 0
                ? $"[cyan1]W{peakAttnIdx:00}[/] [grey]{peakTime}[/] ([white]{peakAttnVal * 100f:F1}%[/] attn)"
                : "[grey]N/A[/]");

        Panel summaryPanel = new Panel(summaryGrid)
            .Header("[bold cyan1] Replay Analysis Summary [/]")
            .Border(BoxBorder.Rounded)
            .BorderStyle(new Style(prob >= cheatThreshold ? Color.IndianRed1 : prob >= suspiciousThreshold ? Color.Gold1 : Color.SpringGreen2));

        AnsiConsole.Write(summaryPanel);

        // Chronological timeline heatmap
        if (r.Segments.Length > 0)
        {
            AnsiConsole.WriteLine();
            RenderTimelinePanel(r, entry.DurationMs, cheatThreshold, suspiciousThreshold);
            AnsiConsole.WriteLine();
            RenderWindowTable(r, cheatThreshold, suspiciousThreshold, showAllWindows);
        }
    }

    public static void RenderBatchSummary(
        InferenceBatchResult batch,
        float cheatThreshold,
        float suspiciousThreshold,
        int maxRows = 30)
    {
        int totalFiles = batch.Entries.Count + batch.Failures.Count;
        int cheatCount = batch.Entries.Count(e => e.ModelResult.ReplayProbability >= cheatThreshold);
        int suspiciousCount = batch.Entries.Count(e =>
            e.ModelResult.ReplayProbability >= suspiciousThreshold &&
            e.ModelResult.ReplayProbability < cheatThreshold);
        int legitCount = batch.Entries.Count - cheatCount - suspiciousCount;

        double throughput = batch.TotalElapsed.TotalSeconds > 0
            ? batch.Entries.Count / batch.TotalElapsed.TotalSeconds
            : 0;
        double avgLatencyMs = batch.Entries.Count > 0
            ? batch.Entries.Average(e => e.ElapsedMs)
            : 0;

        Table kpi = new Table()
            .Border(TableBorder.Rounded)
            .BorderStyle(new Style(Color.Grey35))
            .Title("[bold cyan1]Batch Inference Overview[/]")
            .AddColumns(
                new TableColumn("[grey]Discovered[/]").RightAligned(),
                new TableColumn("[grey]Analyzed[/]").RightAligned(),
                new TableColumn("[grey]Skipped[/]").RightAligned(),
                new TableColumn("[indianred1]Cheat[/]").RightAligned(),
                new TableColumn("[gold1]Suspicious[/]").RightAligned(),
                new TableColumn("[springgreen2]Legit[/]").RightAligned(),
                new TableColumn("[grey]Elapsed[/]").RightAligned(),
                new TableColumn("[grey]Throughput[/]").RightAligned(),
                new TableColumn("[grey]Avg Latency[/]").RightAligned());

        kpi.AddRow(
            $"[white]{totalFiles}[/]",
            $"[white bold]{batch.Entries.Count}[/]",
            batch.Failures.Count > 0 ? $"[gold1]{batch.Failures.Count}[/]" : "[grey]0[/]",
            $"[indianred1 bold]{cheatCount}[/]",
            $"[gold1 bold]{suspiciousCount}[/]",
            $"[springgreen2 bold]{legitCount}[/]",
            $"[white]{ConsoleTheme.FormatDuration(batch.TotalElapsed)}[/]",
            $"[cyan1]{throughput:F1} /s[/]",
            $"[white]{avgLatencyMs:F1} ms[/]");

        AnsiConsole.Write(kpi);

        if (batch.Entries.Count > 0)
        {
            AnsiConsole.WriteLine();
            int shown = Math.Min(maxRows, batch.Entries.Count);
            string title = batch.Entries.Count > maxRows
                ? $"[bold]Top {shown} of {batch.Entries.Count} Replays (sorted by cheat probability)[/]"
                : $"[bold]Analyzed Replays ({batch.Entries.Count}, sorted by cheat probability)[/]";

            Table table = new Table()
                .Border(TableBorder.Rounded)
                .BorderStyle(new Style(Color.Grey35))
                .Title(title)
                .AddColumns(
                    new TableColumn("[grey]#[/]").RightAligned(),
                    new TableColumn("[grey]Verdict[/]").Centered(),
                    new TableColumn("[grey]Replay[/]"),
                    new TableColumn("[grey]Mods[/]").Centered(),
                    new TableColumn("[grey]Length[/]").RightAligned(),
                    new TableColumn("[grey]Cheat Prob[/]").RightAligned(),
                    new TableColumn("[grey]Score[/]"),
                    new TableColumn("[grey]Peak Win[/]").RightAligned(),
                    new TableColumn("[grey]Wins[/]").RightAligned(),
                    new TableColumn("[grey]Time[/]").RightAligned());

            for (int i = 0; i < shown; i++)
            {
                ReplayInferenceEntry item = batch.Entries[i];
                AntiCheatModelResult r = item.ModelResult;
                float prob = r.ReplayProbability;
                float peakWin = r.Segments.Length > 0 ? r.Segments.Max() : 0f;
                string color = ConsoleTheme.GetProbabilityColor(prob, cheatThreshold, suspiciousThreshold);

                table.AddRow(
                    $"[grey]{i + 1}[/]",
                    ConsoleTheme.FormatCompactVerdict(prob, cheatThreshold, suspiciousThreshold),
                    $"[white]{Markup.Escape(ConsoleTheme.Truncate(item.FileName, 44))}[/]",
                    $"[cyan1]{Markup.Escape(ConsoleTheme.FormatMods(item.Mods))}[/]",
                    $"[grey]{ConsoleTheme.FormatTimestampMs(item.DurationMs)}[/]",
                    ConsoleTheme.FormatProbability(prob, cheatThreshold, suspiciousThreshold),
                    ConsoleTheme.RenderBar(prob, 12, color),
                    ConsoleTheme.FormatProbability(peakWin, cheatThreshold, suspiciousThreshold),
                    $"[grey]{r.Segments.Length}[/]",
                    $"[grey]{item.ElapsedMs:F0} ms[/]");
            }

            AnsiConsole.Write(table);
        }

        if (batch.Failures.Count > 0)
        {
            AnsiConsole.WriteLine();
            RenderFailuresTable(batch.Failures);
        }
    }

    static void RenderTimelinePanel(
        AntiCheatModelResult r,
        int durationMs,
        float cheatThreshold,
        float suspiciousThreshold)
    {
        const int maxBarCells = 64;
        int n = r.Segments.Length;
        int cells = Math.Min(n, maxBarCells);

        StringBuilder strip = new();
        for (int c = 0; c < cells; c++)
        {
            int startIdx = (int)((long)c * n / cells);
            int endIdx = Math.Max(startIdx + 1, (int)((long)(c + 1) * n / cells));

            float bucketMax = 0f;
            for (int idx = startIdx; idx < endIdx && idx < n; idx++)
                if (r.Segments[idx] > bucketMax)
                    bucketMax = r.Segments[idx];

            strip.Append(GetHeatBlock(bucketMax, cheatThreshold, suspiciousThreshold));
        }

        string startLabel = r.SegmentStartMs.Length > 0 ? ConsoleTheme.FormatTimestampMs(r.SegmentStartMs[0]) : "00:00";
        string endLabel = r.SegmentEndMs.Length > 0 ? ConsoleTheme.FormatTimestampMs(r.SegmentEndMs[^1]) : ConsoleTheme.FormatTimestampMs(durationMs);

        string content =
            $"[grey]{startLabel}[/] {strip} [grey]{endLabel}[/]\n" +
            $"[grey]Legend:[/] [springgreen2]░[/] <15%  [springgreen2]▒[/] 15–{suspiciousThreshold * 100f:F1}%  [gold1]▓[/] {suspiciousThreshold * 100f:F1}–{cheatThreshold * 100f:F2}%  [indianred1]█[/] ≥{cheatThreshold * 100f:F2}%";

        Panel timelinePanel = new Panel(new Markup(content))
            .Header("[bold cyan1] Chronological Suspicion Timeline [/]")
            .Border(BoxBorder.Rounded)
            .BorderStyle(new Style(Color.Grey35));

        AnsiConsole.Write(timelinePanel);
    }

    static void RenderWindowTable(
        AntiCheatModelResult r,
        float cheatThreshold,
        float suspiciousThreshold,
        bool showAllWindows)
    {
        const int defaultTopWindows = 12;
        int total = r.Segments.Length;
        bool condensed = !showAllWindows && total > defaultTopWindows;

        IEnumerable<int> indices;
        string title;

        if (condensed)
        {
            indices = Enumerable.Range(0, total)
                .OrderByDescending(i => i < r.SegmentAttentionWeights.Length ? r.SegmentAttentionWeights[i] : r.Segments[i])
                .ThenByDescending(i => r.Segments[i])
                .Take(defaultTopWindows)
                .OrderBy(i => i);

            title = $"[bold]Top {defaultTopWindows} Most-Attended Windows (of {total} total)[/]";
        }
        else
        {
            indices = Enumerable.Range(0, total);
            title = $"[bold]Window Breakdown ({total} windows)[/]";
        }

        Table table = new Table()
            .Border(TableBorder.Rounded)
            .BorderStyle(new Style(Color.Grey35))
            .Title(title)
            .AddColumns(
                new TableColumn("[grey]Win[/]").RightAligned(),
                new TableColumn("[grey]Timestamp[/]").Centered(),
                new TableColumn("[grey]Cheat Prob[/]").RightAligned(),
                new TableColumn("[grey]Risk[/]"),
                new TableColumn("[grey]MIL Weight[/]").RightAligned(),
                new TableColumn("[grey]Influence[/]"),
                new TableColumn("[grey]Logit[/]").RightAligned());

        float maxAttn = r.SegmentAttentionWeights.Length > 0 ? Math.Max(1e-4f, r.SegmentAttentionWeights.Max()) : 1f;

        foreach (int j in indices)
        {
            float segProb = r.Segments[j];
            float attn = j < r.SegmentAttentionWeights.Length ? r.SegmentAttentionWeights[j] : 0f;
            float logit = j < r.SegmentLogits.Length ? r.SegmentLogits[j] : 0f;
            string probColor = ConsoleTheme.GetProbabilityColor(segProb, cheatThreshold, suspiciousThreshold);

            table.AddRow(
                $"[cyan1]W{j:00}[/]",
                $"[grey]{FormatWindowRange(r, j)}[/]",
                ConsoleTheme.FormatProbability(segProb, cheatThreshold, suspiciousThreshold),
                ConsoleTheme.RenderBar(segProb, 14, probColor),
                $"[white]{attn * 100f,5:F1}%[/]",
                ConsoleTheme.RenderBar(attn / maxAttn, 12, "deepskyblue1"),
                $"[grey]{logit:+0.00;-0.00;0.00}[/]");
        }

        AnsiConsole.Write(table);
    }

    static void RenderFailuresTable(IReadOnlyList<ReplayInferenceFailure> failures)
    {
        const int maxFailures = 10;
        int shown = Math.Min(maxFailures, failures.Count);

        Table table = new Table()
            .Border(TableBorder.Rounded)
            .BorderStyle(new Style(Color.Gold1))
            .Title($"[gold1 bold]Skipped / Invalid Replays ({failures.Count})[/]")
            .AddColumns("[grey]Replay[/]", "[grey]Reason[/]");

        for (int i = 0; i < shown; i++)
        {
            table.AddRow(
                $"[white]{Markup.Escape(ConsoleTheme.Truncate(failures[i].FileName, 48))}[/]",
                $"[gold1]{Markup.Escape(failures[i].Reason)}[/]");
        }

        if (failures.Count > maxFailures)
            table.AddRow($"[grey]... and {failures.Count - maxFailures} more[/]", string.Empty);

        AnsiConsole.Write(table);
    }

    static string FormatWindowRange(AntiCheatModelResult r, int index)
    {
        if (index < 0 || index >= r.SegmentStartMs.Length || index >= r.SegmentEndMs.Length)
            return "--:-- – --:--";

        return $"{ConsoleTheme.FormatTimestampMs(r.SegmentStartMs[index])}–{ConsoleTheme.FormatTimestampMs(r.SegmentEndMs[index])}";
    }

    static string GetHeatBlock(float prob, float cheatThreshold, float suspiciousThreshold)
    {
        if (prob >= cheatThreshold)
            return "[indianred1]█[/]";

        if (prob >= suspiciousThreshold)
            return "[gold1]▓[/]";

        if (prob >= 0.15f)
            return "[springgreen2]▒[/]";

        return "[grey42]░[/]";
    }
}

