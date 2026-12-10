using OsuParsers.Enums;
using osuVendetta.CLI.Services;
using Spectre.Console;
using Spectre.Console.Rendering;
using System.Globalization;

namespace osuVendetta.CLI.UI;

/// <summary>
/// Shared styling, formatting, and layout primitives for osu!Vendetta console views.
/// </summary>
public static class ConsoleTheme
{
    public static readonly Color Accent = Color.Cyan1;
    public static readonly Color Secondary = Color.DeepSkyBlue1;
    public static readonly Color Muted = Color.Grey62;
    public static readonly Color Success = Color.SpringGreen2;
    public static readonly Color Warning = Color.Gold1;
    public static readonly Color Danger = Color.IndianRed1;

    public static void RenderPageHeader(string title, IModelSession session, string? subtitle = null)
    {
        Rule rule = new Rule($"[bold cyan1]osu!Vendetta[/] [grey]•[/] [bold white]{Markup.Escape(title)}[/]")
        {
            Justification = Justify.Left,
            Style = new Style(Color.Grey35)
        };

        AnsiConsole.Write(rule);
        AnsiConsole.Write(BuildSessionStrip(session, subtitle));
        AnsiConsole.WriteLine();
    }

    public static IRenderable BuildSessionStrip(IModelSession session, string? subtitle = null)
    {
        string deviceMarkup = session.Device == TorchSharp.DeviceType.CUDA
            ? $"[springgreen2 bold]{session.Device}[/]"
            : $"[gold1 bold]{session.Device}[/]";

        string weightsMarkup;
        if (session.HasLoadedWeights)
        {
            float temp = session.Model.Temperature;
            string tempTag = MathF.Abs(temp - 1.0f) > 1e-3f ? $" [grey](T={temp:F2})[/]" : string.Empty;
            weightsMarkup = $"[springgreen2]{Markup.Escape(Path.GetFileName(session.LoadedModelPath!))}[/]{tempTag}";
        }
        else if (!string.IsNullOrEmpty(session.LastLoadError))
        {
            weightsMarkup = $"[indianred1]Load failed[/]";
        }
        else
        {
            weightsMarkup = "[gold1]Untrained (no weights loaded)[/]";
        }

        string paramText = FormatCompactCount(session.ParameterCount);

        string line =
            $"[grey]Model:[/] [white bold]{Markup.Escape(session.ModelVersion)}[/] [grey]({paramText} params)[/]  " +
            $"[grey]|[/]  [grey]Device:[/] {deviceMarkup}  " +
            $"[grey]|[/]  [grey]Weights:[/] {weightsMarkup}";

        if (!string.IsNullOrWhiteSpace(subtitle))
            line += $"\n[grey]{Markup.Escape(subtitle)}[/]";

        return new Markup(line);
    }

    public static void RenderUntrainedWarningIfNeeded(IModelSession session)
    {
        if (session.HasLoadedWeights)
            return;

        string message = string.IsNullOrEmpty(session.LastLoadError)
            ? "No model checkpoint is loaded. Predictions will come from randomly initialized weights.\nYou can load a weights (.bin) file now, configure it in Settings, or train a model first."
            : $"{Markup.Escape(session.LastLoadError)}\nPredictions will come from randomly initialized weights until a valid checkpoint is loaded.";

        Panel warningPanel = new Panel(new Markup($"[gold1]{message}[/]"))
            .Header("[gold1 bold] Warning: Untrained Weights [/]")
            .Border(BoxBorder.Rounded)
            .BorderStyle(new Style(Color.Gold1));

        AnsiConsole.Write(warningPanel);
        AnsiConsole.WriteLine();
    }

    public static string FormatVerdictBadge(float probability, float cheatThreshold = 0.50f, float suspiciousThreshold = 0.30f)
    {
        if (probability >= cheatThreshold)
            return "[white on indianred1 bold] CHEAT [/]";

        if (probability >= suspiciousThreshold)
            return "[black on gold1 bold] SUSPICIOUS [/]";

        return "[black on springgreen2 bold] LEGIT [/]";
    }

    public static string FormatCompactVerdict(float probability, float cheatThreshold = 0.50f, float suspiciousThreshold = 0.30f)
    {
        if (probability >= cheatThreshold)
            return "[indianred1 bold]CHEAT[/]";

        if (probability >= suspiciousThreshold)
            return "[gold1 bold]SUSP [/]";

        return "[springgreen2 bold]LEGIT[/]";
    }

    public static string GetProbabilityColor(float probability, float cheatThreshold = 0.50f, float suspiciousThreshold = 0.30f)
    {
        if (probability >= cheatThreshold)
            return "indianred1";

        if (probability >= suspiciousThreshold)
            return "gold1";

        return "springgreen2";
    }

    public static string FormatProbability(float probability, float cheatThreshold = 0.50f, float suspiciousThreshold = 0.30f)
    {
        string color = GetProbabilityColor(probability, cheatThreshold, suspiciousThreshold);
        return $"[{color} bold]{probability * 100f,6:F2}%[/]";
    }

    public static string RenderBar(double fraction, int width, string fillColor = "cyan1", string emptyColor = "grey27")
    {
        double clamped = Math.Clamp(fraction, 0.0, 1.0);
        int filled = (int)Math.Round(clamped * width);
        int empty = Math.Max(0, width - filled);

        string filledPart = filled > 0 ? $"[{fillColor}]{new string('█', filled)}[/]" : string.Empty;
        string emptyPart = empty > 0 ? $"[{emptyColor}]{new string('░', empty)}[/]" : string.Empty;

        return filledPart + emptyPart;
    }

    public static string FormatDelta(float current, float previous, bool higherIsBetter = true, string format = "F4", float scale = 1f)
    {
        float delta = (current - previous) * scale;
        if (MathF.Abs(delta) < 1e-5f)
            return "[grey]• 0[/]";

        bool isImproved = higherIsBetter ? delta > 0 : delta < 0;
        string color = isImproved ? "springgreen2" : "indianred1";
        string arrow = delta > 0 ? "▲" : "▼";
        string sign = delta > 0 ? "+" : string.Empty;

        return $"[{color}]{arrow} {sign}{delta.ToString(format, CultureInfo.InvariantCulture)}[/]";
    }

    public static string FormatDuration(TimeSpan duration)
    {
        if (duration.TotalHours >= 1)
            return $"{(int)duration.TotalHours}h {duration.Minutes:00}m {duration.Seconds:00}s";

        if (duration.TotalMinutes >= 1)
            return $"{duration.Minutes}m {duration.Seconds:00}s";

        if (duration.TotalSeconds >= 10)
            return $"{duration.TotalSeconds:F1}s";

        return $"{duration.TotalSeconds:F2}s";
    }

    public static string FormatTimestampMs(int ms)
    {
        if (ms < 0)
            ms = 0;

        TimeSpan ts = TimeSpan.FromMilliseconds(ms);
        return ts.TotalHours >= 1
            ? $"{(int)ts.TotalHours}:{ts.Minutes:00}:{ts.Seconds:00}"
            : $"{ts.Minutes:00}:{ts.Seconds:00}";
    }

    public static string FormatMods(Mods mods)
    {
        if (mods == Mods.None)
            return "NM";

        List<string> tags = [];
        if ((mods & Mods.Hidden) != 0) tags.Add("HD");
        if ((mods & Mods.HardRock) != 0) tags.Add("HR");
        if ((mods & Mods.Nightcore) != 0) tags.Add("NC");
        else if ((mods & Mods.DoubleTime) != 0) tags.Add("DT");
        if ((mods & Mods.HalfTime) != 0) tags.Add("HT");
        if ((mods & Mods.Easy) != 0) tags.Add("EZ");
        if ((mods & Mods.Flashlight) != 0) tags.Add("FL");
        if ((mods & Mods.NoFail) != 0) tags.Add("NF");
        if ((mods & Mods.SuddenDeath) != 0) tags.Add("SD");
        if ((mods & Mods.Perfect) != 0) tags.Add("PF");
        if ((mods & Mods.SpunOut) != 0) tags.Add("SO");
        if ((mods & Mods.Relax) != 0) tags.Add("RX");
        if ((mods & Mods.Relax2) != 0) tags.Add("AP");

        return tags.Count > 0 ? string.Join(string.Empty, tags) : mods.ToString();
    }

    public static string FormatCompactCount(long value)
    {
        if (value >= 1_000_000)
            return $"{value / 1_000_000.0:F2}M";

        if (value >= 1_000)
            return $"{value / 1_000.0:F1}K";

        return value.ToString(CultureInfo.InvariantCulture);
    }

    public static string FormatBytes(long bytes)
    {
        string[] units = ["B", "KB", "MB", "GB"];
        double size = bytes;
        int unit = 0;

        while (size >= 1024 && unit < units.Length - 1)
        {
            size /= 1024;
            unit++;
        }

        return $"{size:F2} {units[unit]}";
    }

    public static string Truncate(string text, int maxLength)
    {
        if (text.Length <= maxLength)
            return text;

        return maxLength <= 3 ? text[..maxLength] : text[..(maxLength - 3)] + "...";
    }

    public static void WaitForReturn(string prompt = "Press Enter to return...")
    {
        AnsiConsole.WriteLine();
        AnsiConsole.MarkupLine($"[grey]{Markup.Escape(prompt)}[/]");
        Console.ReadLine();
    }
}

