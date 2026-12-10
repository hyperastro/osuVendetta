namespace osuVendetta.ScoreWatcher.Config;

internal class ScoreWatcherOptions
{
    public static readonly string ScoreWatcher = "ScoreWatcher";

    public int DelayIfNoScoresMs { get; set; }
    public int ScoresToCache { get; set; }
    public int DelayBetweenDownloadsMs { get; set; }
    public string ModelPath { get; set; } = "Data/model.best.bin";
    public float ReportThreshold { get; set; } = 0.95f;
    public int MinFramesToAnalyze { get; set; } = 256;
}
