using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.Logging;
using osuVendetta.ScoreWatcher.Config;
using osuVendetta.ScoreWatcher.Data;
using System.Globalization;
using System.Text;
using System.Text.Json;

namespace osuVendetta.ScoreWatcher.Services;
public interface IDiscordWebhookService
{
    Task PostAsync(string user, string content, string? footer = null);
    Task PostReplayReport(WebhookOsuReport report);
}

public class DiscordWebhookService : IDiscordWebhookService
{
    const int MaxDiscordContentLength = 1950;
    const int MaxSegmentsInSummary = 40;

    readonly DiscordWebhookOptions _webhookOptions;
    readonly HttpClient _httpClient;
    readonly ILogger<DiscordWebhookService>? _logger;

    public DiscordWebhookService(HttpClient httpClient, IConfiguration config, ILogger<DiscordWebhookService>? logger = null)
    {
        _httpClient = httpClient;
        _logger = logger;

        _webhookOptions = config.GetSection(DiscordWebhookOptions.DiscordWebhook)
                                .Get<DiscordWebhookOptions>()
                                ?? throw new ArgumentNullException(nameof(DiscordWebhookOptions));

        if (string.IsNullOrEmpty(_webhookOptions.WebhookUri))
            throw new ArgumentNullException(nameof(_webhookOptions.WebhookUri), "Webhook cannot be null or empty");
    }

    public async Task PostReplayReport(WebhookOsuReport report)
    {
        float[] segments = report.Probabilities ?? [];
        float peakSegment = segments.Length > 0 ? segments.Max() : 0f;
        string segmentSummary = FormatSegmentSummary(segments);

        string content =
            $"Player Id: {report.PlayerId}\n" +
            $"Date: {report.DateTime}\n" +
            $"Length: {report.Length:hh\\:mm\\:ss\\.ffff}\n" +
            $"Confidence: {report.AverageProbability * 100f:F2}% (Peak Window: {peakSegment * 100f:F2}%, {segments.Length} windows)\n" +
            $"\n" +
            $"Segment Probabilities:\n" +
            segmentSummary +
            $"\n\n" +
            $"Score: https://osu.ppy.sh/scores/{report.ScoreId}\n" +
            $"Replay: https://osu.ppy.sh/scores/{report.ScoreId}/download";

        if (content.Length > MaxDiscordContentLength)
            content = content[..(MaxDiscordContentLength - 3)] + "...";

        var payload = new
        {
            username = "ScoreWatcher",
            content
        };

        await PostAsync(payload);
    }

    static string FormatSegmentSummary(float[] segments)
    {
        if (segments.Length == 0)
            return "(none)";

        int count = Math.Min(segments.Length, MaxSegmentsInSummary);
        StringBuilder sb = new(count * 6);
        for (int i = 0; i < count; i++)
        {
            if (i > 0) sb.Append(", ");
            sb.Append((segments[i] * 100f).ToString("F1", CultureInfo.InvariantCulture));
            sb.Append('%');
        }

        if (segments.Length > count)
            sb.Append($" ... (+{segments.Length - count} more)");

        return sb.ToString();
    }

    public async Task PostAsync(string user, string content, string? footer = null)
    {
        var payload = new
        {
            username = user,
            content = content,
            footer = footer,
        };

        await PostAsync(payload);
    }

    async Task PostAsync(object message)
    {
        string json = JsonSerializer.Serialize(message);
        await PostAsync(json);
    }

    async Task PostAsync(string message)
    {
        using HttpRequestMessage request = new HttpRequestMessage(HttpMethod.Post, _webhookOptions.WebhookUri);
        request.Content = new StringContent(message, Encoding.UTF8, "application/json");

        using HttpResponseMessage response = await _httpClient.SendAsync(request);
        if (!response.IsSuccessStatusCode)
        {
            string body = await response.Content.ReadAsStringAsync();
            _logger?.LogWarning("Discord webhook request failed with HTTP {StatusCode}: {Body}", (int)response.StatusCode, body);
        }
    }
}
