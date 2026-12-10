using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using osuVendetta.Core.Anticheat.Data;
using osuVendetta.Core.AntiCheat;
using osuVendetta.Core.Replays;
using osuVendetta.Core.Replays.Data;
using osuVendetta.Core.Utility;
using osuVendetta.OsuApi;
using osuVendetta.OsuApi.Data;
using osuVendetta.ScoreWatcher.Config;
using System.Text;
using TorchSharp;

namespace osuVendetta.ScoreWatcher.Services;

internal class ScoreWatcherService : IHostedService
{
    readonly IHostApplicationLifetime _lifetime;
    readonly IOsuApiClient _osuApi;
    readonly ILogger _logger;
    readonly IAntiCheatModel _antiCheatModel;
    readonly IReplayProcessor _replayProcessor;
    readonly IDiscordWebhookService _discordWebhookService;

    readonly ScoreWatcherOptions _scoreWatcherOptions;
    readonly OsuApiOptions _osuApiOptions;

    string _lastApiScoreCursor;

    public ScoreWatcherService(
        IHostApplicationLifetime lifetime,
        IOsuApiClient osuApi,
        IConfiguration config,
        IAntiCheatModel antiCheatModel,
        IReplayProcessor replayProcessor,
        IDiscordWebhookService discordWebhookService,
        ILogger<ScoreWatcherService> logger)
    {
        _lifetime = lifetime;
        _osuApi = osuApi;
        _logger = logger;
        _antiCheatModel = antiCheatModel;
        _replayProcessor = replayProcessor;
        _lastApiScoreCursor = string.Empty;
        _discordWebhookService = discordWebhookService;

        _scoreWatcherOptions = config.GetSection(ScoreWatcherOptions.ScoreWatcher)
                                     .Get<ScoreWatcherOptions>()
                                     ?? throw new ArgumentNullException(nameof(ScoreWatcherOptions));

        _osuApiOptions = config.GetSection(OsuApiOptions.OsuApi)
                               .Get<OsuApiOptions>()
                               ?? throw new ArgumentNullException(nameof(OsuApiOptions));

        ValidateSettings();
    }

    public Task StartAsync(CancellationToken cancellationToken)
    {
        DeviceType device = TorchDeviceHelper.GetConfiguredDevice(out string statusMessage);
        _logger.LogInformation("Model: {Version} | {Status}", _antiCheatModel.Config.Version, statusMessage);
        _antiCheatModel.SetDevice(device);

        using FileStream modelStream = File.OpenRead(_scoreWatcherOptions.ModelPath);
        using BinaryReader modelReader = new BinaryReader(modelStream);
        _antiCheatModel.Load(modelReader);

        _logger.LogInformation(
            "Loaded weights '{ModelPath}' (Temp: {Temp:F3}, Bias: {Bias:+0.000;-0.000;0.000} | ReportThreshold: {Threshold:F4} ({ThresholdPct:F2}%) | MinFrames: {MinFrames})",
            _scoreWatcherOptions.ModelPath,
            _antiCheatModel.Temperature,
            _antiCheatModel.LogitBias,
            _scoreWatcherOptions.ReportThreshold,
            _scoreWatcherOptions.ReportThreshold * 100f,
            _scoreWatcherOptions.MinFramesToAnalyze);

        _lifetime.ApplicationStarted.Register(() => _ = RunAsync(_lifetime.ApplicationStopping));
        return Task.CompletedTask;
    }

    public Task StopAsync(CancellationToken cancellationToken)
    {
        _logger.LogInformation("Exiting...");
        return Task.CompletedTask;
    }

    async Task RunAsync(CancellationToken cancellationToken)
    {
        if (!await HandleAuth(_osuApiOptions.ClientToken, _osuApiOptions.ClientId, cancellationToken))
        {
            _logger.LogError("Failed to authenticate");
            _lifetime.StopApplication();
            return;
        }

        _logger.LogInformation("Starting score watch");

        while (!cancellationToken.IsCancellationRequested)
        {
            List<Score> scoresToProcess = await GetScoresToProcess(cancellationToken);

            if (scoresToProcess.Count == 0)
            {
                _logger.LogDebug($"No scores found, pausing {_scoreWatcherOptions.DelayIfNoScoresMs} ms");
                await Task.Delay(_scoreWatcherOptions.DelayIfNoScoresMs, cancellationToken);
            }

            await ProcessScores(scoresToProcess, cancellationToken);
        }
    }

    async Task<List<Score>> GetScoresToProcess(CancellationToken cancellationToken)
    {
        List<Score> scoresToProcess = new(_scoreWatcherOptions.ScoresToCache);
        OsuScores? scores = await _osuApi.GetScoresAsync(_lastApiScoreCursor, cancellationToken);

        if (scores is null)
            return scoresToProcess;

        _logger.LogDebug($"{scores.scores.Length} scores found, caching up to {_scoreWatcherOptions.ScoresToCache} replays...");

        _lastApiScoreCursor = scores.cursor_string;

        for (int i = 0; i < scores.scores.Length && scoresToProcess.Count < _scoreWatcherOptions.ScoresToCache; i++)
            if (scores.scores[i].has_replay)
                scoresToProcess.Add(scores.scores[i]);

        _logger.LogInformation($"Found {scoresToProcess.Count} (Max: {_scoreWatcherOptions.ScoresToCache}) scores with replays");

        return scoresToProcess;
    }

    async Task ProcessScores(List<Score> scores, CancellationToken cancellationToken)
    {
        for (int i = 0; i < scores.Count; i++)
        {
            Score score = scores[i];
            using Stream? replayDownloadStream = await _osuApi.GetReplayAsync((ulong)score.id, cancellationToken);

            if (replayDownloadStream is null)
            {
                _logger.LogWarning($"Failed to get replay for score {score.id}");
                continue;
            }

            using MemoryStream replayStream = new MemoryStream();
            await replayDownloadStream.CopyToAsync(replayStream, cancellationToken);
            replayStream.Seek(0, SeekOrigin.Begin);

            try
            {
                _logger.LogInformation($"Processing score {score.id}");

                if (_replayProcessor.TryCreateTokens(replayStream, out ReplayTokens? tokens, out ReplayValidationResult validation, rejectAutoMods: true) && tokens is not null)
                {
                    if (_scoreWatcherOptions.MinFramesToAnalyze > 0 && tokens.RawFrames.Length < _scoreWatcherOptions.MinFramesToAnalyze)
                    {
                        _logger.LogDebug(
                            "Skipping score {ScoreId}: too few gameplay frames ({Frames} < {MinFrames})",
                            score.id,
                            tokens.RawFrames.Length,
                            _scoreWatcherOptions.MinFramesToAnalyze);
                    }
                    else
                    {
                        AntiCheatModelResult inferenceResult = _antiCheatModel.RunInference(tokens);
                        await ProcessScoreResult(score, inferenceResult);
                    }
                }
                else
                {
                    _logger.LogDebug($"Skipping score {score.id}: {validation.ValidationError}");
                }

                _logger.LogInformation($"Waiting {_scoreWatcherOptions.DelayBetweenDownloadsMs} ms before next download");
                await Task.Delay(_scoreWatcherOptions.DelayBetweenDownloadsMs, cancellationToken);
            }
            catch (Exception ex)
            {
                _logger.LogError($"Failed to process score {scores[i].id}: {ex}");

                byte[] data = replayStream.ToArray();
                if (data.Length > 0)
                {
                    string textForm = Encoding.UTF8.GetString(data);
                    if (!string.IsNullOrEmpty(textForm))
                        _logger.LogError($"Extra info: {textForm}");
                }
            }
        }
    }

    async Task ProcessScoreResult(Score score, AntiCheatModelResult result)
    {
        float replayProbability = result.ReplayProbability;
        _logger.LogInformation($"Score {score.id} has replay cheat probability of {replayProbability * 100f:F2} %");

        if (replayProbability < _scoreWatcherOptions.ReportThreshold)
            return;

        await ReportScore(score, replayProbability, result.Segments);
    }

    async Task ReportScore(Score score, float replayProbability, float[] probabilities)
    {
        _logger.LogInformation($"Reporting score {score.id}");

        await _discordWebhookService.PostReplayReport(new Data.WebhookOsuReport
        {
            ScoreId = score.id,
            Class = Core.IO.Dataset.ReplayDatasetClass.Relax,
            DateTime = score.ended_at,
            Length = score.ended_at - (score.started_at ?? score.ended_at),
            PlayerId = score.user_id.ToString(),
            AverageProbability = replayProbability,
            Probabilities = probabilities
        });
    }

    async Task<bool> HandleAuth(string clientSecret, int clientId, CancellationToken cancellationToken)
    {
        bool authStatus = await _osuApi.AuthenticateAnonymousAsync(clientId, clientSecret, cancellationToken);

        if (!authStatus)
        {
            _logger.LogError("Failed to authenticate");
            _lifetime.StopApplication();
            return false;
        }

        return true;
    }

    void ValidateSettings()
    {
        if (string.IsNullOrEmpty(_osuApiOptions.ClientToken))
            throw new ArgumentNullException(nameof(_osuApiOptions.ClientToken), "Cannot be null or empty");

        if (_osuApiOptions.ClientId <= 0)
            throw new ArgumentOutOfRangeException(nameof(_osuApiOptions.ClientId), "Cannot be <= 0");

        if (_scoreWatcherOptions.ScoresToCache <= 0)
            throw new ArgumentOutOfRangeException(nameof(_scoreWatcherOptions.ScoresToCache), "Cannot be <= 0");

        if (_scoreWatcherOptions.DelayIfNoScoresMs <= 0)
            throw new ArgumentOutOfRangeException(nameof(_scoreWatcherOptions.DelayIfNoScoresMs), "Cannot be <= 0");

        if (_scoreWatcherOptions.DelayBetweenDownloadsMs <= 0)
            throw new ArgumentOutOfRangeException(nameof(_scoreWatcherOptions.DelayBetweenDownloadsMs), "Cannot be <= 0");

        if (!float.IsFinite(_scoreWatcherOptions.ReportThreshold) || _scoreWatcherOptions.ReportThreshold <= 0f || _scoreWatcherOptions.ReportThreshold > 1f)
            throw new ArgumentOutOfRangeException(nameof(_scoreWatcherOptions.ReportThreshold), "Must be within (0, 1]");

        if (_scoreWatcherOptions.MinFramesToAnalyze < 0)
            throw new ArgumentOutOfRangeException(nameof(_scoreWatcherOptions.MinFramesToAnalyze), "Cannot be < 0");
    }
}
