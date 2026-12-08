using Microsoft.Extensions.Hosting;
using osuVendetta.CLI.UI;
using osuVendetta.Core.AntiCheat;
using osuVendetta.Core.Configuration;
using osuVendetta.Core.Utility;
using TorchSharp;

namespace osuVendetta.CLI.Services;

/// <summary>
/// Manages the active TorchSharp device, model lifecycle, and loaded weights metadata.
/// </summary>
internal sealed class ModelSession : IModelSession, IHostedService
{
    public IAntiCheatModel Model { get; }
    public DeviceType Device { get; private set; } = DeviceType.CPU;
    public string DeviceStatusMessage { get; private set; } = "Initializing...";
    public string ModelVersion => Model.Config.Version.ToString();
    public long ParameterCount { get; private set; }
    public string? LoadedModelPath { get; private set; }
    public bool HasLoadedWeights => !string.IsNullOrEmpty(LoadedModelPath);
    public string? LastLoadError { get; private set; }

    public ModelSession(IAntiCheatModel model)
    {
        Model = model;
    }

    public Task StartAsync(CancellationToken cancellationToken)
    {
        Device = TorchDeviceHelper.GetConfiguredDevice(out string statusMessage);
        DeviceStatusMessage = statusMessage;

        Model.SetDevice(Device);
        ParameterCount = ComputeParameterCount();

        ReloadConfiguredWeights(out _);
        RestoreConsoleTitle();

        return Task.CompletedTask;
    }

    public Task StopAsync(CancellationToken cancellationToken) => Task.CompletedTask;

    public bool TryLoadWeights(string path, out string? errorMessage)
    {
        errorMessage = null;
        string trimmed = ConsolePrompts.CleanPath(path);

        if (string.IsNullOrWhiteSpace(trimmed))
        {
            errorMessage = "Model path is empty.";
            LastLoadError = errorMessage;
            return false;
        }

        if (!ConsolePrompts.TryValidatePathSyntax(trimmed, out string? syntaxError))
        {
            errorMessage = $"Invalid model path '{trimmed}': {syntaxError}";
            LastLoadError = errorMessage;
            return false;
        }

        if (!File.Exists(trimmed))
        {
            errorMessage = $"Weights file not found: {trimmed}";
            LastLoadError = errorMessage;
            return false;
        }

        try
        {
            using FileStream modelStream = File.OpenRead(trimmed);
            using BinaryReader reader = new BinaryReader(modelStream);
            Model.Load(reader);

            LoadedModelPath = Path.GetFullPath(trimmed);
            LastLoadError = null;
            RestoreConsoleTitle();
            return true;
        }
        catch (Exception ex)
        {
            errorMessage = $"Failed to load weights '{trimmed}': {ex.Message}";
            LastLoadError = errorMessage;
            return false;
        }
    }

    public bool ReloadConfiguredWeights(out string? errorMessage)
    {
        CLIConfig config = BaseConfig.Load<CLIConfig>();

        if (string.IsNullOrWhiteSpace(config.ModelPath))
        {
            LoadedModelPath = null;
            LastLoadError = null;
            errorMessage = null;
            RestoreConsoleTitle();
            return false;
        }

        return TryLoadWeights(config.ModelPath, out errorMessage);
    }

    public void MarkWeightsUpdated(string? sourcePath)
    {
        LoadedModelPath = string.IsNullOrWhiteSpace(sourcePath) ? null : Path.GetFullPath(sourcePath);
        LastLoadError = null;
        RestoreConsoleTitle();
    }

    public void RestoreConsoleTitle()
    {
        if (!OperatingSystem.IsWindows())
            return;

        try
        {
            string weightsTag = HasLoadedWeights ? Path.GetFileName(LoadedModelPath) ?? "Loaded" : "Untrained";
            Console.Title = $"osu!Vendetta | {ModelVersion} | {Device} | {weightsTag}";
        }
        catch
        {
            // Ignore on redirected terminals
        }
    }

    long ComputeParameterCount()
    {
        long total = 0;
        foreach (var param in Model.GetParameters())
            total += param.numel();

        return total;
    }
}
