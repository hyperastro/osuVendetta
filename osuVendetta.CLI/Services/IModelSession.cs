using osuVendetta.Core.AntiCheat;
using TorchSharp;

namespace osuVendetta.CLI.Services;

public interface IModelSession
{
    IAntiCheatModel Model { get; }
    DeviceType Device { get; }
    string DeviceStatusMessage { get; }
    string ModelVersion { get; }
    long ParameterCount { get; }
    string? LoadedModelPath { get; }
    bool HasLoadedWeights { get; }
    string? LastLoadError { get; }

    bool TryLoadWeights(string path, out string? errorMessage);
    bool ReloadConfiguredWeights(out string? errorMessage);
    void MarkWeightsUpdated(string? sourcePath);
    void RestoreConsoleTitle();
}

