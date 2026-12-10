using BenchmarkDotNet.Attributes;
using osuVendetta.CLI;
using osuVendetta.Core.Anticheat.Data;
using osuVendetta.Core.Configuration;
using osuVendetta.Core.Replays;
using osuVendetta.Core.Replays.Data;
using osuVendetta.Core.Utility;
using osuVendetta.VendettaNet;

namespace osuVendetta.Metrics.Benchmark;

public class ModelInferenceBenchmark
{
#nullable disable // See Setup()
    VendettaNetModel _antiCheatModel;
    ReplayProcessor _replayProcessor;
    ReplayTokens _replayTokens;
    CLIConfig _config;
#nullable enable

    [GlobalSetup]
    public void Setup()
    {
        _config = BaseConfig.Load<CLIConfig>();
        _antiCheatModel = new VendettaNetModel();
        _antiCheatModel.SetDevice(TorchDeviceHelper.GetConfiguredDevice());

        if (!string.IsNullOrEmpty(_config.ModelPath) && File.Exists(_config.ModelPath))
        {
            using FileStream modelStream = File.OpenRead(_config.ModelPath);
            using BinaryReader reader = new BinaryReader(modelStream);
            _antiCheatModel.Load(reader);
        }

        _replayProcessor = new ReplayProcessor(_antiCheatModel);

        string replayPath = Path.Combine(_config.GlobalBenchmarkDir, "replay.osr");
        using FileStream replayStream = File.OpenRead(replayPath);
        _replayTokens = _replayProcessor.CreateTokensParallel(replayStream);
    }

    [GlobalCleanup]
    public void Cleanup()
    {
        _antiCheatModel.Dispose();
    }

    [Benchmark]
    public AntiCheatModelResult RunInference()
    {
        return _antiCheatModel.RunInference(_replayTokens);
    }
}
