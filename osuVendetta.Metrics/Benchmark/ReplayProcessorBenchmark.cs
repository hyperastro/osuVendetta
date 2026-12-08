using BenchmarkDotNet.Attributes;
using osuVendetta.CLI;
using osuVendetta.Core.Configuration;
using osuVendetta.Core.Replays;
using osuVendetta.Core.Replays.Data;
using osuVendetta.VendettaNet;

namespace osuVendetta.Metrics.Benchmark;

public class ReplayProcessorBenchmark
{
#nullable disable // See Setup()
    VendettaNetModel _antiCheatModel;
    ReplayProcessor _replayProcessor;
    FileStream _replayStream;
    CLIConfig _config;
#nullable enable

    [GlobalSetup]
    public void Setup()
    {
        _antiCheatModel = new VendettaNetModel();
        _replayProcessor = new ReplayProcessor(_antiCheatModel);
        _config = BaseConfig.Load<CLIConfig>();
    }

    [IterationSetup]
    public void IterationSetup()
    {
        string path = Path.Combine(_config.GlobalBenchmarkDir, "replay.osr");

        _replayStream?.Dispose();
        _replayStream = File.OpenRead(path);
    }

    [GlobalCleanup]
    public void Cleanup()
    {
        _replayStream.Dispose();
        _antiCheatModel.Dispose();
    }

    [Benchmark]
    public ReplayValidationResult ValidateReplay()
    {
        return _replayProcessor.IsValidReplay(_replayStream);
    }

    [Benchmark]
    public ReplayTokens CreateTokensParallel()
    {
        return _replayProcessor.CreateTokensParallel(_replayStream);
    }
}
