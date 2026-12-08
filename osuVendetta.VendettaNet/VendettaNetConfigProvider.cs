using osuVendetta.Core.Anticheat.Data;
using osuVendetta.Core.Replays;

namespace osuVendetta.VendettaNet;

public static class VendettaNetConfigProvider
{
    public static AntiCheatModelConfig CreateConfig(int outputSize = 1)
    {
        return new AntiCheatModelConfig
        {
            Version = new AntiCheatModelVersion
            {
                DisplayText = "VendettaNet",
                Major = 3,
                Minor = 0
            },

            InputSize = ReplayFeatureExtractor.FeatureCount,
            FeaturesPerStep = ReplayFeatureExtractor.FeatureCount,
            ModContextSize = ReplayFeatureExtractor.ModContextCount,
            HiddenSize = 128,
            LayerCount = 2,
            OutputSize = outputSize,
            Dropout = 0.25,

            StepsPerChunk = ReplayFeatureExtractor.DefaultWindowSize,
            WindowStride = ReplayFeatureExtractor.DefaultWindowStride,
            TrainBatchSize = 16,
            MaxWindowsPerReplayTrain = 16
        };
    }
}

