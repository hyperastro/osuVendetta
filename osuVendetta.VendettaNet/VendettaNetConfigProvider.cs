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
                Major = 5,
                Minor = 0
            },

            InputSize = ReplayFeatureExtractor.FeatureCount,
            FeaturesPerStep = ReplayFeatureExtractor.FeatureCount,
            ModContextSize = ReplayFeatureExtractor.ModContextCount,
            GlobalStatsSize = ReplayFeatureExtractor.GlobalStatsCount,
            HiddenSize = 128,
            LayerCount = 2,
            OutputSize = outputSize,
            Dropout = 0.25,

            StepsPerChunk = ReplayFeatureExtractor.DefaultWindowSize,
            WindowStride = ReplayFeatureExtractor.DefaultWindowStride,
            TrainBatchSize = 8,
            GradAccumSteps = 4,
            MaxWindowsPerReplayTrain = 32,
            Stage3ChunkSize = 128,
            Stage3ChunkStride = 64,
            UseTtaByDefault = true
        };
    }
}

