using osuVendetta.Core.Anticheat.Data;
using osuVendetta.Core.Replays.Data;
using TorchSharp;
using TorchSharp.Modules;

namespace osuVendetta.Core.AntiCheat;

public interface IAntiCheatModel : IDisposable
{
    AntiCheatModelConfig Config { get; }
    DeviceType Device { get; }
    int MaxBatchSize { get; }

    void SetDevice(DeviceType device);

    /// <summary>
    /// Runs full-replay inference (eval mode, no_grad) and returns calibrated probabilities.
    /// </summary>
    AntiCheatModelResult RunInference(ReplayTokens tokens);

    /// <summary>
    /// Runs a batched multi-replay forward pass for MIL training and validation.
    /// </summary>
    ModelBatchOutput ForwardBatch(ModelBatchInput input, bool isTraining);

    void Load(BinaryReader reader);
    void Save(BinaryWriter writer);
    void Reset();

    IEnumerable<Parameter> GetParameters();
}
