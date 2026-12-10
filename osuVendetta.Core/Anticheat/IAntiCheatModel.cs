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

    /// <summary>
    /// Learned post-training temperature scalar applied to replay logits prior to sigmoid (1.0 = unscaled).
    /// Persisted inside model checkpoints via Save/Load.
    /// </summary>
    float Temperature { get; }

    /// <summary>
    /// Learned post-training Platt calibration bias added to replay logits prior to temperature scaling (0.0 = unshifted).
    /// Persisted inside model checkpoints via Save/Load.
    /// </summary>
    float LogitBias => 0f;

    void SetDevice(DeviceType device);
    void SetTemperature(float temperature);
    void SetCalibration(float temperature, float logitBias) => SetTemperature(temperature);

    /// <summary>
    /// Runs full-replay inference (eval mode, no_grad) using Config.UseTtaByDefault and returns calibrated probabilities.
    /// </summary>
    AntiCheatModelResult RunInference(ReplayTokens tokens);

    /// <summary>
    /// Runs full-replay inference (eval mode, no_grad) with explicit control over Test-Time Augmentation (TTA).
    /// </summary>
    AntiCheatModelResult RunInference(ReplayTokens tokens, bool useTta);

    /// <summary>
    /// Runs batched full-replay inference across multiple replays in parallel on CPU + batched on GPU.
    /// </summary>
    AntiCheatModelResult[] RunInferenceBatch(IReadOnlyList<ReplayTokens> replays, bool useTta);

    /// <summary>
    /// Runs batched full-replay inference using Config.UseTtaByDefault.
    /// </summary>
    AntiCheatModelResult[] RunInferenceBatch(IReadOnlyList<ReplayTokens> replays) =>
        RunInferenceBatch(replays, Config.UseTtaByDefault);

    /// <summary>
    /// Runs a batched multi-replay forward pass for MIL training and validation.
    /// </summary>
    ModelBatchOutput ForwardBatch(ModelBatchInput input, bool isTraining);

    void Load(BinaryReader reader);
    void Save(BinaryWriter writer);
    void Reset();

    IEnumerable<Parameter> GetParameters();
    IEnumerable<(string Name, Parameter Parameter)> GetNamedParameters() =>
        GetParameters().Select((p, idx) => ($"param_{idx}", p));
}
