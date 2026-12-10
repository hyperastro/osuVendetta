namespace osuVendetta.Core.IO.Dataset;

/// <summary>
/// Replay ground-truth class. Non-Normal classes represent cheated replays.
/// </summary>
public enum ReplayDatasetClass
{
    Normal = 0,
    Relax = 1,
    AimAssist = 2,
    Timewarp = 3,
    Macro = 4,
    OtherCheat = 5,
}
