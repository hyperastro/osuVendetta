using System.Collections;

namespace osuVendetta.Core.IO.Dataset;

public interface IReplayDatasetProvider : IEnumerable<ReplayDatasetEntry>
{
    int TotalReplays { get; }

    ReplayDatasetEntry GetReplay(int index);
    DatasetEntryMetadata GetReplayMetadata(int index);
}
