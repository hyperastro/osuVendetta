using System.Collections;

namespace osuVendetta.Core.IO.Dataset;

public class ReplayDatasetProvider : IReplayDatasetProvider
{
    public int TotalReplays => _indices is not null ? _indices.Length : _datasetArchive.Count;

    readonly DatasetArchive _datasetArchive;
    readonly bool _shuffle;
    readonly int[]? _indices;

    public ReplayDatasetProvider(DatasetArchive datasetArchive, bool shuffle, int[]? subsetIndices = null)
    {
        _datasetArchive = datasetArchive;
        _shuffle = shuffle;
        _indices = subsetIndices;
    }

    public ReplayDatasetEntry GetReplay(int index)
    {
        int archiveIndex = _indices is not null ? _indices[index] : index;
        return _datasetArchive[archiveIndex];
    }

    public DatasetEntryMetadata GetReplayMetadata(int index)
    {
        int archiveIndex = _indices is not null ? _indices[index] : index;
        return _datasetArchive.GetMetadata(archiveIndex);
    }

    public IEnumerator<ReplayDatasetEntry> GetEnumerator()
    {
        return new ReplayDatasetEnumerator(this, _shuffle);
    }

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
}
