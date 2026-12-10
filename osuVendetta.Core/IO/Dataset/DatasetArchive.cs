using OsuParsers.Enums;
using osuVendetta.Core.Replays;
using osuVendetta.Core.Replays.Data;
using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using System.Text;

namespace osuVendetta.Core.IO.Dataset;

public readonly record struct DatasetEntryMetadata(
    ReplayDatasetClass Class,
    Mods Mods,
    ulong PlayerHash,
    ulong BeatmapHash,
    int FrameCount);

public readonly record struct DatasetCreationSummary(
    int TotalWritten,
    int TotalSkipped,
    Dictionary<ReplayDatasetClass, int> CountsByClass);

/// <summary>
/// Memory-mapped binary archive v2 ("VDT2") storing sanitized <see cref="RawReplayFrame"/> arrays
/// plus per-replay header metadata (Class, Mods, PlayerHash, BeatmapHash).
/// Decoupled from feature extraction, window length, and scalers.
/// </summary>
public unsafe class DatasetArchive : IDisposable
{
    const uint ArchiveMagicV2 = 0x32544456; // "VDT2"
    const int ArchiveVersionV2 = 2;

    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    struct DatasetHeaderV2
    {
        public uint Magic;
        public int Version;
        public int TotalEntries;
        public int Reserved;
    }

    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    struct DatasetHeaderEntryV2
    {
        public int Class;
        public uint Mods;
        public ulong PlayerHash;
        public ulong BeatmapHash;
        public long Start;
        public int FrameCount;
    }

    public bool IsDisposed { get; private set; }
    public int Count => _header->TotalEntries;
    public FileInfo File { get; init; }

    readonly MemoryMappedFile _mmf;
    readonly MemoryMappedViewAccessor _accessor;
    readonly byte* _fileStart;
    readonly DatasetHeaderV2* _header;
    readonly DatasetHeaderEntryV2* _headerEntries;

    DatasetArchive(FileInfo file)
    {
        if (!file.Exists)
            throw new FileNotFoundException($"Dataset archive not found: {file.FullName}", file.FullName);

        if (file.Length < sizeof(DatasetHeaderV2))
            throw new InvalidDataException(
                $"Archive '{file.Name}' is empty or too small to be a valid DatasetArchive v2 (VDT2) file.");

        _mmf = MemoryMappedFile.CreateFromFile(file.FullName, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        _accessor = _mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
        _accessor.SafeMemoryMappedViewHandle.AcquirePointer(ref _fileStart);

        _header = (DatasetHeaderV2*)_fileStart;

        if (_header->Magic != ArchiveMagicV2 || _header->Version != ArchiveVersionV2)
        {
            Dispose();
            throw new InvalidDataException(
                $"Archive '{file.Name}' is not a DatasetArchive v2 (VDT2) file. " +
                "Please rebuild the dataset archive from your .osr / .txt replay folders using the CLI 'Create Dataset' menu.");
        }

        long minRequiredBytes = sizeof(DatasetHeaderV2) + (long)_header->TotalEntries * sizeof(DatasetHeaderEntryV2);
        if (_header->TotalEntries < 0 || file.Length < minRequiredBytes)
        {
            Dispose();
            throw new InvalidDataException(
                $"Archive '{file.Name}' has a corrupted or truncated header table.");
        }

        _headerEntries = (DatasetHeaderEntryV2*)(_fileStart + sizeof(DatasetHeaderV2));
        File = file;
    }

    /// <summary>
    /// Validates that a file exists and has a valid, non-empty DatasetArchive v2 (VDT2) header
    /// without memory-mapping the full file.
    /// </summary>
    public static bool TryValidate(string? path, out string? errorMessage, out int entryCount)
    {
        entryCount = 0;

        if (string.IsNullOrWhiteSpace(path))
        {
            errorMessage = "Dataset archive path is not set.";
            return false;
        }

        FileInfo file;
        try
        {
            file = new FileInfo(path);
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException)
        {
            errorMessage = $"Invalid path syntax: {ex.Message}";
            return false;
        }

        if (!file.Exists)
        {
            errorMessage = $"File not found: {file.FullName}";
            return false;
        }

        try
        {
            if (file.Length < sizeof(DatasetHeaderV2))
            {
                errorMessage = $"'{file.Name}' is empty or too small to be a valid DatasetArchive v2 (VDT2) file.";
                return false;
            }

            DatasetHeaderV2 header = default;
            using FileStream stream = new(file.FullName, FileMode.Open, FileAccess.Read, FileShare.Read);
            Span<byte> headerBytes = new(&header, sizeof(DatasetHeaderV2));

            if (stream.Read(headerBytes) < sizeof(DatasetHeaderV2))
            {
                errorMessage = $"Unable to read header from '{file.Name}'.";
                return false;
            }

            if (header.Magic != ArchiveMagicV2 || header.Version != ArchiveVersionV2)
            {
                errorMessage = $"'{file.Name}' is not a valid DatasetArchive v2 (VDT2) file.";
                return false;
            }

            long minRequiredBytes = sizeof(DatasetHeaderV2) + (long)header.TotalEntries * sizeof(DatasetHeaderEntryV2);
            if (header.TotalEntries < 0 || file.Length < minRequiredBytes)
            {
                errorMessage = $"'{file.Name}' appears corrupted or truncated.";
                return false;
            }

            if (header.TotalEntries == 0)
            {
                errorMessage = $"'{file.Name}' contains 0 replays.";
                return false;
            }

            entryCount = header.TotalEntries;
            errorMessage = null;
            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            errorMessage = $"Cannot read '{file.Name}': {ex.Message}";
            return false;
        }
    }

    public void Dispose()
    {
        if (IsDisposed)
            return;

        _accessor.SafeMemoryMappedViewHandle.ReleasePointer();
        _accessor.Dispose();
        _mmf.Dispose();

        IsDisposed = true;
    }

    public ReplayDatasetEntry this[int index]
    {
        get
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            return GetDatasetEntry(index);
        }
    }

    public DatasetEntryMetadata GetMetadata(int index)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);

        if ((uint)index >= (uint)Count)
            throw new ArgumentOutOfRangeException(nameof(index));

        DatasetHeaderEntryV2* entry = _headerEntries + index;
        return new DatasetEntryMetadata(
            (ReplayDatasetClass)entry->Class,
            (Mods)entry->Mods,
            entry->PlayerHash,
            entry->BeatmapHash,
            entry->FrameCount);
    }

    /// <summary>
    /// Creates a leak-free Train / Validation index split grouped by PlayerHash and stratified
    /// across Normal vs Cheated classes so the same player NEVER appears in both splits
    /// (even if a player has both Normal and Cheated replays).
    /// </summary>
    public (int[] TrainIndices, int[] ValidationIndices) CreateGroupedSplit(
        float validationFraction = 0.15f,
        int seed = 42,
        int maxTotalReplays = 0)
    {
        (int[] train, int[] val, _) = CreateGroupedThreeWaySplit(
            validationFraction: validationFraction,
            calibrationFraction: 0f,
            seed: seed,
            maxTotalReplays: maxTotalReplays);
        return (train, val);
    }

    /// <summary>
    /// Creates a leak-free Train / Validation / Calibration split grouped strictly by PlayerHash.
    /// Players with both Normal and Cheated replays are kept together in a single split to prevent
    /// cross-split player identity leakage.
    /// </summary>
    public (int[] TrainIndices, int[] ValidationIndices, int[] CalibrationIndices) CreateGroupedThreeWaySplit(
        float validationFraction = 0.15f,
        float calibrationFraction = 0f,
        int seed = 42,
        int maxTotalReplays = 0)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);

        validationFraction = Math.Clamp(validationFraction, 0.01f, 0.5f);
        calibrationFraction = Math.Clamp(calibrationFraction, 0f, 0.3f);
        if (validationFraction + calibrationFraction > 0.6f)
            calibrationFraction = Math.Max(0f, 0.6f - validationFraction);

        Random rng = new Random(seed);

        // Group ALL replays by player first so a player with both Normal and Cheat replays never splits across train/val/cal
        Dictionary<ulong, (List<int> Indices, bool HasNormal, bool HasCheat)> allPlayerGroups = new();
        ulong syntheticKey = 1UL << 63;

        for (int i = 0; i < Count; i++)
        {
            DatasetEntryMetadata meta = GetMetadata(i);
            if (meta.FrameCount == 0)
                continue;

            ulong key = meta.PlayerHash != 0 ? meta.PlayerHash : syntheticKey++;
            if (!allPlayerGroups.TryGetValue(key, out var group))
            {
                group = ([], false, false);
            }

            group.Indices.Add(i);
            if (meta.Class == ReplayDatasetClass.Normal)
                group.HasNormal = true;
            else
                group.HasCheat = true;

            allPlayerGroups[key] = group;
        }

        List<List<int>> normalOnlyGroups = new();
        List<List<int>> cheatOnlyGroups = new();
        List<List<int>> mixedPlayerGroups = new();

        foreach (var kv in allPlayerGroups)
        {
            if (kv.Value.HasNormal && kv.Value.HasCheat)
                mixedPlayerGroups.Add(kv.Value.Indices);
            else if (kv.Value.HasNormal)
                normalOnlyGroups.Add(kv.Value.Indices);
            else
                cheatOnlyGroups.Add(kv.Value.Indices);
        }

        List<int> train = new();
        List<int> val = new();
        List<int> cal = new();

        int maxPerClass = maxTotalReplays > 0 ? Math.Max(2, maxTotalReplays / 2) : int.MaxValue;
        PartitionPlayerGroups(normalOnlyGroups, validationFraction, calibrationFraction, maxPerClass, rng, train, val, cal);
        PartitionPlayerGroups(cheatOnlyGroups, validationFraction, calibrationFraction, maxPerClass, rng, train, val, cal);
        PartitionPlayerGroups(mixedPlayerGroups, validationFraction, calibrationFraction, maxPerClass, rng, train, val, cal);

        return (train.ToArray(), val.ToArray(), cal.ToArray());
    }

    static void PartitionPlayerGroups(
        List<List<int>> groupList,
        float validationFraction,
        float calibrationFraction,
        int maxClassReplays,
        Random rng,
        List<int> trainOut,
        List<int> valOut,
        List<int> calOut)
    {
        if (groupList.Count == 0)
            return;

        // Fisher-Yates shuffle groups
        for (int i = groupList.Count - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (groupList[i], groupList[j]) = (groupList[j], groupList[i]);
        }

        // Apply optional subset cap (preserving group boundaries)
        List<List<int>> selectedGroups = new();
        int totalSelected = 0;

        foreach (List<int> group in groupList)
        {
            if (totalSelected >= maxClassReplays)
                break;

            selectedGroups.Add(group);
            totalSelected += group.Count;
        }

        int targetCalCount = calibrationFraction > 0f
            ? Math.Max(1, (int)Math.Round(totalSelected * calibrationFraction))
            : 0;
        int targetValCount = Math.Max(1, (int)Math.Round(totalSelected * validationFraction));
        int currentCalCount = 0;
        int currentValCount = 0;

        int trainStartCount = trainOut.Count;
        int valStartCount = valOut.Count;

        foreach (List<int> group in selectedGroups)
        {
            if (targetCalCount > 0 && currentCalCount < targetCalCount && selectedGroups.Count > 2)
            {
                calOut.AddRange(group);
                currentCalCount += group.Count;
            }
            else if (currentValCount < targetValCount && selectedGroups.Count > 1)
            {
                valOut.AddRange(group);
                currentValCount += group.Count;
            }
            else
            {
                trainOut.AddRange(group);
            }
        }

        // Edge case: ensure train receives samples if there was only 1 giant group
        int addedTrain = trainOut.Count - trainStartCount;
        int addedVal = valOut.Count - valStartCount;
        if (addedTrain == 0 && addedVal > 1)
        {
            int moveCount = addedVal - Math.Max(1, (int)Math.Round(addedVal * validationFraction));
            trainOut.AddRange(valOut.GetRange(valStartCount, moveCount));
            valOut.RemoveRange(valStartCount, moveCount);
        }
    }

    public void ExportContentInfo(FileInfo destTxtFile)
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);

        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < Count; i++)
        {
            DatasetEntryMetadata meta = GetMetadata(i);
            sb.AppendLine($"{i}: {meta.Class} | Frames={meta.FrameCount} | Mods={meta.Mods} | PlayerHash={meta.PlayerHash:X16}");
        }

        System.IO.File.WriteAllText(destTxtFile.FullName, sb.ToString());
    }

    public static DatasetArchive Load(FileInfo file) => new(file);

    /// <summary>
    /// Creates a DatasetArchive v2 from raw .osr and .txt replay files in parallel batches.
    /// Filters corrupted/non-standard replays and skips Relax/Autoplay mods in the Normal class.
    /// </summary>
    public static DatasetCreationSummary Create(
        FileInfo file,
        Dictionary<ReplayDatasetClass, List<FileInfo>> datasets,
        IReplayProcessor replayProcessor,
        IProgress<double>? progress = null)
    {
        if (file.Directory is not null && !file.Directory.Exists)
            file.Directory.Create();

        if (file.Exists)
            file.Delete();

        List<(ReplayDatasetClass Class, FileInfo File)> workItems = new();
        foreach (KeyValuePair<ReplayDatasetClass, List<FileInfo>> kv in datasets)
        {
            foreach (FileInfo f in kv.Value)
                workItems.Add((kv.Key, f));
        }

        int processed = 0;
        int skipped = 0;
        Dictionary<ReplayDatasetClass, int> countsByClass = new();

        List<DatasetHeaderEntryV2> writtenHeaders = new(workItems.Count);

        // Write header placeholder + raw frame payloads to a temp content stream, then assemble final file
        string tempContentPath = $"{file.FullName}.tmp.frames";
        long currentContentOffset = 0;

        try
        {
            using (FileStream contentStream = System.IO.File.Create(tempContentPath))
            {
                // Decode in parallel chunks of 128 files to keep RAM bounded while saturating CPU cores
                const int decodeBatchSize = 128;

                for (int batchStart = 0; batchStart < workItems.Count; batchStart += decodeBatchSize)
                {
                    int batchLen = Math.Min(decodeBatchSize, workItems.Count - batchStart);
                    (ReplayDatasetClass Class, ReplayTokens? Tokens)[] decoded = new (ReplayDatasetClass, ReplayTokens?)[batchLen];

                    Parallel.For(0, batchLen, offset =>
                    {
                        var item = workItems[batchStart + offset];
                        try
                        {
                            if (!ReplayProcessor.IsSupportedReplayFile(item.File))
                            {
                                decoded[offset] = (item.Class, null);
                                return;
                            }

                            using FileStream fs = item.File.OpenRead();
                            bool rejectAutoMods = item.Class == ReplayDatasetClass.Normal;
                            if (replayProcessor.TryCreateTokens(fs, out ReplayTokens? tokens, out _, rejectAutoMods) &&
                                tokens is not null &&
                                tokens.RawFrames.Length >= 16)
                            {
                                decoded[offset] = (item.Class, tokens);
                            }
                            else
                            {
                                decoded[offset] = (item.Class, null);
                            }
                        }
                        catch
                        {
                            decoded[offset] = (item.Class, null);
                        }
                    });

                    for (int k = 0; k < batchLen; k++)
                    {
                        processed++;
                        var (cls, tokens) = decoded[k];

                        if (tokens is null || tokens.RawFrames.Length == 0)
                        {
                            skipped++;
                            progress?.Report(processed);
                            continue;
                        }

                        ReadOnlySpan<byte> frameBytes = MemoryMarshal.AsBytes(tokens.RawFrames.AsSpan());
                        contentStream.Write(frameBytes);

                        writtenHeaders.Add(new DatasetHeaderEntryV2
                        {
                            Class = (int)cls,
                            Mods = (uint)tokens.Mods,
                            PlayerHash = tokens.PlayerHash,
                            BeatmapHash = tokens.BeatmapHash,
                            Start = currentContentOffset,
                            FrameCount = tokens.RawFrames.Length
                        });

                        currentContentOffset += frameBytes.Length;
                        countsByClass[cls] = countsByClass.GetValueOrDefault(cls) + 1;
                        progress?.Report(processed);
                    }
                }
            }

            // Assemble final VDT2 archive: [HeaderV2][Entries...][RawFrames...]
            long headerBlockSize = sizeof(DatasetHeaderV2) + (long)sizeof(DatasetHeaderEntryV2) * writtenHeaders.Count;

            using (FileStream archiveStream = file.Create())
            {
                DatasetHeaderV2 header = new()
                {
                    Magic = ArchiveMagicV2,
                    Version = ArchiveVersionV2,
                    TotalEntries = writtenHeaders.Count,
                    Reserved = 0
                };

                archiveStream.Write(new ReadOnlySpan<byte>(&header, sizeof(DatasetHeaderV2)));

                for (int i = 0; i < writtenHeaders.Count; i++)
                {
                    DatasetHeaderEntryV2 entry = writtenHeaders[i];
                    entry.Start += headerBlockSize;
                    archiveStream.Write(new ReadOnlySpan<byte>(&entry, sizeof(DatasetHeaderEntryV2)));
                }

                using FileStream tempContentRead = System.IO.File.OpenRead(tempContentPath);
                tempContentRead.CopyTo(archiveStream, 1024 * 1024);
            }
        }
        finally
        {
            if (System.IO.File.Exists(tempContentPath))
                System.IO.File.Delete(tempContentPath);
        }

        return new DatasetCreationSummary(writtenHeaders.Count, skipped, countsByClass);
    }

    ReplayDatasetEntry GetDatasetEntry(int index)
    {
        if ((uint)index >= (uint)Count)
            throw new ArgumentOutOfRangeException(nameof(index));

        DatasetHeaderEntryV2* entry = _headerEntries + index;
        RawReplayFrame[] frames = new RawReplayFrame[entry->FrameCount];

        if (entry->FrameCount > 0)
        {
            byte* src = _fileStart + entry->Start;
            long byteLen = (long)entry->FrameCount * sizeof(RawReplayFrame);

            fixed (RawReplayFrame* dst = frames)
            {
                Buffer.MemoryCopy(src, dst, byteLen, byteLen);
            }
        }

        return new ReplayDatasetEntry
        {
            Class = (ReplayDatasetClass)entry->Class,
            ReplayTokens = new ReplayTokens
            {
                RawFrames = frames,
                Mods = (Mods)entry->Mods,
                PlayerHash = entry->PlayerHash,
                BeatmapHash = entry->BeatmapHash
            }
        };
    }
}
