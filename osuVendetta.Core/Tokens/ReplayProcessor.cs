using OsuParsers.Decoders;
using OsuParsers.Enums;
using OsuParsers.Replays;
using OsuParsers.Replays.Objects;
using osuVendetta.Core.Anticheat.Data;
using osuVendetta.Core.AntiCheat;
using osuVendetta.Core.Replays.Data;

namespace osuVendetta.Core.Replays;

public class ReplayProcessor : IReplayProcessor
{
    public static readonly string[] SupportedExtensions = [".osr", ".txt"];

    public AntiCheatModelConfig AntiCheatModelConfig => _model.Config;

    readonly IAntiCheatModel _model;

    public ReplayProcessor(IAntiCheatModel anticheatModel)
    {
        _model = anticheatModel;
    }

    public static bool IsSupportedReplayFile(string? path)
    {
        if (string.IsNullOrWhiteSpace(path))
            return false;

        string ext = Path.GetExtension(path);
        return ext.Equals(".osr", StringComparison.OrdinalIgnoreCase) ||
               ext.Equals(".txt", StringComparison.OrdinalIgnoreCase);
    }

    public static bool IsSupportedReplayFile(FileInfo? file) =>
        file is not null && IsSupportedReplayFile(file.Name);

    public static IEnumerable<FileInfo> EnumerateReplayFiles(DirectoryInfo directory)
    {
        if (!directory.Exists)
            return [];

        return directory
            .EnumerateFiles("*", SearchOption.AllDirectories)
            .Where(IsSupportedReplayFile);
    }

    public static bool ContainsReplayFiles(string? directoryPath)
    {
        if (string.IsNullOrWhiteSpace(directoryPath))
            return false;

        try
        {
            DirectoryInfo dir = new(directoryPath);
            return dir.Exists && EnumerateReplayFiles(dir).Any();
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
        {
            return false;
        }
    }

    public static int CountReplayFiles(string? directoryPath)
    {
        if (string.IsNullOrWhiteSpace(directoryPath))
            return 0;

        try
        {
            DirectoryInfo dir = new(directoryPath);
            return dir.Exists ? EnumerateReplayFiles(dir).Count() : 0;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
        {
            return 0;
        }
    }

    public ReplayValidationResult IsValidReplay(Stream replayData, bool rejectAutoMods = false)
    {
        if (IsTextReplayStream(replayData))
        {
            TextReplayDecoder.TryDecode(replayData, out _, out ReplayValidationResult textValidation);
            return textValidation;
        }

        Replay replay = ReplayDecoder.Decode(replayData);
        return ValidateDecodedReplay(replay, rejectAutoMods);
    }

    public static ReplayValidationResult ValidateDecodedReplay(Replay replay, bool rejectAutoMods = false)
    {
        if (replay.ReplayFrames.Count == 0)
            return new ReplayValidationResult(false, "Replay has no frames");

        if (replay.Ruleset != Ruleset.Standard)
            return new ReplayValidationResult(false, $"Unsupported Ruleset ({replay.Ruleset})");

        if (rejectAutoMods && (replay.Mods & (Mods.Relax | Mods.Relax2 | Mods.Autoplay | Mods.Cinema)) != 0)
            return new ReplayValidationResult(false, $"Replay uses automated mod ({replay.Mods})");

        return new ReplayValidationResult(true, null);
    }

    public bool TryCreateTokens(Stream replayData, out ReplayTokens? tokens, out ReplayValidationResult validation, bool rejectAutoMods = false)
    {
        if (IsTextReplayStream(replayData))
        {
            if (!TextReplayDecoder.TryDecode(replayData, out List<ReplayFrame> textFrames, out validation))
            {
                tokens = null;
                return false;
            }

            tokens = BuildTokensFromFrames(textFrames);
            if (tokens.RawFrames.Length == 0)
            {
                validation = new ReplayValidationResult(false, "Replay contains no gameplay frames after sanitization");
                tokens = null;
                return false;
            }

            return true;
        }

        Replay replay = ReplayDecoder.Decode(replayData);
        validation = ValidateDecodedReplay(replay, rejectAutoMods);

        if (!validation.IsValid)
        {
            tokens = null;
            return false;
        }

        tokens = BuildTokensFromReplay(replay);

        if (tokens.RawFrames.Length == 0)
        {
            validation = new ReplayValidationResult(false, "Replay contains no gameplay frames after sanitization");
            tokens = null;
            return false;
        }

        return true;
    }

    public ReplayTokens CreateTokensParallel(Stream replayData)
    {
        if (IsTextReplayStream(replayData))
        {
            if (!TextReplayDecoder.TryDecode(replayData, out List<ReplayFrame> textFrames, out ReplayValidationResult validation))
                throw new InvalidDataException(validation.ValidationError ?? "Invalid text replay file");

            return BuildTokensFromFrames(textFrames);
        }

        Replay replay = ReplayDecoder.Decode(replayData);
        return BuildTokensFromReplay(replay);
    }

    static bool IsTextReplayStream(Stream stream)
    {
        if (stream is FileStream fs)
        {
            if (fs.Name.EndsWith(".txt", StringComparison.OrdinalIgnoreCase))
                return true;

            if (fs.Name.EndsWith(".osr", StringComparison.OrdinalIgnoreCase))
                return false;
        }

        if (!stream.CanSeek)
            return false;

        long originalPosition = stream.Position;
        try
        {
            Span<byte> prefix = stackalloc byte[16];
            int read = stream.Read(prefix);
            if (read == 0)
                return false;

            int offset = 0;

            // UTF-8 BOM
            if (read >= 3 && prefix[0] == 0xEF && prefix[1] == 0xBB && prefix[2] == 0xBF)
                offset = 3;

            while (offset < read && (prefix[offset] is (byte)' ' or (byte)'\t' or (byte)'\r' or (byte)'\n'))
                offset++;

            if (offset >= read)
                return false;

            byte first = prefix[offset];
            return first == (byte)'-' || (first >= (byte)'0' && first <= (byte)'9');
        }
        finally
        {
            stream.Position = originalPosition;
        }
    }

    static ReplayTokens BuildTokensFromReplay(Replay replay)
    {
        return new ReplayTokens
        {
            RawFrames = ReplayFeatureExtractor.SanitizeFrames(replay.ReplayFrames),
            Mods = replay.Mods,
            PlayerHash = ReplayFeatureExtractor.HashStringFnv1a(replay.PlayerName),
            BeatmapHash = ReplayFeatureExtractor.HashStringFnv1a(replay.BeatmapMD5Hash)
        };
    }

    static ReplayTokens BuildTokensFromFrames(IReadOnlyList<ReplayFrame> frames)
    {
        return new ReplayTokens
        {
            RawFrames = ReplayFeatureExtractor.SanitizeFrames(frames),
            Mods = Mods.None,
            PlayerHash = 0UL,
            BeatmapHash = 0UL
        };
    }
}
