using OsuParsers.Enums.Replays;
using OsuParsers.Replays.Objects;
using osuVendetta.Core.Replays.Data;
using System.Globalization;
using System.Text;

namespace osuVendetta.Core.Replays;

/// <summary>
/// Parses headerless CSV/text replay files containing raw replay frames in the format:
/// <c>{TimeDiff},{X},{Y},{DeltaX},{DeltaY},{KeyString}</c> (invariant culture).
/// </summary>
public static class TextReplayDecoder
{
    public static bool TryDecode(
        Stream stream,
        out List<ReplayFrame> frames,
        out ReplayValidationResult validation)
    {
        frames = [];
        long cumulativeTime = 0;
        int lineNumber = 0;

        using StreamReader reader = new(stream, Encoding.UTF8, detectEncodingFromByteOrderMarks: true, bufferSize: 16384, leaveOpen: true);

        string? line;
        while ((line = reader.ReadLine()) is not null)
        {
            lineNumber++;
            ReadOnlySpan<char> span = line.AsSpan().Trim();
            if (span.IsEmpty)
                continue;

            if (!TryParseFrameLine(span, out int timeDiff, out float x, out float y, out StandardKeys keys))
            {
                frames = [];
                validation = new ReplayValidationResult(false, $"Invalid .txt replay frame at line {lineNumber}");
                return false;
            }

            cumulativeTime += timeDiff;
            frames.Add(new ReplayFrame
            {
                TimeDiff = timeDiff,
                Time = (int)Math.Clamp(cumulativeTime, int.MinValue, int.MaxValue),
                X = x,
                Y = y,
                StandardKeys = keys
            });
        }

        if (frames.Count == 0)
        {
            validation = new ReplayValidationResult(false, "Text replay has no frames");
            return false;
        }

        validation = new ReplayValidationResult(true, null);
        return true;
    }

    public static bool TryParseFrameLine(
        ReadOnlySpan<char> line,
        out int timeDiff,
        out float x,
        out float y,
        out StandardKeys keys)
    {
        timeDiff = 0;
        x = 0f;
        y = 0f;
        keys = StandardKeys.None;

        if (!TryReadNextField(ref line, out ReadOnlySpan<char> timeDiffSpan) ||
            !int.TryParse(timeDiffSpan, NumberStyles.Integer, CultureInfo.InvariantCulture, out timeDiff))
            return false;

        if (!TryReadNextField(ref line, out ReadOnlySpan<char> xSpan) ||
            !float.TryParse(xSpan, NumberStyles.Float, CultureInfo.InvariantCulture, out x))
            return false;

        if (!TryReadNextField(ref line, out ReadOnlySpan<char> ySpan) ||
            !float.TryParse(ySpan, NumberStyles.Float, CultureInfo.InvariantCulture, out y))
            return false;

        // xDiff and yDiff are validated as floats; feature extractor recomputes kinematic deltas from (X, Y)
        if (!TryReadNextField(ref line, out ReadOnlySpan<char> xDiffSpan) ||
            !float.TryParse(xDiffSpan, NumberStyles.Float, CultureInfo.InvariantCulture, out _))
            return false;

        if (!TryReadNextField(ref line, out ReadOnlySpan<char> yDiffSpan) ||
            !float.TryParse(yDiffSpan, NumberStyles.Float, CultureInfo.InvariantCulture, out _))
            return false;

        return TryParseStandardKeys(line, out keys);
    }

    public static bool TryParseStandardKeys(ReadOnlySpan<char> keySpan, out StandardKeys keys)
    {
        keys = StandardKeys.None;
        keySpan = keySpan.Trim();

        if (keySpan.IsEmpty || keySpan.Equals("None", StringComparison.OrdinalIgnoreCase))
            return true;

        if (uint.TryParse(keySpan, NumberStyles.Integer, CultureInfo.InvariantCulture, out uint rawMask))
        {
            keys = (StandardKeys)rawMask;
            return true;
        }

        int pos = 0;
        bool matchedAny = false;

        while (pos < keySpan.Length)
        {
            char c = keySpan[pos];
            if (char.IsWhiteSpace(c) || c == ',' || c == '|' || c == '+' || c == '_')
            {
                pos++;
                continue;
            }

            ReadOnlySpan<char> remaining = keySpan[pos..];

            if (remaining.StartsWith("None", StringComparison.OrdinalIgnoreCase))
            {
                matchedAny = true;
                pos += 4;
            }
            else if (remaining.StartsWith("Smoke", StringComparison.OrdinalIgnoreCase))
            {
                keys |= StandardKeys.Smoke;
                matchedAny = true;
                pos += 5;
            }
            else if (remaining.StartsWith("M1", StringComparison.OrdinalIgnoreCase))
            {
                keys |= StandardKeys.M1;
                matchedAny = true;
                pos += 2;
            }
            else if (remaining.StartsWith("M2", StringComparison.OrdinalIgnoreCase))
            {
                keys |= StandardKeys.M2;
                matchedAny = true;
                pos += 2;
            }
            else if (remaining.StartsWith("K1", StringComparison.OrdinalIgnoreCase))
            {
                keys |= StandardKeys.K1;
                matchedAny = true;
                pos += 2;
            }
            else if (remaining.StartsWith("K2", StringComparison.OrdinalIgnoreCase))
            {
                keys |= StandardKeys.K2;
                matchedAny = true;
                pos += 2;
            }
            else
            {
                keys = StandardKeys.None;
                return false;
            }
        }

        return matchedAny;
    }

    static bool TryReadNextField(ref ReadOnlySpan<char> remaining, out ReadOnlySpan<char> field)
    {
        int commaIndex = remaining.IndexOf(',');
        if (commaIndex < 0)
        {
            field = default;
            return false;
        }

        field = remaining[..commaIndex].Trim();
        remaining = remaining[(commaIndex + 1)..];
        return true;
    }
}

