using OsuParsers.Enums;
using OsuParsers.Enums.Replays;
using OsuParsers.Replays.Objects;
using osuVendetta.Core.Replays.Data;
using System.Text;

namespace osuVendetta.Core.Replays;

/// <summary>
/// Pure-.osr feature extractor and sliding-window splitter.
/// Computes 23 domain-anchored physical/kinematic/key-timing features per frame
/// (no dataset-wide z-score scalers required, NaN-free by construction).
/// </summary>
public static class ReplayFeatureExtractor
{
    public const int FeatureCount = 23;
    public const int ModContextCount = 6;
    public const int DefaultWindowSize = 512;
    public const int DefaultWindowStride = 256;

    const float BaseFrameMs = 16.6667f;
    const float GapThresholdMs = 500f;
    const float MinTrailingWindowFrames = 32;

    public static float GetModRate(Mods mods)
    {
        if ((mods & (Mods.DoubleTime | Mods.Nightcore)) != 0)
            return 1.5f;

        if ((mods & Mods.HalfTime) != 0)
            return 0.75f;

        return 1.0f;
    }

    public static float[] BuildModContext(Mods mods, bool flipVertical = false)
    {
        bool isHr = (mods & Mods.HardRock) != 0;
        if (flipVertical)
            isHr = !isHr;

        return
        [
            (mods & (Mods.DoubleTime | Mods.Nightcore)) != 0 ? 1f : 0f,
            (mods & Mods.HalfTime) != 0 ? 1f : 0f,
            isHr ? 1f : 0f,
            (mods & Mods.Easy) != 0 ? 1f : 0f,
            (mods & Mods.Hidden) != 0 ? 1f : 0f,
            (mods & Mods.Flashlight) != 0 ? 1f : 0f,
        ];
    }

    public static ulong HashStringFnv1a(string? value)
    {
        if (string.IsNullOrEmpty(value))
            return 0UL;

        const ulong fnvOffset = 14695981039346656037UL;
        const ulong fnvPrime = 1099511628211UL;

        ulong hash = fnvOffset;
        byte[] bytes = Encoding.UTF8.GetBytes(value.Trim().ToLowerInvariant());

        for (int i = 0; i < bytes.Length; i++)
        {
            hash ^= bytes[i];
            hash *= fnvPrime;
        }

        return hash;
    }

    /// <summary>
    /// Removes osu! sentinel frames (leading init frames like (256, -500) / Time &lt;= 0
    /// and trailing RNG seed frame TimeDiff == -12345) and sanitizes non-finite floats.
    /// </summary>
    public static RawReplayFrame[] SanitizeFrames(IReadOnlyList<ReplayFrame> frames)
    {
        if (frames.Count == 0)
            return [];

        List<RawReplayFrame> cleaned = new List<RawReplayFrame>(frames.Count);
        bool gameplayStarted = false;

        for (int i = 0; i < frames.Count; i++)
        {
            ReplayFrame f = frames[i];

            // osu! appends a trailing RNG seed frame with TimeDiff == -12345
            if (f.TimeDiff == -12345)
                continue;

            // Skip corrupted non-finite coordinates
            if (!float.IsFinite(f.X) || !float.IsFinite(f.Y))
                continue;

            // Skip osu! leading sentinel frames before gameplay begins
            if (!gameplayStarted)
            {
                bool isInitSentinel = f.TimeDiff <= 0 && (f.Y <= -400f || f.X <= -200f);
                bool isPreStartZero = f.Time < 0 && f.StandardKeys == StandardKeys.None && f.Y <= -400f;

                if (isInitSentinel || isPreStartZero)
                    continue;

                gameplayStarted = true;
            }

            cleaned.Add(new RawReplayFrame
            {
                TimeDiff = Math.Max(0, f.TimeDiff),
                X = Math.Clamp(f.X, -512f, 1024f),
                Y = Math.Clamp(f.Y, -384f, 768f),
                Keys = (uint)f.StandardKeys
            });
        }

        return cleaned.ToArray();
    }

    /// <summary>
    /// Computes 23 per-frame features and slices the replay into overlapping sliding windows
    /// with explicit frame masks and chronological window positions.
    /// </summary>
    public static ReplayWindowData ExtractWindows(
        ReadOnlySpan<RawReplayFrame> rawFrames,
        Mods mods,
        int windowSize = DefaultWindowSize,
        int stride = DefaultWindowStride,
        int maxWindows = 0,
        bool isTraining = false,
        ReplayAugmentationOptions? augmentation = null,
        Random? rng = null)
    {
        if (rawFrames.Length == 0)
        {
            return new ReplayWindowData
            {
                Features = new float[windowSize * FeatureCount],
                FrameMask = new float[windowSize],
                WindowRelativePositions = [0f],
                ModContext = BuildModContext(mods),
                WindowCount = 1,
                WindowSize = windowSize,
                FeatureCount = FeatureCount
            };
        }

        rng ??= Random.Shared;
        bool useAug = isTraining && augmentation is { Enabled: true };

        bool flipX = useAug && rng.NextDouble() < augmentation!.HorizontalFlipProbability;
        bool flipY = useAug && rng.NextDouble() < augmentation!.VerticalFlipProbability;
        bool swapKeys = useAug && rng.NextDouble() < augmentation!.KeySwapProbability;

        float scale = 1f;
        float shiftX = 0f;
        float shiftY = 0f;

        if (useAug)
        {
            if (augmentation!.ScaleJitterAmount > 0f)
                scale = 1f + ((float)rng.NextDouble() * 2f - 1f) * augmentation.ScaleJitterAmount;

            if (augmentation.ShiftJitterPixels > 0f)
            {
                shiftX = ((float)rng.NextDouble() * 2f - 1f) * augmentation.ShiftJitterPixels;
                shiftY = ((float)rng.NextDouble() * 2f - 1f) * augmentation.ShiftJitterPixels;
            }
        }

        float modRate = GetModRate(mods);
        float[] modContext = BuildModContext(mods, flipY);

        int n = rawFrames.Length;
        float[] allFeatures = new float[n * FeatureCount];
        bool[] frameActive = new bool[n];
        int[] frameTimeMs = new int[n];
        long cumulativeMs = 0;

        float prevX = 0f, prevY = 0f;
        float prevDtClamped = BaseFrameMs * modRate;
        float prevVx = 0f, prevVy = 0f, prevSpeed = 0f;
        float prevAx = 0f, prevAy = 0f;
        bool prevBtn1 = false, prevBtn2 = false;
        float holdMs = 0f;
        float timeSinceLastPressMs = 1000f;

        for (int i = 0; i < n; i++)
        {
            RawReplayFrame raw = rawFrames[i];
            int dtInt = Math.Max(0, raw.TimeDiff);
            cumulativeMs += dtInt;
            frameTimeMs[i] = (int)Math.Min(cumulativeMs, int.MaxValue);
            float dt = dtInt;
            float dtClamped = Math.Min(dt, 200f);
            float dtSafe = Math.Max(dt, 1f);
            bool isGap = i == 0 || dt > GapThresholdMs;

            float x = raw.X;
            float y = raw.Y;

            if (flipX) x = 512f - x;
            if (flipY) y = 384f - y;

            if (useAug)
            {
                x = (x - 256f) * scale + 256f + shiftX;
                y = (y - 192f) * scale + 192f + shiftY;
            }

            float dx = isGap ? 0f : x - prevX;
            float dy = isGap ? 0f : y - prevY;

            float vx = isGap ? 0f : dx / dtSafe;
            float vy = isGap ? 0f : dy / dtSafe;
            float speed = MathF.Sqrt(vx * vx + vy * vy);

            float ax = isGap ? 0f : (vx - prevVx) / dtSafe;
            float ay = isGap ? 0f : (vy - prevVy) / dtSafe;
            float accelMag = MathF.Sqrt(ax * ax + ay * ay);

            float jx = isGap ? 0f : (ax - prevAx) / dtSafe;
            float jy = isGap ? 0f : (ay - prevAy) / dtSafe;
            float jerkMag = MathF.Sqrt(jx * jx + jy * jy);

            float sinDTheta = 0f;
            float cosDTheta = 1f;
            if (!isGap && speed > 0.05f && prevSpeed > 0.05f)
            {
                float denom = prevSpeed * speed;
                cosDTheta = Math.Clamp((prevVx * vx + prevVy * vy) / denom, -1f, 1f);
                sinDTheta = Math.Clamp((prevVx * vy - prevVy * vx) / denom, -1f, 1f);
            }

            // Proper bitmask extraction (fixes legacy bug where K1/K2 collapsed into None)
            uint keys = raw.Keys;
            bool m1 = (keys & (uint)StandardKeys.M1) != 0;
            bool m2 = (keys & (uint)StandardKeys.M2) != 0;
            bool k1 = (keys & (uint)StandardKeys.K1) != 0;
            bool k2 = (keys & (uint)StandardKeys.K2) != 0;

            if (swapKeys)
            {
                (m1, m2) = (m2, m1);
                (k1, k2) = (k2, k1);
            }

            bool btn1 = m1 || k1;
            bool btn2 = m2 || k2;
            bool anyBtn = btn1 || btn2;

            bool pressEdge = (!prevBtn1 && btn1) || (!prevBtn2 && btn2);
            bool releaseEdge = (prevBtn1 && !btn1) || (prevBtn2 && !btn2);

            if (pressEdge)
            {
                holdMs = 0f;
                timeSinceLastPressMs = 0f;
            }
            else
            {
                timeSinceLastPressMs = Math.Min(timeSinceLastPressMs + dt, 5000f);
                holdMs = anyBtn ? Math.Min(holdMs + dt, 2000f) : 0f;
            }

            frameActive[i] = anyBtn || speed > 0.08f;

            int offset = i * FeatureCount;
            // Frametime features (4) — preserve timewarp & frametime jitter signals
            allFeatures[offset + 0] = dtClamped / BaseFrameMs;
            allFeatures[offset + 1] = dtClamped / (BaseFrameMs * modRate);
            allFeatures[offset + 2] = Math.Clamp(MathF.Log(1f + dt) / 5.0f, 0f, 3f);
            allFeatures[offset + 3] = isGap ? 0f : Math.Clamp(dtClamped - prevDtClamped, -50f, 50f) / BaseFrameMs;

            // Spatial & displacement (4)
            allFeatures[offset + 4] = Math.Clamp((x - 256f) / 256f, -2f, 2f);
            allFeatures[offset + 5] = Math.Clamp((y - 192f) / 192f, -2f, 2f);
            allFeatures[offset + 6] = Math.Clamp(dx / 512f, -2f, 2f);
            allFeatures[offset + 7] = Math.Clamp(dy / 384f, -2f, 2f);

            // Kinematics (5) — asinh compression prevents NaN/outlier explosion
            allFeatures[offset + 8] = MathF.Asinh(vx / 1.5f);
            allFeatures[offset + 9] = MathF.Asinh(vy / 1.5f);
            allFeatures[offset + 10] = MathF.Asinh(speed / 1.5f);
            allFeatures[offset + 11] = MathF.Asinh(accelMag / 0.15f);
            allFeatures[offset + 12] = MathF.Asinh(jerkMag / 0.02f);

            // Curvature / turning angle (2)
            allFeatures[offset + 13] = sinDTheta;
            allFeatures[offset + 14] = cosDTheta;

            // Keys & tapping dynamics (8)
            allFeatures[offset + 15] = m1 ? 1f : 0f;
            allFeatures[offset + 16] = m2 ? 1f : 0f;
            allFeatures[offset + 17] = k1 ? 1f : 0f;
            allFeatures[offset + 18] = k2 ? 1f : 0f;
            allFeatures[offset + 19] = pressEdge ? 1f : 0f;
            allFeatures[offset + 20] = releaseEdge ? 1f : 0f;
            allFeatures[offset + 21] = anyBtn ? MathF.Log(1f + holdMs) / 5.0f : 0f;
            allFeatures[offset + 22] = MathF.Log(1f + timeSinceLastPressMs) / 6.0f;

            prevX = x;
            prevY = y;
            prevDtClamped = dtClamped;
            prevVx = vx;
            prevVy = vy;
            prevSpeed = speed;
            prevAx = ax;
            prevAy = ay;
            prevBtn1 = btn1;
            prevBtn2 = btn2;
        }

        // Build overlapping sliding-window start indices
        int startOffset = 0;
        if (isTraining && augmentation is { RandomWindowOffset: true } && n > windowSize)
        {
            int maxOffset = Math.Min(stride, n - windowSize);
            if (maxOffset > 1)
                startOffset = rng.Next(0, maxOffset);
        }

        List<int> allStarts = new List<int>(Math.Max(1, (n / Math.Max(1, stride)) + 1));
        for (int s = startOffset; s < n; s += stride)
        {
            int remaining = n - s;
            if (allStarts.Count > 0 && remaining < MinTrailingWindowFrames)
                break;

            allStarts.Add(s);

            if (s + windowSize >= n)
                break;
        }

        if (allStarts.Count == 0)
            allStarts.Add(0);

        // Filter out pure-break/idle windows (keeping all windows if everything is idle)
        List<int> activeStarts = new List<int>(allStarts.Count);
        for (int w = 0; w < allStarts.Count; w++)
        {
            int start = allStarts[w];
            int len = Math.Min(windowSize, n - start);
            int activeCount = 0;

            for (int f = 0; f < len; f++)
            {
                if (frameActive[start + f])
                    activeCount++;
            }

            // Keep windows with at least 3% active gameplay frames
            if (activeCount >= Math.Max(2, len / 32))
                activeStarts.Add(start);
        }

        List<int> chosenStarts = activeStarts.Count > 0 ? activeStarts : allStarts;

        // Subsample long replays during training while preserving chronological order
        if (maxWindows > 0 && chosenStarts.Count > maxWindows)
        {
            List<int> sampled = new List<int>(maxWindows);

            if (isTraining && rng.NextDouble() < 0.5)
            {
                // Contiguous chronological slice (teaches local cross-window transitions / toggles)
                int blockStart = rng.Next(0, chosenStarts.Count - maxWindows + 1);
                for (int k = 0; k < maxWindows; k++)
                    sampled.Add(chosenStarts[blockStart + k]);
            }
            else
            {
                // Evenly strided across the whole replay (teaches global replay consistency)
                double step = (double)(chosenStarts.Count - 1) / Math.Max(1, maxWindows - 1);
                for (int k = 0; k < maxWindows; k++)
                {
                    int idx = (int)Math.Round(k * step);
                    sampled.Add(chosenStarts[Math.Min(idx, chosenStarts.Count - 1)]);
                }
            }

            chosenStarts = sampled;
        }

        int windowCount = chosenStarts.Count;
        float[] featuresOut = new float[windowCount * windowSize * FeatureCount];
        float[] maskOut = new float[windowCount * windowSize];
        float[] relPosOut = new float[windowCount];
        int[] windowStartMsOut = new int[windowCount];
        int[] windowEndMsOut = new int[windowCount];

        for (int w = 0; w < windowCount; w++)
        {
            int start = chosenStarts[w];
            int validLen = Math.Min(windowSize, n - start);

            int srcOffset = start * FeatureCount;
            int dstOffset = w * windowSize * FeatureCount;
            Array.Copy(allFeatures, srcOffset, featuresOut, dstOffset, validLen * FeatureCount);

            int maskOffset = w * windowSize;
            Array.Fill(maskOut, 1f, maskOffset, validLen);

            relPosOut[w] = Math.Clamp((start + validLen * 0.5f) / Math.Max(1f, n), 0f, 1f);
            windowStartMsOut[w] = frameTimeMs[start];
            windowEndMsOut[w] = frameTimeMs[Math.Min(n - 1, start + validLen - 1)];
        }

        return new ReplayWindowData
        {
            Features = featuresOut,
            FrameMask = maskOut,
            WindowRelativePositions = relPosOut,
            WindowStartMs = windowStartMsOut,
            WindowEndMs = windowEndMsOut,
            ModContext = modContext,
            WindowCount = windowCount,
            WindowSize = windowSize,
            FeatureCount = FeatureCount
        };
    }
}

