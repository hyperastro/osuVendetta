using OsuParsers.Enums;
using OsuParsers.Enums.Replays;
using OsuParsers.Replays.Objects;
using osuVendetta.Core.Replays.Data;
using System.Runtime.InteropServices;
using System.Text;

namespace osuVendetta.Core.Replays;

/// <summary>
/// Pure-.osr feature extractor and sliding-window splitter.
/// Computes 32 domain-anchored physical/kinematic/key-timing features per frame
/// plus 24 replay-level global distributional statistics
/// (no dataset-wide z-score scalers required, NaN-free by construction).
/// </summary>
public static class ReplayFeatureExtractor
{
    public const int FeatureCount = 32;
    public const int ModContextCount = 6;
    public const int GlobalStatsCount = 24;
    public const int PressEdgeFeatureIndex = 24;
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
    /// Computes 32 per-frame features + 24 global replay statistics and slices the replay into
    /// overlapping sliding windows with explicit frame masks and chronological window positions.
    /// </summary>
    public static ReplayWindowData ExtractWindows(
        ReadOnlySpan<RawReplayFrame> rawFrames,
        Mods mods,
        int windowSize = DefaultWindowSize,
        int stride = DefaultWindowStride,
        int maxWindows = 0,
        bool isTraining = false,
        ReplayAugmentationOptions? augmentation = null,
        Random? rng = null,
        ReplaySymmetryTransform? deterministicTransform = null)
    {
        if (rawFrames.Length == 0)
        {
            return new ReplayWindowData
            {
                Features = new float[windowSize * FeatureCount],
                FrameMask = new float[windowSize],
                WindowRelativePositions = [0f],
                WindowValidLengths = [0],
                ModContext = BuildModContext(mods, deterministicTransform?.FlipY ?? false),
                GlobalStats = new float[GlobalStatsCount],
                WindowCount = 1,
                WindowSize = windowSize,
                FeatureCount = FeatureCount
            };
        }

        rng ??= Random.Shared;
        bool useAug = isTraining && augmentation is { Enabled: true };

        bool flipX = deterministicTransform.HasValue
            ? deterministicTransform.Value.FlipX
            : useAug && rng.NextDouble() < augmentation!.HorizontalFlipProbability;
        bool flipY = deterministicTransform.HasValue
            ? deterministicTransform.Value.FlipY
            : useAug && rng.NextDouble() < augmentation!.VerticalFlipProbability;
        bool swapKeys = deterministicTransform.HasValue
            ? deterministicTransform.Value.SwapKeys
            : useAug && rng.NextDouble() < augmentation!.KeySwapProbability;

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
        float expectedFrameMs = BaseFrameMs * modRate;
        float[] modContext = BuildModContext(mods, flipY);

        int n = rawFrames.Length;
        float[] allFeatures = new float[n * FeatureCount];
        bool[] frameActive = new bool[n];
        int[] frameTimeMs = new int[n];
        float[] posX = new float[n];
        float[] posY = new float[n];
        long[] cumMsArr = new long[n];
        int[] gapPrefix = new int[n];
        long cumulativeMs = 0;

        // Collectors for replay-level global statistics (24 invariant features)
        List<float> dtNormList = new(n);
        List<float> completedHoldList = new(Math.Max(16, n / 8));
        List<float> ipiList = new(Math.Max(16, n / 8));
        List<float> pressSpeedList = new(Math.Max(16, n / 8));
        List<float> nonPressSpeedList = new(Math.Max(32, n / 2));
        List<float> pressAccelList = new(Math.Max(16, n / 8));
        List<float> pressJerkList = new(Math.Max(16, n / 8));
        List<float> pressTurnList = new(Math.Max(16, n / 8));
        List<float> tremorRatioList = new(Math.Max(32, n / 2));
        int[] dtHist = new int[32];
        int dtHistTotal = 0;
        int dtNormalBandCount = 0;
        int dtFastCount = 0;
        int zeroDtCount = 0;
        int anyBtnFrames = 0;
        int overlapFrames = 0;
        int pressCount = 0;
        long activeDurationMs = 0;

        float prevX = 0f, prevY = 0f;
        float prevDtClamped = expectedFrameMs;
        float prevVx = 0f, prevVy = 0f, prevSpeed = 0f;
        float prevAx = 0f, prevAy = 0f;
        bool prevBtn1 = false, prevBtn2 = false;
        float holdMs1 = 0f, holdMs2 = 0f;
        float timeSinceLastPressMs = 1000f;
        bool hasSeenPress = false;

        for (int i = 0; i < n; i++)
        {
            RawReplayFrame raw = rawFrames[i];
            int dtInt = Math.Max(0, raw.TimeDiff);
            cumulativeMs += dtInt;
            cumMsArr[i] = cumulativeMs;
            frameTimeMs[i] = (int)Math.Min(cumulativeMs, int.MaxValue);
            float dt = dtInt;
            float dtClamped = Math.Min(dt, 200f);
            float dtSafe = Math.Max(dt, 1f);
            bool isZeroDt = dtInt == 0;
            bool isGap = i == 0 || dt > GapThresholdMs;

            gapPrefix[i] = (i == 0 ? 0 : gapPrefix[i - 1]) + (isGap ? 1 : 0);

            if (isZeroDt)
                zeroDtCount++;

            if (!isGap && dtInt > 0 && dtInt <= 200)
            {
                float dtNorm = dt / expectedFrameMs;
                dtNormList.Add(dtNorm);
                if (dtNorm >= 0.90f && dtNorm <= 1.10f) dtNormalBandCount++;
                if (dtNorm < 0.85f) dtFastCount++;

                int bin = Math.Clamp((int)(dtNorm * 16f), 0, 31);
                dtHist[bin]++;
                dtHistTotal++;
            }

            float x = raw.X;
            float y = raw.Y;

            if (flipX) x = 512f - x;
            if (flipY) y = 384f - y;

            if (useAug)
            {
                x = (x - 256f) * scale + 256f + shiftX;
                y = (y - 192f) * scale + 192f + shiftY;
            }

            posX[i] = x;
            posY[i] = y;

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

            // Multi-lag kinematics (2-frame & 4-frame lag smooth out 1-frame noise)
            float speedLag2 = 0f;
            if (i >= 2 && gapPrefix[i] == gapPrefix[i - 2])
            {
                float dx2 = x - posX[i - 2];
                float dy2 = y - posY[i - 2];
                float dt2 = Math.Max(1f, cumMsArr[i] - cumMsArr[i - 2]);
                speedLag2 = MathF.Sqrt(dx2 * dx2 + dy2 * dy2) / dt2;
            }

            float speedLag4 = 0f;
            if (i >= 4 && gapPrefix[i] == gapPrefix[i - 4])
            {
                float dx4 = x - posX[i - 4];
                float dy4 = y - posY[i - 4];
                float dt4 = Math.Max(1f, cumMsArr[i] - cumMsArr[i - 4]);
                speedLag4 = MathF.Sqrt(dx4 * dx4 + dy4 * dy4) / dt4;
            }

            float cosDThetaLag4 = 1f;
            if (i >= 8 && gapPrefix[i] == gapPrefix[i - 8])
            {
                float ax4 = posX[i - 4] - posX[i - 8];
                float ay4 = posY[i - 4] - posY[i - 8];
                float bx4 = x - posX[i - 4];
                float by4 = y - posY[i - 4];
                float magA = MathF.Sqrt(ax4 * ax4 + ay4 * ay4);
                float magB = MathF.Sqrt(bx4 * bx4 + by4 * by4);
                if (magA > 1f && magB > 1f)
                    cosDThetaLag4 = Math.Clamp((ax4 * bx4 + ay4 * by4) / (magA * magB), -1f, 1f);
            }

            // Proper bitmask extraction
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
            bool isOverlap = btn1 && btn2;

            bool pressEdge1 = !prevBtn1 && btn1;
            bool pressEdge2 = !prevBtn2 && btn2;
            bool releaseEdge1 = prevBtn1 && !btn1;
            bool releaseEdge2 = prevBtn2 && !btn2;
            bool pressEdge = pressEdge1 || pressEdge2;
            bool releaseEdge = releaseEdge1 || releaseEdge2;

            // Independent per-key hold tracking (fixes alternating-stream hold reset bug)
            float completedHoldMs = 0f;

            if (releaseEdge1)
            {
                float finished1 = isGap ? holdMs1 : Math.Min(holdMs1 + dt, 2000f);
                if (!isGap && finished1 > 0f)
                    completedHoldList.Add(finished1);
                completedHoldMs = Math.Max(completedHoldMs, finished1);
                holdMs1 = 0f;
            }
            else if (pressEdge1)
            {
                holdMs1 = 0f;
            }
            else if (btn1)
            {
                holdMs1 = isGap ? 0f : Math.Min(holdMs1 + dt, 2000f);
            }
            else
            {
                holdMs1 = 0f;
            }

            if (releaseEdge2)
            {
                float finished2 = isGap ? holdMs2 : Math.Min(holdMs2 + dt, 2000f);
                if (!isGap && finished2 > 0f)
                    completedHoldList.Add(finished2);
                completedHoldMs = Math.Max(completedHoldMs, finished2);
                holdMs2 = 0f;
            }
            else if (pressEdge2)
            {
                holdMs2 = 0f;
            }
            else if (btn2)
            {
                holdMs2 = isGap ? 0f : Math.Min(holdMs2 + dt, 2000f);
            }
            else
            {
                holdMs2 = 0f;
            }

            float lastIpiMs = 0f;
            if (pressEdge)
            {
                if (hasSeenPress && !isGap)
                {
                    lastIpiMs = Math.Min(timeSinceLastPressMs + dt, 5000f);
                    if (lastIpiMs > 0f && lastIpiMs <= 2000f)
                        ipiList.Add(lastIpiMs);
                }

                timeSinceLastPressMs = 0f;
                hasSeenPress = true;
                pressCount++;

                if (!isGap)
                {
                    pressSpeedList.Add(speed);
                    pressAccelList.Add(accelMag);
                    pressJerkList.Add(jerkMag);
                    pressTurnList.Add(1f - cosDTheta);
                }
            }
            else
            {
                timeSinceLastPressMs = Math.Min(timeSinceLastPressMs + dt, 5000f);
            }

            if (anyBtn)
            {
                anyBtnFrames++;
                if (isOverlap)
                    overlapFrames++;
            }

            bool active = anyBtn || speed > 0.08f;
            frameActive[i] = active;

            if (!isGap && active)
            {
                activeDurationMs += dtInt;
                if (!pressEdge)
                    nonPressSpeedList.Add(speed);
            }

            if (!isGap && speedLag4 > 0.10f)
                tremorRatioList.Add(jerkMag / (speedLag4 + 0.10f));

            int offset = i * FeatureCount;
            // Frametime & boundary features (6)
            allFeatures[offset + 0] = dtClamped / BaseFrameMs;
            allFeatures[offset + 1] = dtClamped / expectedFrameMs;
            allFeatures[offset + 2] = Math.Clamp(MathF.Log(1f + dt) / 5.0f, 0f, 3f);
            allFeatures[offset + 3] = isGap ? 0f : Math.Clamp(dtClamped - prevDtClamped, -50f, 50f) / BaseFrameMs;
            allFeatures[offset + 4] = isZeroDt ? 1f : 0f;
            allFeatures[offset + 5] = isGap ? 1f : 0f;

            // Spatial & 1-frame displacement (4)
            allFeatures[offset + 6] = Math.Clamp((x - 256f) / 256f, -2f, 2f);
            allFeatures[offset + 7] = Math.Clamp((y - 192f) / 192f, -2f, 2f);
            allFeatures[offset + 8] = Math.Clamp(dx / 512f, -2f, 2f);
            allFeatures[offset + 9] = Math.Clamp(dy / 384f, -2f, 2f);

            // 1-frame Kinematics (5) — asinh compression prevents NaN/outlier explosion
            allFeatures[offset + 10] = MathF.Asinh(vx / 1.5f);
            allFeatures[offset + 11] = MathF.Asinh(vy / 1.5f);
            allFeatures[offset + 12] = MathF.Asinh(speed / 1.5f);
            allFeatures[offset + 13] = MathF.Asinh(accelMag / 0.15f);
            allFeatures[offset + 14] = MathF.Asinh(jerkMag / 0.02f);

            // 1-frame Curvature (2)
            allFeatures[offset + 15] = sinDTheta;
            allFeatures[offset + 16] = cosDTheta;

            // Multi-lag Kinematics & Curvature (3)
            allFeatures[offset + 17] = MathF.Asinh(speedLag2 / 1.5f);
            allFeatures[offset + 18] = MathF.Asinh(speedLag4 / 1.5f);
            allFeatures[offset + 19] = cosDThetaLag4;

            // Keys & tapping dynamics (12)
            allFeatures[offset + 20] = m1 ? 1f : 0f;
            allFeatures[offset + 21] = m2 ? 1f : 0f;
            allFeatures[offset + 22] = k1 ? 1f : 0f;
            allFeatures[offset + 23] = k2 ? 1f : 0f;
            allFeatures[offset + 24] = pressEdge ? 1f : 0f;
            allFeatures[offset + 25] = releaseEdge ? 1f : 0f;
            allFeatures[offset + 26] = btn1 ? MathF.Log(1f + holdMs1) / 5.0f : 0f;
            allFeatures[offset + 27] = btn2 ? MathF.Log(1f + holdMs2) / 5.0f : 0f;
            allFeatures[offset + 28] = isOverlap ? 1f : 0f;
            allFeatures[offset + 29] = releaseEdge ? MathF.Log(1f + completedHoldMs) / 5.0f : 0f;
            allFeatures[offset + 30] = pressEdge ? MathF.Log(1f + lastIpiMs) / 6.0f : 0f;
            allFeatures[offset + 31] = MathF.Log(1f + timeSinceLastPressMs) / 6.0f;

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

        // Compute 24 replay-level global distributional statistics
        float[] globalStats = ComputeGlobalStats(
            n,
            dtNormList,
            dtHist,
            dtHistTotal,
            dtNormalBandCount,
            dtFastCount,
            zeroDtCount,
            completedHoldList,
            ipiList,
            anyBtnFrames,
            overlapFrames,
            pressCount,
            activeDurationMs,
            pressSpeedList,
            nonPressSpeedList,
            pressAccelList,
            pressJerkList,
            pressTurnList,
            tremorRatioList);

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

        // Random window dropout during training (teaches Stage 3 invariance to replay length K)
        if (useAug && augmentation!.WindowDropoutRate > 0f && chosenStarts.Count > 2)
        {
            float dropRate = Math.Clamp(augmentation.WindowDropoutRate, 0f, 0.5f);
            List<int> kept = new List<int>(chosenStarts.Count);

            for (int w = 0; w < chosenStarts.Count; w++)
            {
                if (rng.NextDouble() >= dropRate)
                    kept.Add(chosenStarts[w]);
            }

            if (kept.Count == 0)
                kept.Add(chosenStarts[rng.Next(chosenStarts.Count)]);

            chosenStarts = kept;
        }

        int windowCount = chosenStarts.Count;
        float[] featuresOut = new float[windowCount * windowSize * FeatureCount];
        float[] maskOut = new float[windowCount * windowSize];
        float[] relPosOut = new float[windowCount];
        int[] windowStartMsOut = new int[windowCount];
        int[] windowEndMsOut = new int[windowCount];
        int[] windowValidLengthsOut = new int[windowCount];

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
            windowValidLengthsOut[w] = validLen;
        }

        return new ReplayWindowData
        {
            Features = featuresOut,
            FrameMask = maskOut,
            WindowRelativePositions = relPosOut,
            WindowStartMs = windowStartMsOut,
            WindowEndMs = windowEndMsOut,
            WindowValidLengths = windowValidLengthsOut,
            ModContext = modContext,
            GlobalStats = globalStats,
            WindowCount = windowCount,
            WindowSize = windowSize,
            FeatureCount = FeatureCount
        };
    }

    /// <summary>
    /// Derives an exact geometric/key-symmetry TTA view directly from a base ReplayWindowData
    /// without re-running kinematics or GlobalStats sorting (~20x faster than re-extracting).
    /// </summary>
    public static ReplayWindowData DeriveSymmetryView(
        ReplayWindowData baseView,
        ReplaySymmetryTransform transform)
    {
        if (!transform.FlipX && !transform.FlipY && !transform.SwapKeys)
            return baseView;

        float[] features = new float[baseView.Features.Length];
        Array.Copy(baseView.Features, features, features.Length);

        bool flipSinDTheta = transform.FlipX ^ transform.FlipY;
        int wCount = baseView.WindowCount;
        int wSize = baseView.WindowSize;
        int fCount = baseView.FeatureCount;

        for (int w = 0; w < wCount; w++)
        {
            int validLen = w < baseView.WindowValidLengths.Length
                ? baseView.WindowValidLengths[w]
                : wSize;
            int winBase = w * wSize * fCount;

            for (int t = 0; t < validLen; t++)
            {
                int o = winBase + t * fCount;

                if (transform.FlipX)
                {
                    features[o + 6] = -features[o + 6];   // xNorm
                    features[o + 8] = -features[o + 8];   // dxNorm
                    features[o + 10] = -features[o + 10]; // asinh(vx)
                }

                if (transform.FlipY)
                {
                    features[o + 7] = -features[o + 7];   // yNorm
                    features[o + 9] = -features[o + 9];   // dyNorm
                    features[o + 11] = -features[o + 11]; // asinh(vy)
                }

                if (flipSinDTheta)
                    features[o + 15] = -features[o + 15]; // sinDTheta reverses under single reflection

                if (transform.SwapKeys)
                {
                    (features[o + 20], features[o + 21]) = (features[o + 21], features[o + 20]); // m1 <-> m2
                    (features[o + 22], features[o + 23]) = (features[o + 23], features[o + 22]); // k1 <-> k2
                    (features[o + 26], features[o + 27]) = (features[o + 27], features[o + 26]); // holdMs1 <-> holdMs2
                }
            }
        }

        float[] modContext = baseView.ModContext;
        if (transform.FlipY)
        {
            modContext = new float[baseView.ModContext.Length];
            Array.Copy(baseView.ModContext, modContext, modContext.Length);
            if (modContext.Length > 2)
                modContext[2] = 1f - modContext[2]; // Flip HR flag on vertical mirror
        }

        return new ReplayWindowData
        {
            Features = features,
            FrameMask = baseView.FrameMask,
            WindowRelativePositions = baseView.WindowRelativePositions,
            WindowStartMs = baseView.WindowStartMs,
            WindowEndMs = baseView.WindowEndMs,
            WindowValidLengths = baseView.WindowValidLengths,
            ModContext = modContext,
            GlobalStats = baseView.GlobalStats,
            WindowCount = baseView.WindowCount,
            WindowSize = baseView.WindowSize,
            FeatureCount = baseView.FeatureCount
        };
    }

    static float[] ComputeGlobalStats(
        int totalFrames,
        List<float> dtNormList,
        int[] dtHist,
        int dtHistTotal,
        int dtNormalBandCount,
        int dtFastCount,
        int zeroDtCount,
        List<float> completedHoldList,
        List<float> ipiList,
        int anyBtnFrames,
        int overlapFrames,
        int pressCount,
        long activeDurationMs,
        List<float> pressSpeedList,
        List<float> nonPressSpeedList,
        List<float> pressAccelList,
        List<float> pressJerkList,
        List<float> pressTurnList,
        List<float> tremorRatioList)
    {
        float[] stats = new float[GlobalStatsCount];

        // 1. Frametime distribution (7)
        if (dtNormList.Count > 0)
        {
            Span<float> dtSpan = CollectionsMarshal.AsSpan(dtNormList);
            dtSpan.Sort();

            float dtP10 = Quantile(dtSpan, 0.10f);
            float dtP25 = Quantile(dtSpan, 0.25f);
            float dtP50 = Quantile(dtSpan, 0.50f);
            float dtP75 = Quantile(dtSpan, 0.75f);
            float dtP90 = Quantile(dtSpan, 0.90f);

            stats[0] = Math.Clamp(dtP50, 0f, 4f);
            stats[1] = Math.Clamp(dtP75 - dtP25, 0f, 4f);
            stats[2] = Math.Clamp(dtP10, 0f, 4f);
            stats[3] = Math.Clamp(dtP90, 0f, 4f);
            stats[4] = dtNormalBandCount / (float)dtNormList.Count;
            stats[5] = dtFastCount / (float)dtNormList.Count;
        }

        if (dtHistTotal > 0)
        {
            float entropy = 0f;
            float invTotal = 1f / dtHistTotal;
            for (int b = 0; b < dtHist.Length; b++)
            {
                if (dtHist[b] > 0)
                {
                    float p = dtHist[b] * invTotal;
                    entropy -= p * MathF.Log(p);
                }
            }
            stats[6] = Math.Clamp(entropy / MathF.Log(dtHist.Length), 0f, 1f);
        }

        // 2. Tapping & hold distribution (8)
        if (completedHoldList.Count > 0)
        {
            Span<float> holdSpan = CollectionsMarshal.AsSpan(completedHoldList);
            holdSpan.Sort();

            float holdP10 = Quantile(holdSpan, 0.10f);
            float holdP25 = Quantile(holdSpan, 0.25f);
            float holdP50 = Quantile(holdSpan, 0.50f);
            float holdP75 = Quantile(holdSpan, 0.75f);

            ComputeMeanStd(holdSpan, out _, out float holdStd);

            int shortHoldCount = 0;
            for (int i = 0; i < holdSpan.Length; i++)
            {
                if (holdSpan[i] <= 20f) shortHoldCount++;
                else break; // sorted ascending
            }

            stats[7] = MathF.Log(1f + Math.Max(0f, holdP50)) / 5.0f;
            stats[8] = MathF.Log(1f + Math.Max(0f, holdStd)) / 5.0f;
            stats[9] = MathF.Log(1f + Math.Max(0f, holdP75 - holdP25)) / 5.0f;
            stats[10] = MathF.Log(1f + Math.Max(0f, holdP10)) / 5.0f;
            stats[11] = shortHoldCount / (float)holdSpan.Length;
        }

        stats[12] = anyBtnFrames > 0 ? overlapFrames / (float)anyBtnFrames : 0f;

        if (ipiList.Count > 1)
        {
            ComputeMeanStd(CollectionsMarshal.AsSpan(ipiList), out float ipiMean, out float ipiStd);
            stats[13] = Math.Clamp(ipiStd / Math.Max(1f, ipiMean), 0f, 3f);
        }

        float activeSec = Math.Max(1f, activeDurationMs / 1000f);
        stats[14] = MathF.Log(1f + pressCount / activeSec) / 3.0f;

        // 3. Cursor-to-click coupling & micro-tremor (9)
        if (pressSpeedList.Count > 0)
        {
            Span<float> s = CollectionsMarshal.AsSpan(pressSpeedList);
            s.Sort();
            stats[15] = MathF.Asinh(Quantile(s, 0.50f) / 1.5f);
            stats[16] = MathF.Asinh(Math.Max(0f, Quantile(s, 0.75f) - Quantile(s, 0.25f)) / 1.5f);
        }

        if (nonPressSpeedList.Count > 0)
        {
            Span<float> s = CollectionsMarshal.AsSpan(nonPressSpeedList);
            s.Sort();
            stats[17] = MathF.Asinh(Quantile(s, 0.50f) / 1.5f);
            stats[18] = MathF.Asinh(Math.Max(0f, Quantile(s, 0.75f) - Quantile(s, 0.25f)) / 1.5f);
        }

        if (pressAccelList.Count > 0)
        {
            Span<float> s = CollectionsMarshal.AsSpan(pressAccelList);
            s.Sort();
            stats[19] = MathF.Asinh(Quantile(s, 0.50f) / 0.15f);
        }

        if (pressJerkList.Count > 0)
        {
            Span<float> s = CollectionsMarshal.AsSpan(pressJerkList);
            s.Sort();
            stats[20] = MathF.Asinh(Quantile(s, 0.50f) / 0.02f);
        }

        if (pressTurnList.Count > 0)
        {
            Span<float> s = CollectionsMarshal.AsSpan(pressTurnList);
            s.Sort();
            stats[21] = Math.Clamp(Quantile(s, 0.50f), 0f, 2f);
        }

        if (tremorRatioList.Count > 0)
        {
            Span<float> s = CollectionsMarshal.AsSpan(tremorRatioList);
            s.Sort();
            stats[22] = MathF.Asinh(Quantile(s, 0.50f) / 0.05f);
        }

        stats[23] = totalFrames > 0 ? zeroDtCount / (float)totalFrames : 0f;

        for (int i = 0; i < stats.Length; i++)
        {
            if (!float.IsFinite(stats[i]))
                stats[i] = 0f;
        }

        return stats;
    }

    static float Quantile(ReadOnlySpan<float> sorted, float q)
    {
        if (sorted.IsEmpty)
            return 0f;

        if (sorted.Length == 1)
            return sorted[0];

        float pos = Math.Clamp(q, 0f, 1f) * (sorted.Length - 1);
        int lo = (int)MathF.Floor(pos);
        int hi = Math.Min(sorted.Length - 1, lo + 1);
        float frac = pos - lo;
        return sorted[lo] + (sorted[hi] - sorted[lo]) * frac;
    }

    static void ComputeMeanStd(ReadOnlySpan<float> values, out float mean, out float std)
    {
        if (values.IsEmpty)
        {
            mean = 0f;
            std = 0f;
            return;
        }

        double sum = 0;
        for (int i = 0; i < values.Length; i++)
            sum += values[i];

        double m = sum / values.Length;
        double varSum = 0;
        for (int i = 0; i < values.Length; i++)
        {
            double d = values[i] - m;
            varSum += d * d;
        }

        mean = (float)m;
        std = (float)Math.Sqrt(varSum / values.Length);
    }
}

