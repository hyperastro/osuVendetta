namespace osuVendetta.Core.Training.Utility;

public static class AntiCheatMetrics
{
    /// <summary>
    /// Computes exact ROC-AUC via sorted rank / trapezoidal integration.
    /// </summary>
    public static float ComputeRocAuc(IReadOnlyList<float> scores, IReadOnlyList<bool> labels)
    {
        int n = scores.Count;
        if (n == 0)
            return 0f;

        int totalPos = 0;
        int totalNeg = 0;
        for (int i = 0; i < n; i++)
        {
            if (labels[i]) totalPos++;
            else totalNeg++;
        }

        if (totalPos == 0 || totalNeg == 0)
            return 0f;

        int[] order = Enumerable.Range(0, n).ToArray();
        Array.Sort(order, (a, b) => scores[b].CompareTo(scores[a]));

        double tp = 0;
        double fp = 0;
        double prevTp = 0;
        double prevFp = 0;
        double auc = 0;

        for (int i = 0; i < n; i++)
        {
            if (labels[order[i]]) tp++;
            else fp++;

            bool nextDiff = i == n - 1 || scores[order[i]] != scores[order[i + 1]];
            if (nextDiff)
            {
                auc += (fp - prevFp) * (tp + prevTp) * 0.5;
                prevTp = tp;
                prevFp = fp;
            }
        }

        return (float)(auc / ((double)totalPos * totalNeg));
    }

    /// <summary>
    /// Computes exact Precision-Recall AUC (Average Precision).
    /// </summary>
    public static float ComputePrAuc(IReadOnlyList<float> scores, IReadOnlyList<bool> labels)
    {
        int n = scores.Count;
        if (n == 0)
            return 0f;

        int totalPos = 0;
        for (int i = 0; i < n; i++)
            if (labels[i]) totalPos++;

        if (totalPos == 0)
            return 0f;

        int[] order = Enumerable.Range(0, n).ToArray();
        Array.Sort(order, (a, b) => scores[b].CompareTo(scores[a]));

        double tp = 0;
        double fp = 0;
        double prevRecall = 0;
        double ap = 0;

        for (int i = 0; i < n; i++)
        {
            if (labels[order[i]]) tp++;
            else fp++;

            bool nextDiff = i == n - 1 || scores[order[i]] != scores[order[i + 1]];
            if (nextDiff)
            {
                double recall = tp / totalPos;
                double precision = tp / Math.Max(1.0, tp + fp);
                ap += (recall - prevRecall) * precision;
                prevRecall = recall;
            }
        }

        return (float)ap;
    }

    /// <summary>
    /// Computes Recall (TPR) at a target False Positive Rate ceiling (e.g. 0.01 = 1% FPR).
    /// Critical for live anti-cheat scanning where false accusations must stay near zero.
    /// </summary>
    public static float ComputeRecallAtFpr(IReadOnlyList<float> scores, IReadOnlyList<bool> labels, float maxFpr)
    {
        return ComputeRecallAndThresholdAtFpr(scores, labels, maxFpr).Recall;
    }

    /// <summary>
    /// Computes both Recall (TPR) and the operating probability threshold at a target FPR ceiling.
    /// </summary>
    public static (float Recall, float Threshold) ComputeRecallAndThresholdAtFpr(
        IReadOnlyList<float> scores,
        IReadOnlyList<bool> labels,
        float maxFpr)
    {
        int n = scores.Count;
        if (n == 0)
            return (0f, 1f);

        int totalPos = 0;
        int totalNeg = 0;
        for (int i = 0; i < n; i++)
        {
            if (labels[i]) totalPos++;
            else totalNeg++;
        }

        if (totalPos == 0 || totalNeg == 0)
            return (0f, 1f);

        int[] order = Enumerable.Range(0, n).ToArray();
        Array.Sort(order, (a, b) => scores[b].CompareTo(scores[a]));

        double tp = 0;
        double fp = 0;
        double bestRecall = 0;
        float bestThreshold = 1f;

        for (int i = 0; i < n; i++)
        {
            if (labels[order[i]]) tp++;
            else fp++;

            bool nextDiff = i == n - 1 || scores[order[i]] != scores[order[i + 1]];
            if (nextDiff)
            {
                double fpr = fp / totalNeg;
                if (fpr <= maxFpr)
                {
                    bestRecall = tp / totalPos;
                    bestThreshold = scores[order[i]];
                }
                else
                {
                    break;
                }
            }
        }

        return ((float)bestRecall, bestThreshold);
    }
}

