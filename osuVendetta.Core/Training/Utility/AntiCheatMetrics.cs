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
    /// Summary of classification metrics at a specific operating threshold.
    /// </summary>
    public readonly record struct ThresholdOperatingPoint(
        float TargetFpr,
        float ActualFpr,
        float Threshold,
        float Recall,
        float Precision,
        float F1,
        int TruePositives,
        int FalsePositives,
        int TrueNegatives,
        int FalseNegatives);

    /// <summary>
    /// Computes both Recall (TPR) and the strictest operating probability threshold achieving
    /// that recall at or below <paramref name="maxFpr"/>.
    /// </summary>
    public static (float Recall, float Threshold) ComputeRecallAndThresholdAtFpr(
        IReadOnlyList<float> scores,
        IReadOnlyList<bool> labels,
        float maxFpr)
    {
        ThresholdOperatingPoint op = ComputeOperatingPointAtFpr(scores, labels, maxFpr);
        return (op.Recall, op.Threshold);
    }

    /// <summary>
    /// Computes full confusion-matrix metrics and the strictest operating threshold achieving
    /// maximum recall while keeping FPR &lt;= <paramref name="maxFpr"/>.
    /// Never lowers the threshold across negative samples that provide zero additional recall.
    /// </summary>
    public static ThresholdOperatingPoint ComputeOperatingPointAtFpr(
        IReadOnlyList<float> scores,
        IReadOnlyList<bool> labels,
        float maxFpr)
    {
        int n = scores.Count;
        if (n == 0)
            return new ThresholdOperatingPoint(maxFpr, 0f, 1f, 0f, 0f, 0f, 0, 0, 0, 0);

        int totalPos = 0;
        int totalNeg = 0;
        for (int i = 0; i < n; i++)
        {
            if (labels[i]) totalPos++;
            else totalNeg++;
        }

        if (totalPos == 0 || totalNeg == 0)
            return new ThresholdOperatingPoint(maxFpr, 0f, 1f, 0f, 0f, 0f, 0, 0, totalNeg, totalPos);

        int[] order = Enumerable.Range(0, n).ToArray();
        Array.Sort(order, (a, b) => scores[b].CompareTo(scores[a]));

        int tp = 0;
        int fp = 0;
        int bestTp = 0;
        int bestFp = 0;
        float bestThreshold = 1f;

        for (int i = 0; i < n; i++)
        {
            if (labels[order[i]]) tp++;
            else fp++;

            bool nextDiff = i == n - 1 || scores[order[i]] != scores[order[i + 1]];
            if (nextDiff)
            {
                double fpr = fp / (double)totalNeg;
                if (fpr <= maxFpr + 1e-12)
                {
                    // Only lower the threshold when recall strictly increases so we never
                    // absorb extra false positives for zero recall gain.
                    if (tp > bestTp)
                    {
                        bestTp = tp;
                        bestFp = fp;
                        bestThreshold = scores[order[i]];
                    }
                }
                else
                {
                    break;
                }
            }
        }

        // If no positive could be captured within maxFpr, place threshold strictly above the highest negative score
        if (bestTp == 0)
        {
            float maxNegScore = 0f;
            for (int i = 0; i < n; i++)
                if (!labels[i] && scores[i] > maxNegScore)
                    maxNegScore = scores[i];

            bestThreshold = Math.Clamp(MathF.BitIncrement(maxNegScore), 0f, 1f);
        }

        int bestTn = totalNeg - bestFp;
        int bestFn = totalPos - bestTp;
        float actualFpr = bestFp / (float)totalNeg;
        float recall = bestTp / (float)totalPos;
        float precision = bestTp + bestFp > 0 ? bestTp / (float)(bestTp + bestFp) : 0f;
        float f1 = F1Score.CalculateF1Score(bestTp, bestFp, bestFn);

        return new ThresholdOperatingPoint(
            TargetFpr: maxFpr,
            ActualFpr: actualFpr,
            Threshold: bestThreshold,
            Recall: recall,
            Precision: precision,
            F1: f1,
            TruePositives: bestTp,
            FalsePositives: bestFp,
            TrueNegatives: bestTn,
            FalseNegatives: bestFn);
    }

    /// <summary>
    /// Fits a single positive scalar temperature T on validation replay logits via
    /// coarse log-grid search + golden-section refinement minimizing binary NLL.
    /// Returns (Temperature, UncalibratedNll, CalibratedNll).
    /// </summary>
    public static (float Temperature, float UncalibratedNll, float CalibratedNll) FitTemperature(
        IReadOnlyList<float> logits,
        IReadOnlyList<bool> labels,
        float minTemp = 0.25f,
        float maxTemp = 4.0f)
    {
        int n = logits.Count;
        if (n < 4)
            return (1.0f, 0f, 0f);

        int pos = 0;
        for (int i = 0; i < n; i++)
            if (labels[i]) pos++;

        if (pos == 0 || pos == n)
            return (1.0f, 0f, 0f);

        double baseNll = ComputeLogitNll(logits, labels, 1.0);

        // Coarse log-spaced grid search to bracket global minimum
        const int gridSteps = 32;
        double logMin = Math.Log(minTemp);
        double logMax = Math.Log(maxTemp);
        double bestLogT = 0.0;
        double bestGridNll = baseNll;
        int bestIdx = -1;

        for (int i = 0; i <= gridSteps; i++)
        {
            double logT = logMin + (logMax - logMin) * (i / (double)gridSteps);
            double t = Math.Exp(logT);
            double nll = ComputeLogitNll(logits, labels, t);
            if (nll < bestGridNll)
            {
                bestGridNll = nll;
                bestLogT = logT;
                bestIdx = i;
            }
        }

        double step = (logMax - logMin) / gridSteps;
        double lo = bestIdx <= 0 ? logMin : Math.Max(logMin, bestLogT - step);
        double hi = bestIdx >= gridSteps ? logMax : Math.Min(logMax, bestLogT + step);

        // Golden-section refinement in log-temperature space
        const double invPhi = 0.6180339887498949;
        double c = hi - (hi - lo) * invPhi;
        double d = lo + (hi - lo) * invPhi;
        double fc = ComputeLogitNll(logits, labels, Math.Exp(c));
        double fd = ComputeLogitNll(logits, labels, Math.Exp(d));

        for (int iter = 0; iter < 40; iter++)
        {
            if (fc < fd)
            {
                hi = d;
                d = c;
                fd = fc;
                c = hi - (hi - lo) * invPhi;
                fc = ComputeLogitNll(logits, labels, Math.Exp(c));
            }
            else
            {
                lo = c;
                c = d;
                fc = fd;
                d = lo + (hi - lo) * invPhi;
                fd = ComputeLogitNll(logits, labels, Math.Exp(d));
            }
        }

        double optimalT = Math.Exp(0.5 * (lo + hi));
        double optimalNll = ComputeLogitNll(logits, labels, optimalT);

        if (!double.IsFinite(optimalNll) || optimalNll >= baseNll)
            return (1.0f, (float)baseNll, (float)baseNll);

        return ((float)optimalT, (float)baseNll, (float)optimalNll);
    }

    /// <summary>
    /// Fits 2-parameter Platt calibration (Temperature T and LogitBias b) such that
    /// p = sigmoid((logit + b) / T) minimizes L2-regularized binary NLL via damped Newton's method.
    /// Corrects both over/under-confidence (T) and prior/weighting intercept shifts (b).
    /// </summary>
    public static (float Temperature, float LogitBias, float UncalibratedNll, float CalibratedNll) FitPlattCalibration(
        IReadOnlyList<float> logits,
        IReadOnlyList<bool> labels,
        float minTemp = 0.25f,
        float maxTemp = 4.0f,
        float maxAbsBias = 3.0f)
    {
        int n = logits.Count;
        if (n < 8)
        {
            (float tOnly, float uNll, float cNll) = FitTemperature(logits, labels, minTemp, maxTemp);
            return (tOnly, 0f, uNll, cNll);
        }

        int pos = 0;
        for (int i = 0; i < n; i++)
            if (labels[i]) pos++;

        if (pos == 0 || pos == n)
            return (1.0f, 0f, 0f, 0f);

        double baseNll = ComputePlattNll(logits, labels, scale: 1.0, intercept: 0.0);

        // Optimize convex objective in (a, c) where z' = a * z + c, with a = 1/T, c = b/T
        double minA = 1.0 / Math.Max(0.1, maxTemp);
        double maxA = 1.0 / Math.Max(0.1, minTemp);
        double a = 1.0;
        double c = 0.0;
        const double reg = 1e-3; // mild prior toward (a=1, c=0) prevents runaway on near-separable sets

        for (int iter = 0; iter < 30; iter++)
        {
            double gA = reg * (a - 1.0);
            double gC = reg * c;
            double hAA = reg;
            double hAC = 0.0;
            double hCC = reg;
            double invN = 1.0 / n;

            for (int i = 0; i < n; i++)
            {
                double z = logits[i];
                double y = labels[i] ? 1.0 : 0.0;
                double s = a * z + c;
                double p = SigmoidDouble(s);
                double diff = (p - y) * invN;
                double w = Math.Max(p * (1.0 - p), 1e-9) * invN;

                gA += diff * z;
                gC += diff;
                hAA += w * z * z;
                hAC += w * z;
                hCC += w;
            }

            double det = hAA * hCC - hAC * hAC;
            if (!double.IsFinite(det) || det < 1e-12)
                break;

            double stepA = (hCC * gA - hAC * gC) / det;
            double stepC = (-hAC * gA + hAA * gC) / det;

            double currentObj = ComputePlattObjective(logits, labels, a, c, reg);
            double alpha = 1.0;
            bool accepted = false;

            for (int ls = 0; ls < 10; ls++)
            {
                double candA = Math.Clamp(a - alpha * stepA, minA, maxA);
                double maxAbsC = maxAbsBias * candA;
                double candC = Math.Clamp(c - alpha * stepC, -maxAbsC, maxAbsC);
                double candObj = ComputePlattObjective(logits, labels, candA, candC, reg);

                if (double.IsFinite(candObj) && candObj <= currentObj)
                {
                    a = candA;
                    c = candC;
                    accepted = true;
                    break;
                }

                alpha *= 0.5;
            }

            if (!accepted || (Math.Abs(alpha * stepA) < 1e-7 && Math.Abs(alpha * stepC) < 1e-7))
                break;
        }

        double calNll = ComputePlattNll(logits, labels, a, c);
        if (!double.IsFinite(calNll) || calNll >= baseNll)
        {
            (float tOnly, float uNll, float cNll) = FitTemperature(logits, labels, minTemp, maxTemp);
            return (tOnly, 0f, uNll, cNll);
        }

        double temperature = Math.Clamp(1.0 / a, minTemp, maxTemp);
        double logitBias = Math.Clamp(c / a, -maxAbsBias, maxAbsBias);
        return ((float)temperature, (float)logitBias, (float)baseNll, (float)calNll);
    }

    static double ComputePlattObjective(IReadOnlyList<float> logits, IReadOnlyList<bool> labels, double a, double c, double reg)
    {
        double nll = ComputePlattNll(logits, labels, a, c);
        return nll + 0.5 * reg * ((a - 1.0) * (a - 1.0) + c * c);
    }

    static double ComputePlattNll(IReadOnlyList<float> logits, IReadOnlyList<bool> labels, double scale, double intercept)
    {
        double sum = 0.0;

        for (int i = 0; i < logits.Count; i++)
        {
            double z = logits[i] * scale + intercept;
            double y = labels[i] ? 1.0 : 0.0;
            double softplus = z > 0.0
                ? z + Math.Log(1.0 + Math.Exp(-z))
                : Math.Log(1.0 + Math.Exp(z));
            sum += softplus - y * z;
        }

        return sum / Math.Max(1, logits.Count);
    }

    static double SigmoidDouble(double x)
    {
        if (x >= 0.0)
        {
            double z = Math.Exp(-x);
            return 1.0 / (1.0 + z);
        }

        double ez = Math.Exp(x);
        return ez / (1.0 + ez);
    }

    static double ComputeLogitNll(IReadOnlyList<float> logits, IReadOnlyList<bool> labels, double temperature)
    {
        double invT = 1.0 / Math.Max(1e-4, temperature);
        double sum = 0.0;

        for (int i = 0; i < logits.Count; i++)
        {
            double z = logits[i] * invT;
            double y = labels[i] ? 1.0 : 0.0;
            // Numerically stable softplus(z) - y * z
            double softplus = z > 0.0
                ? z + Math.Log(1.0 + Math.Exp(-z))
                : Math.Log(1.0 + Math.Exp(z));
            sum += softplus - y * z;
        }

        return sum / Math.Max(1, logits.Count);
    }
}

