namespace NanoSakura;

public static class SamplingUtils
{
    private static readonly Random _rng = new();

    public static int ArgMax(float[] logits)
    {
        int bestIdx = 0;
        float bestVal = logits[0];
        for (int i = 1; i < logits.Length; i++)
        {
            if (logits[i] > bestVal)
            {
                bestVal = logits[i];
                bestIdx = i;
            }
        }
        return bestIdx;
    }

    public static void Softmax(float[] logits)
    {
        float max = logits.Max();
        double sum = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            logits[i] = MathF.Exp(logits[i] - max);
            sum += logits[i];
        }
        float invSum = (float)(1.0 / sum);
        for (int i = 0; i < logits.Length; i++)
            logits[i] *= invSum;
    }

    public static void ApplyRepetitionPenalty(
        float[] logits, List<int> prevTokens, float penalty)
    {
        var seen = new HashSet<int>(prevTokens);
        foreach (int tok in seen)
        {
            if (tok < 0 || tok >= logits.Length) continue;
            if (logits[tok] > 0)
                logits[tok] /= penalty;
            else
                logits[tok] *= penalty;
        }
    }

    public static void TopKFilter(float[] logits, int k)
    {
        if (k <= 0 || k >= logits.Length) return;

        // 找第 k 大的值
        float[] sorted = (float[])logits.Clone();
        Array.Sort(sorted);
        float threshold = sorted[sorted.Length - k];

        for (int i = 0; i < logits.Length; i++)
        {
            if (logits[i] < threshold)
                logits[i] = float.NegativeInfinity;
        }
    }

    public static void TopPFilter(float[] logits, float p)
    {
        if (p >= 1.0f) return;

        // 排序索引
        var indices = Enumerable.Range(0, logits.Length).ToArray();
        Array.Sort(indices, (a, b) => logits[b].CompareTo(logits[a]));

        // 计算 softmax 后的累积概率
        float[] sorted = new float[logits.Length];
        for (int i = 0; i < logits.Length; i++)
            sorted[i] = logits[indices[i]];

        Softmax(sorted);

        float cumSum = 0;
        int cutoff = logits.Length;
        for (int i = 0; i < sorted.Length; i++)
        {
            cumSum += sorted[i];
            if (cumSum > p)
            {
                cutoff = i + 1;
                break;
            }
        }

        // 将 cutoff 之后的设为 -inf
        for (int i = cutoff; i < logits.Length; i++)
            logits[indices[i]] = float.NegativeInfinity;
    }

    public static int Sample(float[] logits, float temperature = 1.0f,
                             int topK = 0, float topP = 1.0f)
    {
        // Temperature
        if (temperature != 1.0f && temperature > 0)
        {
            float invT = 1.0f / temperature;
            for (int i = 0; i < logits.Length; i++)
                logits[i] *= invT;
        }

        TopKFilter(logits, topK);
        TopPFilter(logits, topP);
        Softmax(logits);

        // 按概率采样
        double r = _rng.NextDouble();
        double cum = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            cum += logits[i];
            if (r <= cum)
                return i;
        }
        return logits.Length - 1;
    }
}