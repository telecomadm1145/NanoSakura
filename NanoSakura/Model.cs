using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace NanoSakura;

public class NanoSakuraSeq2SeqModel : IDisposable
{
    private readonly ModelConfig _cfg;
    private readonly InferenceSession _encoderSession;
    private readonly InferenceSession _crossKvSession;
    private readonly InferenceSession _decoderSession;

    public ModelConfig Config => _cfg;

    public NanoSakuraSeq2SeqModel(string onnxDir, bool useGpu = false, int numThreads = 0)
    {
        _cfg = ModelConfig.Load(Path.Combine(onnxDir, "config.json"));

        var sessionOpts = new SessionOptions();
        sessionOpts.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;

        if (numThreads > 0)
        {
            sessionOpts.IntraOpNumThreads = numThreads;
            sessionOpts.InterOpNumThreads = numThreads;
        }

        if (useGpu)
        {
            sessionOpts.AppendExecutionProvider_CUDA(0);
        }

        Console.WriteLine($"加载 ONNX 模型: {onnxDir}");
        _encoderSession = new InferenceSession(
            Path.Combine(onnxDir, "encoder.onnx"), sessionOpts);
        _crossKvSession = new InferenceSession(
            Path.Combine(onnxDir, "cross_kv.onnx"), sessionOpts);
        _decoderSession = new InferenceSession(
            Path.Combine(onnxDir, "decoder_step.onnx"), sessionOpts);
        Console.WriteLine("  ✅ 加载完成");
    }

    // ================================================================
    // 编码器
    // ================================================================
    public float[] Encode(long[] inputIds, long[] attentionMask, int batchSize, int seqLen)
    {
        var idsTensor = new DenseTensor<long>(inputIds, [batchSize, seqLen]);
        var maskTensor = new DenseTensor<long>(attentionMask, [batchSize, seqLen]);

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", idsTensor),
            NamedOnnxValue.CreateFromTensor("attention_mask", maskTensor),
        };

        using var results = _encoderSession.Run(inputs);
        var output = results.First().AsTensor<float>();
        return output.ToArray();
    }

    // ================================================================
    // Cross KV 计算
    // ================================================================
    public (float[] allK, float[] allV) ComputeCrossKV(
        float[] encoderHidden, int batchSize, int seqLen)
    {
        var tensor = new DenseTensor<float>(
            encoderHidden, [batchSize, seqLen, _cfg.DModel]);

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("encoder_hidden_states", tensor),
        };

        using var ckvResults = _crossKvSession.Run(inputs);
        var resultsList = ckvResults.ToList();

        var allK = resultsList[0].AsTensor<float>().ToArray();
        var allV = resultsList[1].AsTensor<float>().ToArray();
        return (allK, allV);
    }

    // ================================================================
    // 解码器单步
    // ================================================================
    public (float[] logits, float[] newConv, float[] newSsm) DecoderStep(
        long[] tokenId, bool[] crossMask,
        float[] allK, float[] allV,
        float[] convStates, float[] ssmStates,
        int batchSize, int srcLen)
    {
        int L = _cfg.DecLayers;
        int H = _cfg.NumHeads;
        int Dh = _cfg.HeadDim;
        int Hh = _cfg.NSsmHeads;
        int N = _cfg.DState;
        int P = _cfg.SsmHeadDim;
        int K = _cfg.ConvKernel;
        int cd = _cfg.ConvDim;

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("dec_token_id",
                new DenseTensor<long>(tokenId, [batchSize, 1])),

            NamedOnnxValue.CreateFromTensor("cross_mask",
                new DenseTensor<bool>(crossMask, [batchSize, 1, 1, srcLen])),

            NamedOnnxValue.CreateFromTensor("all_k_enc",
                new DenseTensor<float>(allK, [L, batchSize, H, srcLen, Dh])),

            NamedOnnxValue.CreateFromTensor("all_v_enc",
                new DenseTensor<float>(allV, [L, batchSize, H, srcLen, Dh])),

            NamedOnnxValue.CreateFromTensor("all_conv_states",
                new DenseTensor<float>(convStates, [L, batchSize, K - 1, cd])),

            NamedOnnxValue.CreateFromTensor("all_ssm_states",
                new DenseTensor<float>(ssmStates, [L, batchSize, Hh, N, P])),
        };

        using var results = _decoderSession.Run(inputs);
        var resultsList = results.ToList();

        var logits = resultsList[0].AsTensor<float>().ToArray();
        var newConv = resultsList[1].AsTensor<float>().ToArray();
        var newSsm = resultsList[2].AsTensor<float>().ToArray();

        return (logits, newConv, newSsm);
    }

    // ================================================================
    // 自回归生成
    // ================================================================
    public List<int> Generate(
        long[] inputIds,
        long[] attentionMask,
        int batchSize,
        int srcLen,
        int maxNewTokens = 128,
        bool greedy = true,
        float temperature = 1.0f,
        int topK = 0,
        float topP = 1.0f,
        float repetitionPenalty = 1.0f)
    {
        int L = _cfg.DecLayers;
        int H = _cfg.NumHeads;
        int Dh = _cfg.HeadDim;
        int Hh = _cfg.NSsmHeads;
        int N = _cfg.DState;
        int P = _cfg.SsmHeadDim;
        int K = _cfg.ConvKernel;
        int cd = _cfg.ConvDim;
        int V = _cfg.VocabSize;

        // 1) 编码
        float[] encHidden = Encode(inputIds, attentionMask, batchSize, srcLen);

        // 2) Cross KV
        var (allK, allV) = ComputeCrossKV(encHidden, batchSize, srcLen);

        // 3) 初始化 Mamba 状态
        float[] convStates = new float[L * batchSize * (K - 1) * cd];
        float[] ssmStates = new float[L * batchSize * Hh * N * P];

        // Cross mask
        bool[] crossMask = new bool[batchSize * srcLen];
        for (int i = 0; i < batchSize * srcLen; i++)
            crossMask[i] = attentionMask[i] != 0;

        // 4) 自回归循环
        var generated = new List<int> { _cfg.BosTokenId };
        long[] curToken = [_cfg.BosTokenId];
        var allGenerated = new List<int> { _cfg.BosTokenId };

        for (int step = 0; step < maxNewTokens; step++)
        {
            var (logits, newConv, newSsm) = DecoderStep(
                curToken, crossMask, allK, allV,
                convStates, ssmStates,
                batchSize, srcLen);

            convStates = newConv;
            ssmStates = newSsm;

            // 提取最后一步的 logits: (B, 1, V) → 取 [0, 0, :]
            float[] stepLogits = new float[V];
            Array.Copy(logits, 0, stepLogits, 0, V);

            // 重复惩罚
            if (repetitionPenalty != 1.0f)
            {
                SamplingUtils.ApplyRepetitionPenalty(
                    stepLogits, allGenerated, repetitionPenalty);
            }

            int nextToken;
            if (greedy)
            {
                nextToken = SamplingUtils.ArgMax(stepLogits);
            }
            else
            {
                nextToken = SamplingUtils.Sample(
                    stepLogits, temperature, topK, topP);
            }

            generated.Add(nextToken);
            allGenerated.Add(nextToken);
            curToken = [(long)nextToken];

            if (nextToken == _cfg.EosTokenId)
                break;
        }

        return generated;
    }

    // ================================================================
    // 流式生成
    // ================================================================
    public IEnumerable<int> GenerateStreaming(
        long[] inputIds,
        long[] attentionMask,
        int batchSize,
        int srcLen,
        int maxNewTokens = 128,
        bool greedy = true,
        float temperature = 1.0f)
    {
        int L = _cfg.DecLayers;
        int K = _cfg.ConvKernel;
        int cd = _cfg.ConvDim;
        int Hh = _cfg.NSsmHeads;
        int N = _cfg.DState;
        int P = _cfg.SsmHeadDim;
        int V = _cfg.VocabSize;

        float[] encHidden = Encode(inputIds, attentionMask, batchSize, srcLen);
        var (allK, allV) = ComputeCrossKV(encHidden, batchSize, srcLen);

        float[] convStates = new float[L * batchSize * (K - 1) * cd];
        float[] ssmStates = new float[L * batchSize * Hh * N * P];

        bool[] crossMask = new bool[batchSize * srcLen];
        for (int i = 0; i < batchSize * srcLen; i++)
            crossMask[i] = attentionMask[i] != 0;

        long[] curToken = [_cfg.BosTokenId];
        yield return _cfg.BosTokenId;

        for (int step = 0; step < maxNewTokens; step++)
        {
            var (logits, newConv, newSsm) = DecoderStep(
                curToken, crossMask, allK, allV,
                convStates, ssmStates, batchSize, srcLen);

            convStates = newConv;
            ssmStates = newSsm;

            float[] stepLogits = new float[V];
            Array.Copy(logits, 0, stepLogits, 0, V);

            int nextToken = greedy
                ? SamplingUtils.ArgMax(stepLogits)
                : SamplingUtils.Sample(stepLogits, temperature, 0, 1.0f);

            yield return nextToken;

            if (nextToken == _cfg.EosTokenId)
                yield break;

            curToken = [(long)nextToken];
        }
    }

    public void Dispose()
    {
        _encoderSession?.Dispose();
        _crossKvSession?.Dispose();
        _decoderSession?.Dispose();
    }
}