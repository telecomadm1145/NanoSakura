using System.Diagnostics;

namespace NanoSakura;

public class NanoSakuraTranslator : IDisposable
{
    private readonly NanoSakuraSeq2SeqModel _engine;
    private readonly HfTokenizer _tokenizer;

    public NanoSakuraTranslator(string onnxDir, string tokenizerDir,
                            bool useGpu = false, int numThreads = 0)
    {
        _engine = new NanoSakuraSeq2SeqModel(onnxDir, useGpu, numThreads);
        _tokenizer = new HfTokenizer(tokenizerDir);
    }

    /// <summary>
    /// 翻译单句
    /// </summary>
    public string Translate(string text, int maxNewTokens = 128,
                            bool greedy = true, float temperature = 1.0f)
    {
        var sw = Stopwatch.StartNew();

        // Tokenize
        var inputTokens = _tokenizer.Encode(text + "<eos>");
        int seqLen = inputTokens.Count;

        long[] inputIds = inputTokens.Select(x => (long)x).ToArray();
        long[] attentionMask = Enumerable.Repeat(1L, seqLen).ToArray();

        // 生成
        List<int> outputIds = _engine.Generate(
            inputIds, attentionMask,
            batchSize: 1, srcLen: seqLen,
            maxNewTokens: maxNewTokens,
            greedy: greedy,
            temperature: temperature);

        sw.Stop();

        // 解码
        string result = _tokenizer.Decode(outputIds);

        double tokPerSec = outputIds.Count / sw.Elapsed.TotalSeconds;
        Console.Error.WriteLine(
            $"  [{sw.Elapsed.TotalSeconds:F2}s, {outputIds.Count} tokens, " +
            $"{tokPerSec:F1} tok/s]");

        return result;
    }

    /// <summary>
    /// 流式翻译
    /// </summary>
    public IEnumerable<string> TranslateStreaming(
        string text, int maxNewTokens = 128,
        bool greedy = true, float temperature = 1.0f)
    {
        var inputTokens = _tokenizer.Encode(text + "<eos>");
        int seqLen = inputTokens.Count;

        long[] inputIds = inputTokens.Select(x => (long)x).ToArray();
        long[] attentionMask = Enumerable.Repeat(1L, seqLen).ToArray();

        var collected = new List<int>();

        foreach (int tokenId in _engine.GenerateStreaming(
            inputIds, attentionMask,
            batchSize: 1, srcLen: seqLen,
            maxNewTokens: maxNewTokens,
            greedy: greedy,
            temperature: temperature))
        {
            collected.Add(tokenId);
            yield return _tokenizer.Decode(collected);
        }
    }

    /// <summary>
    /// 批量翻译文件
    /// </summary>
    public void TranslateFile(string inputFile, string outputFile,
                              int maxNewTokens = 128)
    {
        var lines = File.ReadAllLines(inputFile)
                        .Where(l => !string.IsNullOrWhiteSpace(l))
                        .ToArray();

        Console.WriteLine($"翻译 {lines.Length} 行...");
        var sw = Stopwatch.StartNew();

        var results = new List<string>();
        for (int i = 0; i < lines.Length; i++)
        {
            string result = Translate(lines[i], maxNewTokens);
            results.Add(result);

            if ((i + 1) % 10 == 0 || i == lines.Length - 1)
                Console.Error.WriteLine($"  进度: {i + 1}/{lines.Length}");
        }

        File.WriteAllLines(outputFile, results);
        Console.WriteLine(
            $"完成! 耗时: {sw.Elapsed.TotalSeconds:F1}s, " +
            $"保存至: {outputFile}");
    }

    public void Dispose() => _engine.Dispose();
}