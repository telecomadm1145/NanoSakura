// HfTokenizer.cs
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Globalization;

namespace NanoSakura;

/// <summary>
/// 完整的 HuggingFace BPE Tokenizer
/// 直接加载 tokenizer.json，支持 merge、特殊 token 自动添加
/// </summary>
public class HfTokenizer
{
    // ================================================================
    // 核心数据
    // ================================================================
    private readonly Dictionary<string, int> _vocab;
    private readonly Dictionary<int, string> _idToToken;
    private readonly List<(string, string)> _merges;
    private readonly Dictionary<(string, string), int> _mergeRanks;

    // ================================================================
    // 特殊 Token
    // ================================================================
    private readonly Dictionary<string, int> _specialTokens;
    private readonly HashSet<int> _specialTokenIds;
    private readonly Dictionary<string, SpecialTokenConfig> _specialTokenConfigs;

    public int BosId { get; }
    public int EosId { get; }
    public int PadId { get; }
    public int UnkId { get; }
    public int VocabSize => _vocab.Count;

    // ================================================================
    // 行为配置
    // ================================================================
    private readonly bool _addBosToken;
    private readonly bool _addEosToken;
    private readonly string? _bosToken;
    private readonly string? _eosToken;
    private readonly PreTokenizerType _preTokenizerType;
    private readonly Regex? _preTokenizerPattern;
    private readonly NormalizerType _normalizerType;
    private readonly bool _byteFallback;
    private readonly string? _continuingSubwordPrefix;
    private readonly string? _endOfWordSuffix;
    private readonly bool _byteLevel;     // GPT-2 style byte-level BPE

    // byte-level BPE 的字节↔Unicode映射
    private readonly Dictionary<byte, char>? _byteToChar;
    private readonly Dictionary<char, byte>? _charToByte;

    // ================================================================
    // 枚举
    // ================================================================
    private enum PreTokenizerType
    {
        None,
        Whitespace,
        ByteLevel,
        Metaspace,        // SentencePiece style: ▁
        Punctuation,
        Sequence,
        Split,
        Custom
    }

    private enum NormalizerType
    {
        None,
        NFC,
        NFKC,
        Lowercase,
        Sequence
    }

    private class SpecialTokenConfig
    {
        public string Content { get; set; } = "";
        public int Id { get; set; }
        public bool SingleWord { get; set; }
        public bool Lstrip { get; set; }
        public bool Rstrip { get; set; }
        public bool Normalized { get; set; }
        public bool Special { get; set; }
    }

    // ================================================================
    // 构造函数
    // ================================================================
    public HfTokenizer(
        string tokenizerPath,
        bool? addBosToken = null,
        bool? addEosToken = null)
    {
        _vocab = new Dictionary<string, int>();
        _idToToken = new Dictionary<int, string>();
        _merges = new List<(string, string)>();
        _mergeRanks = new Dictionary<(string, string), int>();
        _specialTokens = new Dictionary<string, int>();
        _specialTokenIds = new HashSet<int>();
        _specialTokenConfigs = new Dictionary<string, SpecialTokenConfig>();

        // 确定文件路径
        string jsonPath;
        if (File.Exists(tokenizerPath))
        {
            jsonPath = tokenizerPath;
        }
        else if (Directory.Exists(tokenizerPath))
        {
            jsonPath = Path.Combine(tokenizerPath, "tokenizer.json");
            if (!File.Exists(jsonPath))
                throw new FileNotFoundException($"找不到 tokenizer.json: {jsonPath}");
        }
        else
        {
            throw new FileNotFoundException($"路径不存在: {tokenizerPath}");
        }

        // 解析 JSON
        using var doc = JsonDocument.Parse(
            File.ReadAllText(jsonPath),
            new JsonDocumentOptions { AllowTrailingCommas = true });
        var root = doc.RootElement;

        // ---- 1. 加载 added_tokens ----
        if (root.TryGetProperty("added_tokens", out var addedTokensElem))
        {
            foreach (var tok in addedTokensElem.EnumerateArray())
            {
                var cfg = new SpecialTokenConfig
                {
                    Content = tok.GetProperty("content").GetString()!,
                    Id = tok.GetProperty("id").GetInt32(),
                    Special = tok.TryGetProperty("special", out var s) && s.GetBoolean(),
                    SingleWord = tok.TryGetProperty("single_word", out var sw) && sw.GetBoolean(),
                    Lstrip = tok.TryGetProperty("lstrip", out var ls) && ls.GetBoolean(),
                    Rstrip = tok.TryGetProperty("rstrip", out var rs) && rs.GetBoolean(),
                    Normalized = tok.TryGetProperty("normalized", out var n) && n.GetBoolean(),
                };

                _specialTokenConfigs[cfg.Content] = cfg;

                if (cfg.Special)
                {
                    _specialTokens[cfg.Content] = cfg.Id;
                    _specialTokenIds.Add(cfg.Id);
                }

                // 也加入 vocab
                _vocab[cfg.Content] = cfg.Id;
                _idToToken[cfg.Id] = cfg.Content;
            }
        }

        // ---- 2. 加载 model (vocab + merges) ----
        if (root.TryGetProperty("model", out var modelElem))
        {
            string modelType = modelElem.TryGetProperty("type", out var mt)
                ? mt.GetString() ?? "BPE" : "BPE";

            // byte_fallback
            _byteFallback = modelElem.TryGetProperty("byte_fallback", out var bf) && bf.GetBoolean();
            _continuingSubwordPrefix = modelElem.TryGetProperty("continuing_subword_prefix", out var csp)
                ? csp.GetString() : null;
            _endOfWordSuffix = modelElem.TryGetProperty("end_of_word_suffix", out var ews)
                ? ews.GetString() : null;

            // vocab
            if (modelElem.TryGetProperty("vocab", out var vocabElem))
            {
                foreach (var kv in vocabElem.EnumerateObject())
                {
                    int id = kv.Value.GetInt32();
                    if (!_vocab.ContainsKey(kv.Name))
                    {
                        _vocab[kv.Name] = id;
                        _idToToken[id] = kv.Name;
                    }
                }
            }

            // merges
            if (modelElem.TryGetProperty("merges", out var mergesElem))
            {
                int rank = 0;
                foreach (var m in mergesElem.EnumerateArray())
                {
                    var v = m.EnumerateArray().Select(x => x.GetString()!).ToList();
                    _merges.Add((v[0], v[1]));
                    _mergeRanks[(v[0], v[1])] = rank++;
                }
            }
        }

        // ---- 3. 解析 normalizer ----
        _normalizerType = NormalizerType.None;
        if (root.TryGetProperty("normalizer", out var normElem) &&
            normElem.ValueKind == JsonValueKind.Object)
        {
            _normalizerType = ParseNormalizerType(normElem);
        }

        // ---- 4. 解析 pre_tokenizer ----
        _preTokenizerType = PreTokenizerType.None;
        _byteLevel = false;
        if (root.TryGetProperty("pre_tokenizer", out var preTokenizerElem) &&
            preTokenizerElem.ValueKind == JsonValueKind.Object)
        {
            (_preTokenizerType, _preTokenizerPattern) =
                ParsePreTokenizer(preTokenizerElem);

            if (_preTokenizerType == PreTokenizerType.ByteLevel)
                _byteLevel = true;

            // 检查 Sequence 中是否包含 ByteLevel
            if (_preTokenizerType == PreTokenizerType.Sequence &&
                preTokenizerElem.TryGetProperty("pretokenizers", out var ptList))
            {
                foreach (var pt in ptList.EnumerateArray())
                {
                    if (pt.TryGetProperty("type", out var ptType) &&
                        ptType.GetString() == "ByteLevel")
                    {
                        _byteLevel = true;
                        break;
                    }
                }
            }
        }

        // ---- 5. 解析 post_processor (判断是否自动加 BOS/EOS) ----
        _addBosToken = addBosToken ?? false;
        _addEosToken = addEosToken ?? false;
        _bosToken = null;
        _eosToken = null;

        if (root.TryGetProperty("post_processor", out var ppElem) &&
            ppElem.ValueKind == JsonValueKind.Object)
        {
            ParsePostProcessor(ppElem, out _bosToken, out _eosToken,
                               out bool ppAddBos, out bool ppAddEos);
            if (addBosToken == null) _addBosToken = ppAddBos;
            if (addEosToken == null) _addEosToken = ppAddEos;
        }

        // ---- 6. 设置特殊 token IDs ----
        BosId = ResolveSpecialId("<bos>", "<s>", _bosToken, 1);
        EosId = ResolveSpecialId("<eos>", "</s>", _eosToken, 2);
        PadId = ResolveSpecialId("<pad>", "[PAD]", null, 0);
        UnkId = ResolveSpecialId("<unk>", "[UNK]", null, 0);

        // ---- 7. 构建 byte-level 映射 ----
        if (_byteLevel)
        {
            (_byteToChar, _charToByte) = BuildByteLevelMaps();
        }

        Console.WriteLine($"  ✅ HfTokenizer 加载完成");
        Console.WriteLine($"     vocab: {_vocab.Count}, merges: {_merges.Count}");
        Console.WriteLine($"     special tokens: {_specialTokens.Count}");
        Console.WriteLine($"     byte_level: {_byteLevel}, add_bos: {_addBosToken}, add_eos: {_addEosToken}");
        Console.WriteLine($"     BOS={BosId}, EOS={EosId}, PAD={PadId}, UNK={UnkId}");
    }

    // ================================================================
    // Encode
    // ================================================================

    /// <summary>
    /// 编码文本为 token ID 列表
    /// </summary>
    public List<int> Encode(string text, bool addSpecialTokens = true)
    {
        if (string.IsNullOrEmpty(text))
            return new List<int>();

        // 1) Normalize
        text = Normalize(text);

        // 2) 处理特殊 token（先提取出来）
        var segments = SplitBySpecialTokens(text);

        // 3) 对每个非特殊段做 pre-tokenize → BPE
        var result = new List<int>();

        if (addSpecialTokens && _addBosToken)
            result.Add(BosId);

        foreach (var (segment, isSpecial) in segments)
        {
            if (isSpecial)
            {
                if (_specialTokens.TryGetValue(segment, out int sid))
                    result.Add(sid);
                else if (_vocab.TryGetValue(segment, out int vid))
                    result.Add(vid);
            }
            else
            {
                var words = PreTokenize(segment);
                foreach (string word in words)
                {
                    var tokenIds = BpeEncode(word);
                    result.AddRange(tokenIds);
                }
            }
        }

        if (addSpecialTokens && _addEosToken)
            result.Add(EosId);

        return result;
    }

    /// <summary>
    /// 编码并返回 token 字符串列表（用于调试）
    /// </summary>
    public List<string> Tokenize(string text)
    {
        var ids = Encode(text, addSpecialTokens: false);
        return ids.Select(id => _idToToken.GetValueOrDefault(id, $"[{id}]")).ToList();
    }

    // ================================================================
    // Decode
    // ================================================================

    /// <summary>
    /// 解码 token IDs 为文本
    /// </summary>
    public string Decode(IEnumerable<int> ids, bool skipSpecialTokens = true)
    {
        var sb = new StringBuilder();

        foreach (int id in ids)
        {
            if (skipSpecialTokens && _specialTokenIds.Contains(id))
                continue;

            if (_idToToken.TryGetValue(id, out string? token))
            {
                sb.Append(token);
            }
        }

        string result = sb.ToString();

        // byte-level BPE: 将 Unicode 字符映射回字节再解码
        if (_byteLevel && _charToByte != null)
        {
            result = DecodeByteLevelString(result);
        }
        else
        {
            // SentencePiece style
            result = result.Replace("▁", " ");
        }

        // 清理 byte fallback tokens: <0xAB> → 对应字节
        result = DecodeByteTokens(result);

        return result.Trim();
    }

    /// <summary>
    /// 解码单个 token ID 为字符串
    /// </summary>
    public string IdToToken(int id)
    {
        return _idToToken.GetValueOrDefault(id, $"[UNK:{id}]");
    }

    /// <summary>
    /// 编码单个 token 为 ID
    /// </summary>
    public int TokenToId(string token)
    {
        return _vocab.GetValueOrDefault(token, UnkId);
    }

    // ================================================================
    // BPE 核心算法
    // ================================================================

    private List<int> BpeEncode(string word)
    {
        if (string.IsNullOrEmpty(word))
            return new List<int>();

        // 直接查 vocab（完整匹配）
        if (_vocab.TryGetValue(word, out int directId))
            return new List<int> { directId };

        // 拆分为字符 tokens
        List<string> symbols;
        if (_byteLevel)
        {
            // byte-level: 先转字节，再映射到 Unicode 字符
            symbols = ByteLevelEncode(word);
        }
        else
        {
            symbols = word.Select(c => c.ToString()).ToList();
        }

        if (symbols.Count == 0)
            return new List<int>();

        if (symbols.Count == 1)
        {
            return LookupOrFallback(symbols[0]);
        }

        // 迭代合并
        while (symbols.Count > 1)
        {
            // 找最优 merge pair
            int bestRank = int.MaxValue;
            int bestIdx = -1;

            for (int i = 0; i < symbols.Count - 1; i++)
            {
                var pair = (symbols[i], symbols[i + 1]);
                if (_mergeRanks.TryGetValue(pair, out int rank) && rank < bestRank)
                {
                    bestRank = rank;
                    bestIdx = i;
                }
            }

            if (bestIdx == -1)
                break;  // 没有可合并的了

            // 执行合并
            string merged = symbols[bestIdx] + symbols[bestIdx + 1];
            symbols[bestIdx] = merged;
            symbols.RemoveAt(bestIdx + 1);
        }

        // 转换为 IDs
        var result = new List<int>();
        foreach (string sym in symbols)
        {
            result.AddRange(LookupOrFallback(sym));
        }
        return result;
    }

    private List<int> LookupOrFallback(string token)
    {
        if (_vocab.TryGetValue(token, out int id))
            return new List<int> { id };

        // byte fallback
        if (_byteFallback)
        {
            var bytes = Encoding.UTF8.GetBytes(token);
            var ids = new List<int>();
            foreach (byte b in bytes)
            {
                string byteTok = $"<0x{b:X2}>";
                if (_vocab.TryGetValue(byteTok, out int bid))
                    ids.Add(bid);
                else
                    ids.Add(UnkId);
            }
            return ids;
        }

        return new List<int> { UnkId };
    }

    // ================================================================
    // Byte-Level BPE (GPT-2 style)
    // ================================================================

    private static (Dictionary<byte, char>, Dictionary<char, byte>) BuildByteLevelMaps()
    {
        // GPT-2 byte-level BPE 的字节↔Unicode 映射
        var byteToChar = new Dictionary<byte, char>();
        var charToByte = new Dictionary<char, byte>();

        int n = 0;
        // 可见 ASCII 范围
        foreach (int b in Enumerable.Range('!', '~' - '!' + 1)
                     .Concat(Enumerable.Range('¡', '¬' - '¡' + 1))
                     .Concat(Enumerable.Range('®', 'ÿ' - '®' + 1)))
        {
            byteToChar[(byte)b] = (char)b;
            charToByte[(char)b] = (byte)b;
            n++;
        }

        // 不可见字节映射到 256+ 的 Unicode 字符
        int offset = 0;
        for (int b = 0; b < 256; b++)
        {
            if (!byteToChar.ContainsKey((byte)b))
            {
                char c = (char)(256 + offset);
                byteToChar[(byte)b] = c;
                charToByte[c] = (byte)b;
                offset++;
            }
        }

        return (byteToChar, charToByte);
    }

    private List<string> ByteLevelEncode(string text)
    {
        if (_byteToChar == null)
            return text.Select(c => c.ToString()).ToList();

        var bytes = Encoding.UTF8.GetBytes(text);
        return bytes.Select(b => _byteToChar[b].ToString()).ToList();
    }

    private string DecodeByteLevelString(string text)
    {
        if (_charToByte == null)
            return text;

        var bytes = new List<byte>();
        foreach (char c in text)
        {
            if (_charToByte.TryGetValue(c, out byte b))
                bytes.Add(b);
            else
                bytes.AddRange(Encoding.UTF8.GetBytes(c.ToString()));
        }

        try
        {
            return Encoding.UTF8.GetString(bytes.ToArray());
        }
        catch
        {
            return text;
        }
    }

    private static string DecodeByteTokens(string text)
    {
        // 处理 <0xAB> 格式的 byte tokens
        var regex = new Regex(@"<0x([0-9A-Fa-f]{2})>");
        var matches = regex.Matches(text);

        if (matches.Count == 0)
            return text;

        var sb = new StringBuilder();
        int lastIdx = 0;
        var pendingBytes = new List<byte>();

        for (int i = 0; i <= text.Length; i++)
        {
            var match = matches.Cast<Match>().FirstOrDefault(m => m.Index == i);
            if (match != null)
            {
                // 先输出之前的普通文本
                if (i > lastIdx)
                {
                    FlushBytes(pendingBytes, sb);
                    sb.Append(text[lastIdx..i]);
                }

                byte b = Convert.ToByte(match.Groups[1].Value, 16);
                pendingBytes.Add(b);
                lastIdx = match.Index + match.Length;
                i = lastIdx - 1; // 跳过 match
            }
            else if (pendingBytes.Count > 0 && (i >= text.Length ||
                     !matches.Cast<Match>().Any(m => m.Index == i)))
            {
                FlushBytes(pendingBytes, sb);
            }
        }

        if (lastIdx < text.Length)
        {
            FlushBytes(pendingBytes, sb);
            sb.Append(text[lastIdx..]);
        }
        FlushBytes(pendingBytes, sb);

        return sb.ToString();
    }

    private static void FlushBytes(List<byte> bytes, StringBuilder sb)
    {
        if (bytes.Count > 0)
        {
            try { sb.Append(Encoding.UTF8.GetString(bytes.ToArray())); }
            catch { foreach (byte b in bytes) sb.Append($"\\x{b:X2}"); }
            bytes.Clear();
        }
    }

    // ================================================================
    // Pre-Tokenization
    // ================================================================

    private List<string> PreTokenize(string text)
    {
        switch (_preTokenizerType)
        {
            case PreTokenizerType.ByteLevel:
                return PreTokenizeByteLevel(text);

            case PreTokenizerType.Metaspace:
                return PreTokenizeMetaspace(text);

            case PreTokenizerType.Whitespace:
                return PreTokenizeWhitespace(text);

            case PreTokenizerType.Punctuation:
                return PreTokenizePunctuation(text);

            case PreTokenizerType.Sequence:
                // 对 Sequence 类型，通常先 Split 再 ByteLevel
                if (_preTokenizerPattern != null)
                    return PreTokenizeByPattern(_preTokenizerPattern, text);
                else if (_byteLevel)
                    return PreTokenizeByteLevel(text);
                else
                    return PreTokenizeWhitespace(text);

            case PreTokenizerType.Split:
                if (_preTokenizerPattern != null)
                    return PreTokenizeByPattern(_preTokenizerPattern, text);
                return PreTokenizeWhitespace(text);

            default:
                return new List<string> { text };
        }
    }

    private static List<string> PreTokenizeWhitespace(string text)
    {
        return Regex.Split(text, @"(\s+)")
            .Where(s => !string.IsNullOrEmpty(s))
            .ToList();
    }

    private List<string> PreTokenizeByteLevel(string text)
    {
        // GPT-2 style: 按照特定 pattern 分词
        // 标准 GPT-2 pattern
        var gpt2Pattern = new Regex(
            @"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+",
            RegexOptions.Compiled);

        return gpt2Pattern.Matches(text)
            .Cast<Match>()
            .Select(m => m.Value)
            .Where(s => s.Length > 0)
            .ToList();
    }

    private static List<string> PreTokenizeMetaspace(string text)
    {
        // SentencePiece style: 将空格替换为 ▁
        text = text.Replace(" ", "▁");
        if (!text.StartsWith("▁"))
            text = "▁" + text;

        // 按 ▁ 分割，保留 ▁ 前缀
        var parts = new List<string>();
        int start = 0;
        for (int i = 1; i < text.Length; i++)
        {
            if (text[i] == '▁')
            {
                parts.Add(text[start..i]);
                start = i;
            }
        }
        if (start < text.Length)
            parts.Add(text[start..]);

        return parts.Where(s => s.Length > 0).ToList();
    }

    private static List<string> PreTokenizePunctuation(string text)
    {
        return Regex.Split(text, @"(\p{P})")
            .Where(s => !string.IsNullOrEmpty(s))
            .ToList();
    }

    private static List<string> PreTokenizeByPattern(Regex pattern, string text)
    {
        return pattern.Matches(text)
            .Cast<Match>()
            .Select(m => m.Value)
            .Where(s => s.Length > 0)
            .ToList();
    }

    // ================================================================
    // Normalization
    // ================================================================

    private string Normalize(string text)
    {
        return _normalizerType switch
        {
            NormalizerType.NFC => text.Normalize(NormalizationForm.FormC),
            NormalizerType.NFKC => text.Normalize(NormalizationForm.FormKC),
            NormalizerType.Lowercase => text.Normalize(NormalizationForm.FormKC).ToLowerInvariant(),
            _ => text,
        };
    }

    // ================================================================
    // 特殊 Token 处理
    // ================================================================

    private List<(string segment, bool isSpecial)> SplitBySpecialTokens(string text)
    {
        if (_specialTokens.Count == 0)
            return new List<(string, bool)> { (text, false) };

        var result = new List<(string, bool)>();

        // 按特殊 token 长度降序排列（优先匹配最长的）
        var sortedSpecials = _specialTokens.Keys
            .OrderByDescending(t => t.Length)
            .ToList();

        // 构建正则
        var escapedTokens = sortedSpecials.Select(Regex.Escape);
        var pattern = new Regex(
            "(" + string.Join("|", escapedTokens) + ")",
            RegexOptions.Compiled);

        var parts = pattern.Split(text);
        foreach (string part in parts)
        {
            if (string.IsNullOrEmpty(part))
                continue;

            bool isSpecial = _specialTokens.ContainsKey(part);
            result.Add((part, isSpecial));
        }

        return result;
    }

    // ================================================================
    // 解析辅助
    // ================================================================

    private static NormalizerType ParseNormalizerType(JsonElement elem)
    {
        if (!elem.TryGetProperty("type", out var typeElem))
            return NormalizerType.None;

        string type = typeElem.GetString() ?? "";
        return type switch
        {
            "NFC" => NormalizerType.NFC,
            "NFKC" => NormalizerType.NFKC,
            "Lowercase" => NormalizerType.Lowercase,
            "Sequence" => NormalizerType.Sequence,
            _ => NormalizerType.None,
        };
    }

    private static (PreTokenizerType, Regex?) ParsePreTokenizer(JsonElement elem)
    {
        if (!elem.TryGetProperty("type", out var typeElem))
            return (PreTokenizerType.None, null);

        string type = typeElem.GetString() ?? "";
        Regex? pattern = null;

        // 尝试提取 pattern
        if (elem.TryGetProperty("pattern", out var patElem))
        {
            if (patElem.ValueKind == JsonValueKind.Object &&
                patElem.TryGetProperty("Regex", out var regexStr))
            {
                try { pattern = new Regex(regexStr.GetString()!, RegexOptions.Compiled); }
                catch { /* 忽略无效正则 */ }
            }
            else if (patElem.ValueKind == JsonValueKind.String)
            {
                try { pattern = new Regex(patElem.GetString()!, RegexOptions.Compiled); }
                catch { }
            }
        }

        // 对 Sequence 类型，递归提取内部的 pattern
        if (type == "Sequence" && elem.TryGetProperty("pretokenizers", out var ptList))
        {
            foreach (var pt in ptList.EnumerateArray())
            {
                if (pt.TryGetProperty("type", out var ptType) &&
                    ptType.GetString() == "Split" &&
                    pt.TryGetProperty("pattern", out var splitPat))
                {
                    if (splitPat.TryGetProperty("Regex", out var sr))
                    {
                        try { pattern = new Regex(sr.GetString()!, RegexOptions.Compiled); }
                        catch { }
                    }
                }
            }
        }

        var ptType2 = type switch
        {
            "ByteLevel" => PreTokenizerType.ByteLevel,
            "Metaspace" => PreTokenizerType.Metaspace,
            "Whitespace" => PreTokenizerType.Whitespace,
            "WhitespaceSplit" => PreTokenizerType.Whitespace,
            "Punctuation" => PreTokenizerType.Punctuation,
            "Sequence" => PreTokenizerType.Sequence,
            "Split" => PreTokenizerType.Split,
            _ => PreTokenizerType.None,
        };

        return (ptType2, pattern);
    }

    private void ParsePostProcessor(JsonElement elem,
        out string? bosToken, out string? eosToken,
        out bool addBos, out bool addEos)
    {
        bosToken = null;
        eosToken = null;
        addBos = false;
        addEos = false;

        if (!elem.TryGetProperty("type", out var typeElem))
            return;

        string type = typeElem.GetString() ?? "";

        switch (type)
        {
            case "TemplateProcessing":
                // 检查 single template
                if (elem.TryGetProperty("single", out var singleElem))
                {
                    foreach (var item in singleElem.EnumerateArray())
                    {
                        if (item.TryGetProperty("SpecialToken", out var st))
                        {
                            string id = st.GetProperty("id").GetString()!;
                            if (id.Contains("bos") || id == "<s>")
                            { bosToken = id; addBos = true; }
                            if (id.Contains("eos") || id == "</s>")
                            { eosToken = id; addEos = true; }
                        }
                    }
                }
                break;

            case "Sequence":
                if (elem.TryGetProperty("processors", out var procs))
                {
                    foreach (var proc in procs.EnumerateArray())
                    {
                        ParsePostProcessor(proc, out var b, out var e,
                                          out bool ab, out bool ae);
                        if (b != null) { bosToken = b; addBos = ab; }
                        if (e != null) { eosToken = e; addEos = ae; }
                    }
                }
                break;

            case "RobertaProcessing":
            case "BertProcessing":
                addBos = true;
                addEos = true;
                if (elem.TryGetProperty("cls", out var cls))
                    bosToken = cls.EnumerateArray().First().GetString();
                if (elem.TryGetProperty("sep", out var sep))
                    eosToken = sep.EnumerateArray().First().GetString();
                break;
        }
    }

    private int ResolveSpecialId(string name1, string name2,
                                 string? name3, int fallback)
    {
        string[] candidates = name3 != null
            ? new[] { name1, name2, name3 }
            : new[] { name1, name2 };

        foreach (string name in candidates)
        {
            if (_vocab.TryGetValue(name, out int id))
                return id;
        }
        return fallback;
    }

    // ================================================================
    // 实用方法
    // ================================================================

    /// <summary>
    /// 编码并打印详细信息（调试用）
    /// </summary>
    public void DebugEncode(string text)
    {
        Console.WriteLine($"Input: \"{text}\"");

        var tokens = Tokenize(text);
        Console.WriteLine($"Tokens ({tokens.Count}): [{string.Join(", ", tokens.Select(t => $"\"{t}\""))}]");

        var ids = Encode(text);
        Console.WriteLine($"IDs ({ids.Count}): [{string.Join(", ", ids)}]");

        string decoded = Decode(ids);
        Console.WriteLine($"Decoded: \"{decoded}\"");
        Console.WriteLine();
    }
}