# 🌸 NanoSakura

**NanoSakura** 是一个纯 C# 实现的轻量级日语→中文翻译推理引擎。它基于 ONNX Runtime 运行自定义的 Seq2Seq + Mamba 混合架构模型，无需 Python 环境即可在 .NET 平台上进行高效的机器翻译。

---

## ✨ 特性

- 🚀 **纯 C# 实现** — 无需 Python 依赖，原生 .NET 8.0 应用
- 🧠 **Seq2Seq + Mamba 混合架构** — Encoder-Decoder 结构，解码器采用 Mamba SSM（State Space Model）实现高效自回归生成
- ⚡ **ONNX Runtime 推理** — 模型拆分为 `encoder`、`cross_kv`、`decoder_step` 三个 ONNX 模块，支持 CPU / CUDA GPU 加速
- 📝 **完整的 HuggingFace BPE Tokenizer** — 从零实现，直接加载 `tokenizer.json`，支持 Byte-Level BPE、Metaspace、ByteFallback 等多种分词策略
- 🌊 **流式输出** — 支持逐 token 流式翻译，适合实时展示
- 📂 **批量翻译** — 支持文件级批量翻译
- 🎛️ **丰富的采样策略** — 贪心解码、Temperature、Top-K、Top-P、重复惩罚

---

## 📦 环境要求

| 依赖项 | 版本 |
|---|---|
| .NET SDK | 8.0 或更高 |
| Microsoft.ML.OnnxRuntime.Managed | 1.27.0 |

> [!NOTE]
> 如需 GPU 加速，请额外安装 `Microsoft.ML.OnnxRuntime.Gpu` NuGet 包并确保已配置 CUDA 环境。

---

## 🚀 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/telecomadm1145/NanoSakura.git
cd NanoSakura
```

### 2. 下载模型

从 HuggingFace 下载预训练的 ONNX 模型：

👉 [**NanoSakura-0.3B-Onnx**](https://huggingface.co/telecomadm1145/NanoSakura-0.3B-Onnx)

将下载的模型文件放入项目目录，确保目录结构如下：

```
NanoSakura/
├── NanoSakura/
│   ├── model/                  # ONNX 模型目录
│   │   ├── config.json         # 模型配置
│   │   ├── encoder.onnx        # 编码器
│   │   ├── cross_kv.onnx       # Cross-Attention KV 计算
│   │   └── decoder_step.onnx   # 解码器（单步）
│   ├── tokenizer.json          # HuggingFace 分词器
│   ├── Program.cs
│   └── ...
└── NanoSakura.sln
```

### 3. 构建并运行

```bash
cd NanoSakura
dotnet run
```

程序启动后会加载模型和分词器，然后进入交互式翻译模式：

```
加载 ONNX 模型: model
  ✅ 加载完成
  ✅ HfTokenizer 加载完成
输入日语句子，模型会输出中文翻译。
```

输入日语句子即可获得中文翻译结果：

```
> 今日はとても良い天気ですね。
今天天气真好呢。
  [0.35s, 12 tokens, 34.3 tok/s]
```

---

## 📖 API 使用

### 基础翻译

```csharp
using NanoSakura;

// 初始化翻译器
using var translator = new NanoSakuraTranslator(
    onnxDir: "model",           // ONNX 模型目录
    tokenizerDir: "tokenizer.json",  // 分词器路径
    useGpu: false,              // 是否使用 GPU
    numThreads: 4               // 推理线程数 (0=自动)
);

// 翻译单句
string result = translator.Translate("桜の花が満開です。");
Console.WriteLine(result);  // 樱花盛开了。
```

### 流式翻译

```csharp
// 逐 token 流式输出
foreach (string partial in translator.TranslateStreaming("日本語を勉強しています。"))
{
    Console.Write($"\r{partial}");
}
Console.WriteLine();
```

### 批量翻译文件

```csharp
// 从文件读取并批量翻译
translator.TranslateFile(
    inputFile: "input_ja.txt",
    outputFile: "output_zh.txt",
    maxNewTokens: 128
);
```

### 底层模型 API

如果需要更精细的控制，可以直接使用底层模型：

```csharp
using NanoSakura;

using var model = new NanoSakuraSeq2SeqModel("model");
var tokenizer = new HfTokenizer("tokenizer.json");

// 编码输入
var inputIds = tokenizer.Encode("こんにちは<eos>");
long[] ids = inputIds.Select(x => (long)x).ToArray();
long[] mask = Enumerable.Repeat(1L, ids.Length).ToArray();

// 自回归生成（支持多种采样策略）
var outputIds = model.Generate(
    inputIds: ids,
    attentionMask: mask,
    batchSize: 1,
    srcLen: ids.Length,
    maxNewTokens: 128,
    greedy: false,          // 使用采样而非贪心
    temperature: 0.7f,      // 温度
    topK: 50,               // Top-K 过滤
    topP: 0.9f,             // Top-P (Nucleus) 过滤
    repetitionPenalty: 1.2f  // 重复惩罚
);

// 解码输出
string translation = tokenizer.Decode(outputIds);
Console.WriteLine(translation);
```

---

## 🏗️ 架构概览

```
输入日语文本
    │
    ▼
┌──────────────┐
│  HfTokenizer │  BPE 分词 → token IDs
└──────┬───────┘
       │
       ▼
┌──────────────┐
│   Encoder    │  encoder.onnx — 编码源语言序列
└──────┬───────┘
       │ encoder_hidden_states
       ▼
┌──────────────┐
│   Cross KV   │  cross_kv.onnx — 计算交叉注意力的 K、V 缓存
└──────┬───────┘
       │ all_k_enc, all_v_enc
       ▼
┌──────────────────┐
│  Decoder Step    │  decoder_step.onnx — 单步自回归解码
│  (Mamba SSM +    │  维护 conv_states 和 ssm_states
│   Cross-Attn)    │
└──────┬───────────┘
       │ logits → 采样 → next token
       ▼
┌──────────────┐
│  HfTokenizer │  token IDs → 中文文本
└──────────────┘
```

### 核心模块

| 文件 | 说明 |
|---|---|
| `Model.cs` | Seq2Seq 模型封装，包含编码、Cross KV 计算、解码器单步推理、自回归生成与流式生成 |
| `ModelConfig.cs` | 模型配置（`config.json`），定义维度、层数、SSM 参数等 |
| `Tokenizer.cs` | 完整的 HuggingFace BPE Tokenizer 实现，支持多种 pre-tokenizer 和 normalizer |
| `Translator.cs` | 高层翻译 API，封装 tokenize → generate → decode 完整流程 |
| `Sampling.cs` | 采样工具：ArgMax、Softmax、Temperature、Top-K、Top-P、重复惩罚 |
| `Program.cs` | 命令行入口，交互式翻译 REPL |

---

## ⚙️ 模型配置参数

模型通过 `config.json` 配置，主要参数如下：

| 参数 | 说明 |
|---|---|
| `vocab_size` | 词表大小 |
| `d_model` | 模型隐藏层维度 |
| `num_heads` | 注意力头数 |
| `head_dim` | 每个注意力头的维度 |
| `dec_layers` | 解码器层数 |
| `d_state` | Mamba SSM 状态维度 |
| `n_ssm_heads` | SSM 头数 |
| `ssm_head_dim` | SSM 每个头的维度 |
| `conv_kernel` | 卷积核大小 |
| `conv_dim` | 卷积维度 |
| `bos_token_id` | 序列起始 token ID (默认: 1) |
| `eos_token_id` | 序列结束 token ID (默认: 2) |
| `pad_token_id` | 填充 token ID (默认: 0) |

---

## 🔧 进阶配置

### GPU 加速

```csharp
// 使用 CUDA GPU 加速
var translator = new NanoSakuraTranslator("model", "tokenizer.json", useGpu: true);
```

> [!IMPORTANT]
> GPU 加速需要：
> 1. 安装 `Microsoft.ML.OnnxRuntime.Gpu` NuGet 包（替换 `Managed` 包）
> 2. 安装对应版本的 CUDA Toolkit 和 cuDNN

### 多线程配置

```csharp
// 指定推理线程数
var translator = new NanoSakuraTranslator("model", "tokenizer.json", numThreads: 8);
```

---

## 📄 License

本项目采用开源协议发布，详见仓库中的 LICENSE 文件。

---

## 🙏 致谢

- [ONNX Runtime](https://onnxruntime.ai/) — 高性能推理引擎
- [HuggingFace Tokenizers](https://github.com/huggingface/tokenizers) — 分词器设计参考
- [Mamba](https://github.com/state-spaces/mamba) — State Space Model 架构

---

<p align="center">
  <i>NanoSakura — 轻量而优雅的日中翻译 🌸</i>
</p>
