using System.Text.Json;
using System.Text.Json.Serialization;

namespace NanoSakura;

public class ModelConfig
{
    [JsonPropertyName("vocab_size")] public int VocabSize { get; set; }
    [JsonPropertyName("d_model")] public int DModel { get; set; }
    [JsonPropertyName("num_heads")] public int NumHeads { get; set; }
    [JsonPropertyName("head_dim")] public int HeadDim { get; set; }
    [JsonPropertyName("dec_layers")] public int DecLayers { get; set; }
    [JsonPropertyName("d_state")] public int DState { get; set; }
    [JsonPropertyName("n_ssm_heads")] public int NSsmHeads { get; set; }
    [JsonPropertyName("ssm_head_dim")] public int SsmHeadDim { get; set; }
    [JsonPropertyName("conv_kernel")] public int ConvKernel { get; set; }
    [JsonPropertyName("inter_dim")] public int InterDim { get; set; }
    [JsonPropertyName("conv_dim")] public int ConvDim { get; set; }
    [JsonPropertyName("bos_token_id")] public int BosTokenId { get; set; } = 1;
    [JsonPropertyName("eos_token_id")] public int EosTokenId { get; set; } = 2;
    [JsonPropertyName("pad_token_id")] public int PadTokenId { get; set; } = 0;

    public static ModelConfig Load(string path)
    {
        var json = File.ReadAllText(path);
        return JsonSerializer.Deserialize<ModelConfig>(json)
               ?? throw new InvalidDataException("Failed to parse config.json");
    }
}