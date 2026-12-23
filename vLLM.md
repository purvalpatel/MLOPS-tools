# vLLM

vLLM Deployment command.
```
vllm serve $MODEL_CKPT \
--served-model-name nvidia/nemotron-3-super \
--async-scheduling \
--dtype auto \
--kv-cache-dtype fp8 \
--tensor-parallel-size 2 \
--pipeline-parallel-size 1 \
--data-parallel-size 1 \
--swap-space 0 \
--trust-remote-code \
--attention-backend TRITON_ATTN \
--gpu-memory-utilization 0.9 \
--enable-chunked-prefill \
--max-num-seqs 512 \
--host 0.0.0.0 \
--port 5000 \
--enable-auto-tool-choice \
--tool-call-parser qwen3_coder \
--reasoning-parser-plugin "./super_v3_reasoning_parser.py" \
--reasoning-parser super_v3
```

### Model loading parameters:

`$MODEL_CKPT` : Model Deployment Path <br>
<br>
`--served-model-name`: Model name <br>
<br>
`--trust-remote-code`: Allows execution of custom model code from the model repository. <br>
<br>
`--async-scheduling` : Enabled asynchronous request scheduling inside vLLM. <br>

**Benifits:**
- Fast multi request batching
- Better GPU utilization
- higher throughput.
<br>


`--max-num-seqs`: Maximum number of concurrent seuqnce processed. <br>
- up to 512 active requests in the scheduler
- Higher values improve throughput but increase memory usage.

<br>

`--enable-chunked-prefill`:  Splits long prompts into chunks when loading them into KV cache. <br>

**Benifits:** <br>
- Avaoid GPU Memory spikes
- Better latency for long prompts.

Useful for large context model.

### precesion and memory configuration.
`--dtype auto`: Automatically selects precision based on GPU capability. (fp16, fp4, fp8), auto is usually best. <br>

`--kv-cache-dtype fp8`: stores the **attention** KV cache using FP8 precesion. <br>

**Benefits:** <br>
- drastically reduces memory usage
- allows more concurrent requests
```
FP16 KV cache → ~2× memory
FP8 KV cache → ~1× memory
```

`--gpu-memory-utilization 0.9` : Limits GPU memory usage to 90%. 
- This prevents OOM crashes and leaves space for CUDA kernels.
- How much GPU memory it is allowed to use. percentage limit of GPU VRAM.

```
80 GB × 0.9 ≈ 72 GB
80 GB × 0.8 ≈ 64 GB
80 GB × 0.7 ≈ 56 GB
```
> here, 0.9 means vLLM can use 90% of the GPU memory.

`--swap-space 0`: Amount of CPU RAM used to **offload KV cache** when GPU memory is full. <br>
```
0 = disabled
```
Setting higher values allows larger contexts but increases latency.. <br>

### Parallelism configuration

`--tensor-parallel-size` : Splits model weights across GPUs. <br>
```
--tensor-parallel-size 2
```
Means, 2 GPU's. <br>
> This can't be odd number. it should be 1,2,4,8,16. it should be devided by the 64  heads.

<br>

`--pipeline-parallel-size`: Splits model layers across GPUs.Usually used for extremely large models. <br>
<br>
`--data-parallel-size`: Replicates the model across GPUs to increase throughput. <br>
> 2 replicas of the same model

Each replica handles different requests..

### Attention backend

`--attention-backend TRITON_ATTN`: Uses Triton-based attention kernels. <br>

**Advantages:** <br>
- faster attention computation
- optimized for large models
- better GPU utilization

Alternatives include: <br>
```
FLASH_ATTN
XFORMERS
```

### Reasoning and tool-calling configuration

`--enable-auto-tool-choice` : Allows the model to automatically decide when to call tools. <br>
<br>
`--tool-call-parser qwen3_coder`: Used when models generate structured tool calls. <br> 
<br>
`--reasoning-parser-plugin` : Loads a custom Python module implementing reasoning parsing logic. <br>
<br>
`--reasoning-parser super_v3` : Selects a reasoning parser defined in the plugin. This allows the model to produce structured reasoning outputs. <br>
<br>

Complete request flow:
```
Client request
        │
        ▼
vLLM API server
        │
Async scheduler
        │
KV cache manager
        │
GPU inference
        │
Response returned
```

## How to calculate model GPU Memory:
### Llama3.3-17B:
```
70B Parameters x 2 bytes (FP16) = 140GB
```
plus: KV cache, activation, CUDA workspace.

> Typical values: <br>
160-18GB GPU Memory.

### Qwen 3.5-27B:
```
27B Parameters x 2 bytes (FP16) = 54GB
```
plus: KV cache, activation, CUDA workspace.

> Typical values:<Br>
60-70GB GPU Memory.

## Model Optimization and Tunning 
### Max context length
- You can check max context length `cat config.json | grep -i max_position_embeddings` <br>
- Even if model supports 128k Context length you can intentionally limit it wot 32k.
```
vllm serve model --max-model-len 32768
```

### understand KV cache and consumption.
The biggest memory consumer in vLLM is the KV cache. <br>
Approximate Formula:
```
KV Cache Memory
≈
2 × Layers × Hidden_Size × Sequence_Length × Num_Users
```
For long contexts this becomes massive. <br>
For example, <br>
- model : Llama30.1 70B
- Hiddden size : 8092
- Layers : 80
- Context: 128k

> This data we can get it from `config.json` : (`cat config.json | jq`)
```
hidden_size = 4096
num_hidden_layers = 32
```
## Config.json helful parameters
| Parameter | Value | What It Means | Why It Matters |
|------------|--------|--------------|----------------|
| `hidden_size` | 2048 | Size of the internal token representation vector. Every token is represented as a 2048-dimensional vector. | Larger values increase model capacity, memory usage, and compute requirements. |
| `num_hidden_layers` | 48 | Number of Transformer layers in the model. | More layers generally improve reasoning capability but increase latency and memory consumption. |
| `num_attention_heads` | 32 | Number of attention heads used by the attention mechanism. | Multiple heads allow the model to focus on different relationships within the input text. |
| `num_key_value_heads` | 4 | Number of KV heads used for Grouped Query Attention (GQA). | Directly affects KV cache size. Lower values reduce memory consumption significantly. |
| `head_dim` | 128 | Dimension of each attention head. | Used in attention calculations and KV cache sizing. |
| `max_position_embeddings` | 262144 | Maximum context length supported by the model. | Model can theoretically process up to 256K tokens. |
| `torch_dtype` | `bfloat16` | Data type used to store model weights. | BF16 provides good performance and memory efficiency on H100/H200 GPUs. |
| `attention_dropout` | 0.0 | Dropout rate applied during attention computation. | Usually relevant during training; ignored during inference. |
| `hidden_act` | `silu` | Activation function used inside feed-forward layers. | Affects model learning and inference behavior. |
| `intermediate_size` | 6144 | Size of the Feed Forward Network (FFN) hidden layer. | Larger FFN sizes increase model capacity and compute requirements. |
| `use_cache` | true | Enables KV cache during inference. | Critical for fast autoregressive generation and vLLM performance. |
| `rope_theta` | 10000000 | Rotary Position Embedding scaling factor. | Helps support very long context windows such as 256K tokens. |
| `vocab_size` | 151936 | Number of tokens supported by the tokenizer. | Determines the vocabulary available to the model. |

### MoE (Mixture of Experts) Parameters

| Parameter | Value | What It Means | Why It Matters |
|------------|--------|--------------|----------------|
| `model_type` | `qwen3_moe` | Indicates this is a Mixture of Experts model. | Only a subset of experts is activated per token, improving efficiency. |
| `num_experts` | 128 | Total number of experts available in the model. | More experts increase total model capacity. |
| `num_experts_per_tok` | 8 | Number of experts activated for each token. | Only 8 of 128 experts run per token, reducing compute cost. |
| `moe_intermediate_size` | 768 | Hidden size of each expert FFN. | Determines the capacity of individual experts. |
| `router_aux_loss_coef` | 0.001 | Auxiliary loss used to balance expert utilization. | Helps prevent some experts from being overloaded during training. |
| `norm_topk_prob` | true | Normalizes expert routing probabilities. | Improves routing stability and training quality. |
| `output_router_logits` | false | Whether router logits are exposed in output. | Mainly useful for debugging or research. |


### Attention and Architecture Parameters

| Parameter | Value | What It Means |
|------------|--------|--------------|
| `attention_bias` | false | No bias term used in attention layers. |
| `bos_token_id` | 151643 | Beginning-of-sequence token ID. |
| `eos_token_id` | 151645 | End-of-sequence token ID. |
| `rms_norm_eps` | 1e-06 | Numerical stability value for RMS normalization. |
| `tie_word_embeddings` | false | Input and output embeddings are stored separately. |
| `initializer_range` | 0.02 | Weight initialization range used during training. |

### Long Context Configuration

| Parameter | Value | What It Means |
|------------|--------|--------------|
| `max_position_embeddings` | 262144 | Supports a maximum of 256K tokens. |
| `rope_theta` | 10000000 | Rotary embedding scaling for long-context support. |
| `sliding_window` | null | No sliding-window attention configured. |
| `use_sliding_window` | false | Full attention is used instead of windowed attention. |
| `max_window_layers` | 48 | All layers can participate in long-context attention. |

### Important Parameters for vLLM Capacity Planning

| Parameter | Value |
|------------|--------|
| Hidden Size | 2048 |
| Layers | 48 |
| Attention Heads | 32 |
| KV Heads | 4 |
| Head Dimension | 128 |
| Context Window | 256K |
| Data Type | BF16 |



### Approximate KV Cache Consumption

| Context Length | Approximate KV Cache Size |
|---------------|---------------------------|
| 8K | ~768 MB |
| 16K | ~1.5 GB |
| 32K | ~3 GB |
| 64K | ~6 GB |
| 128K | ~12 GB |
| 256K | ~24 GB |
