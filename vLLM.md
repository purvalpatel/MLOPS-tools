# What is vLLM ?

vLLM is an open-source inference and serving engine for Large Language Models.

In simple terms:

You download an LLM from Hugging Face, load it into GPU memory, and use vLLM to serve requests from applications.

```
              User
                |
                v
         Your Application
                |
                v
             vLLM
                |
                v
          LLM Model
                |
                v
             NVIDIA GPU
                |
                v
          Generated Text
```
Without vLLM, you can load a model using Hugging Face Transformers and generate responses.

However, vLLM provides additional inference optimizations.

- PagedAttention
- Continuous batching
- Efficient KV-cache management
- Tensor parallelism
- Pipeline parallelism
- Prefix caching
- Quantization support
- Distributed inference
- OpenAI-compatible API

## Two important inference phases:
| Phase | Responsibility |
|---|---|
| Prefill | Processes the input prompt |
| Decode | Generates the output tokens |

### Prefill
The model processes the input tokens and creates the KV cache.

### Decode
Model generates token one-by-one reusing the KV cache.

## vLLM Architecture
| Component | Responsibility |
|---|---|
| API Server | Accepts inference requests |
| Scheduler | Schedules incoming requests |
| Tokenizer | Converts text into tokens |
| Model Executor | Executes model computation |
| Attention Backend | Performs attention operations |
| PagedAttention | Manages KV-cache blocks efficiently |
| GPU Worker | Executes computation on GPUs |
| Detokenizer | Converts generated tokens into text |

## Download first LLM
Install Hugging Face CLI:
```
uv pip install -U huggingface_hub
```
Download model:
```
hf download Qwen/Qwen2.5-1.5B-Instruct \
  --local-dir /models/Qwen2.5-1.5B-Instruct
```
Check Downloaded file:
```
ls -lh /models/Qwen2.5-1.5B-Instruct
```

## Run First model using vLLM
```
vllm serve /models/Qwen2.5-1.5B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype auto \
  --gpu-memory-utilization 0.90 \
  --max-model-len 8192
```

## Send First API Request:
```
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/models/Qwen2.5-1.5B-Instruct",
    "messages": [
      {
        "role": "user",
        "content": "Explain Kubernetes GPU scheduling."
      }
    ],
    "max_tokens": 200,
    "temperature": 0.7
  }'
```

## Important vLLM Parameters
| Parameter | Meaning |
|---|---|
| `--model` | Model path or Hugging Face model ID |
| `--host` | API server host |
| `--port` | API server port |
| `--dtype` | Model computation data type |
| `--tensor-parallel-size` | Number of GPUs used for tensor parallelism |
| `--pipeline-parallel-size` | Number of pipeline stages |
| `--gpu-memory-utilization` | Fraction of GPU memory allocated for vLLM |
| `--max-model-len` | Maximum supported sequence length |
| `--max-num-seqs` | Maximum number of sequences scheduled together |
| `--max-num-batched-tokens` | Token budget for a scheduler iteration |
| `--quantization` | Quantization configuration |
| `--kv-cache-dtype` | KV-cache data type |


