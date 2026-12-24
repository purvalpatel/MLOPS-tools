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

## GPU parallelism

Suppose you have 8 GPUs. How can you use all 8 GPUs to run one model ? <br>
vLLM supports several parallelism strategies.
### Tensor Parallelism
Tensor parallelism divides model computations across GPUs.
```
--tensor-parallel-size 8
```

### Pipeline Parallelism
Pipeline parallelism divides model layers across GPUs.
```
--pipeline-parallel-size 4
```
for e.g.
```
GPU 0: Layers  1-20
GPU 1: Layers 21-40
GPU 2: Layers 41-60
GPU 3: Layers 61-80
```
### Data Parallelism (DP)
Data parallelism creates multiple model replicas to process independent requests.


Deploy vLLM across multiple GPUs.
```
vllm serve /models/YOUR_MODEL \
  --tensor-parallel-size 8 \
  --pipeline-parallel-size 1 \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype auto \
  --gpu-memory-utilization 0.90
```

## Prefill and Decode seperation
<img width="1804" height="960" alt="image" src="https://github.com/user-attachments/assets/9805e487-00f5-4390-80bc-c692af938514" />

| Technology | Responsibility |
|---|---|
| Prefill | Processes input prompt |
| Decode | Generates output tokens |
| KV Cache | Stores attention keys and values |
| NIXL | Transfers KV cache |
| Router | Coordinates Prefill and Decode |
| Extensible KV Cache | Supports virtual-memory-based KV-cache allocation |

## NIXL Connector ( NVIDIA Inference Xfer library )
NIXL is especially useful when **Prefill** and **Decode** run on **different** servers.
```
SERVER 1                     SERVER 2

Prefill Worker               Decode Worker
     |                            |
     v                            |
  KV Cache                        |
     |                            |
     v                            |
 NIXL Connector --------------> NIXL Connector
                  RDMA
                                   |
                                   v
                             Decode Execution
```
NIXL transfers KV-cache data between the workers.

**It does not transfer model weights.**

NIXL provides asynchronous transfer operations, allowing the Decode instance to retrieve KV-cache data from the Prefill instance.

Depending on hardware and configuration, it can use:
- GPUDirect RDMA.
- InfiniBand/RoCE.
- UCX communication transports.
- Supported GPU-to-GPU communication mechanisms.

## Extensible KV Cache
**Traditional KV Cache allocation** : Estimates GPU memory for KV-cache during initialization of vLLM.
**Extensible KV Cache** : Controls how vLLM allocates and manage GPU kv-cache memory. it also performa model initialization and warm up.

--enable-extensible-kv-cache

### How to configure Prefill and Decode in vLLM?

#### Server 1: Prefill
```
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

export VLLM_NIXL_SIDE_CHANNEL_HOST=10.10.10.101

export VLLM_NIXL_SIDE_CHANNEL_PORT=5600

export UCX_NET_DEVICES=all

vllm serve /models/YOUR_MODEL \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 8 \
  --enable-extensible-kv-cache \
  --kv-transfer-config '{
    "kv_connector": "NixlConnector",
    "kv_role": "kv_producer",
    "kv_load_failure_policy": "fail"
  }'
```

#### Server 2 : Decode
```
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

export VLLM_NIXL_SIDE_CHANNEL_HOST=10.10.10.102

export VLLM_NIXL_SIDE_CHANNEL_PORT=5600

export UCX_NET_DEVICES=all

vllm serve /models/YOUR_MODEL \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 8 \
  --enable-extensible-kv-cache \
  --kv-transfer-config '{
    "kv_connector": "NixlConnector",
    "kv_role": "kv_consumer",
    "kv_load_failure_policy": "fail"
  }'
```




