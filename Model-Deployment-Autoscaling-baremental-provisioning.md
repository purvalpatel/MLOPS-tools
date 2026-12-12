## Model Deployment with GPUs and Autoscaling on a Bare-Metal Cluster

Deploying AI/ML models on a bare-metal GPU cluster requires three major components:
1. GPU orchestration: Allocate and manage GPUs across multiple physical servers.
2. Model serving: Deploy LLM or ML models as scalable inference services.
3. Autoscaling: Automatically increase or decrease model replicas based on incoming traffic, GPU utilization, request queues, and latency.

For a bare-metal environment with NVIDIA GPUs (such as H100, A100, or L40S), I would recommend a combination of Kubernetes + NVIDIA GPU Operator + KServe or Ray Serve + vLLM + Prometheus/Grafana.


Let's understand the architecture and implementation.
### 1. Overall architecture
Consider a cluster with:
- 2 physical GPU servers.
- 8 × NVIDIA H100 GPUs per server.
- Total 16 GPUs.
- High-speed networking between servers.
- Kubernetes deployed on bare metal.
<img width="1528" height="860" alt="image" src="https://github.com/user-attachments/assets/9985fb0a-b8ba-43cb-a7da-68d7a1e95b46" />
<img width="1577" height="860" alt="image" src="https://github.com/user-attachments/assets/94616c9d-baaf-4615-92fd-5f2b9b31f54b" />
<img width="1795" height="860" alt="image" src="https://github.com/user-attachments/assets/1fa99652-e1c0-4478-8ca6-db4020ac7e6f" />

#### Architecture flow
```
                 Users / Applications
                         |
                         |
                    Load Balancer
                         |
                         |
                  API Gateway / Ingress
                         |
                         |
                 Model Serving Layer
                   (KServe / Ray)
                         |
             +-----------+-----------+
             |                       |
         GPU Server 1            GPU Server 2
          8 × H100                8 × H100
             |                       |
       Model Replica             Model Replica
             |                       |
       vLLM Inference            vLLM Inference
             |                       |
       GPU Allocation            GPU Allocation
             |                       |
       NVIDIA GPU Operator + Kubernetes
                         |
                Monitoring Layer
              Prometheus + Grafana
                         |
                 Autoscaling Engine
```

### 2. Technology stack

Here is the recommended technology stack.
| Component | Technology | Responsibility |
|---|---|---|
| Container orchestration | Kubernetes | Manage GPU workloads |
| GPU management | NVIDIA GPU Operator | Expose and manage GPUs |
| GPU scheduling | Kubernetes scheduler | Schedule GPU workloads |
| Advanced scheduling | Kueue / Volcano | Queue and schedule GPU jobs |
| Model serving | KServe / Ray Serve | Deploy model endpoints |
| LLM inference | vLLM | Efficient LLM inference |
| Model storage | MinIO / NFS | Store model weights |
| Monitoring | Prometheus | Collect metrics |
| Visualization | Grafana | GPU and application dashboards |
| Autoscaling | KEDA / HPA | Scale model replicas |
| Load balancing | NGINX / HAProxy | Distribute inference traffic |


Official documentation:
- Kubernetes
- NVIDIA GPU Operator
- KServe
- Ray Serve
- vLLM
- KEDA

### 3. Deploying models across multiple GPUs
There are two important deployment approaches.

#### A. Single-server multi-GPU deployment
Suppose you have:
```
GPU Server 1
 ├── GPU 0
 ├── GPU 1
 ├── GPU 2
 ├── GPU 3
 ├── GPU 4
 ├── GPU 5
 ├── GPU 6
 └── GPU 7
```

You can deploy an LLM using tensor parallelism.

Example:
```
vllm serve meta-llama/Llama-3.1-70B-Instruct \
    --tensor-parallel-size 8 \
    --host 0.0.0.0 \
    --port 8000
```

Here:
- Tensor parallelism = 8.
- Model computation is distributed across 8 GPUs.
- The GPUs work together to serve inference requests.
This is useful when the model is too large or too slow to run efficiently on one GPU.

#### B. Multi-server multi-GPU deployment
Now consider:
```
Server 1: 8 × H100
Server 2: 8 × H100

Total: 16 × H100
```
You can use:
- Tensor parallelism.
- Pipeline parallelism.
- Distributed inference.
For example:
```
                LLM Model
                    |
          Pipeline Parallelism
                    |
           +--------+--------+
           |                 |
        Server 1          Server 2
         8 GPUs             8 GPUs
           |                 |
      Model Layers       Model Layers
           |                 |
           +--------+--------+
                    |
               Inference
```
A possible configuration is:
```
--tensor-parallel-size 8
--pipeline-parallel-size 2
```
This distributes the model across 16 GPUs.

Important: Multi-node inference requires appropriate distributed execution configuration, networking, NCCL communication, and compatible model support. High-speed InfiniBand or RoCE networking is particularly important.

### 4. Understanding autoscaling
This is the most important part of the architecture.

Autoscaling can happen at three different levels.

#### Level 1: Application-level autoscaling
Increase or decrease model replicas depending on incoming traffic.

Example:
| Condition | Action |
|---|---|
| Requests per second increase | Increase replicas |
| Request queue increases | Increase replicas |
| GPU utilization exceeds 85% | Consider scaling out |
| Traffic decreases | Scale down replicas |
| No requests for a configured period | Scale down if safe |


Example:
```
                 Incoming Requests
                         |
                         |
                   Model Service
                         |
               Current: 2 Replicas
                         |
                 Traffic increases
                         |
                 Autoscaling Engine
                         |
               Desired: 4 Replicas
                         |
             +-----------+-----------+
             |           |           |
          Replica 1  Replica 2  Replica 3/4
```

Kubernetes HPA or KEDA can handle this.

#### Level 2: GPU-level scheduling
Suppose you have 16 GPUs.
```
Initially:
Server 1: 8 GPUs
Server 2: 8 GPUs

Model A: 4 GPUs
Model B: 4 GPUs
Model C: 2 GPUs
```
When additional requests arrive, the scheduler must identify available GPUs.

For example:
```
Model A: 4 GPUs
Model B: 4 GPUs
Model C: 2 GPUs

Available GPUs: 6
```
The scheduler can allocate available GPUs to additional model replicas, provided their resource requirements and placement constraints are satisfied.

Kubernetes GPU scheduling uses resource requests such as:
```
resources:
  limits:
    nvidia.com/gpu: 2
```
This requests two GPUs for the container.

#### Level 3: Physical node autoscaling
This is where bare-metal infrastructure differs from AWS or Azure.

In the cloud:
```
Traffic increases
       |
       v
Create EC2 GPU instance
       |
       v
Join Kubernetes cluster
       |
       v
Deploy additional model
```
On bare metal, you cannot instantly create another physical GPU server.

Instead, you need infrastructure automation.

Possible technologies:
- MAAS for physical server provisioning.
- Metal³ / Cluster API for bare-metal Kubernetes lifecycle management.
- Ansible for server configuration.
- IPMI / Redfish for server power management.
- Kubernetes Cluster Autoscaler or custom node-provisioning controllers.

Example:
```
             GPU utilization increases
                       |
                       v
               Check free GPUs
                       |
                No GPUs available
                       |
                       v
             Check available servers
                       |
                       v
               Provision new node
                       |
                       v
              Install GPU drivers
                       |
                       v
               Join Kubernetes
                       |
                       v
               Deploy model replica
```
Important: Physical node autoscaling is slower than pod autoscaling. You should maintain a pool of preconfigured GPU servers or spare capacity for faster scaling.

### 5. Implementing autoscaling with KEDA

Suppose you deploy a model using Kubernetes and want to scale according to inference request queue length.

You can use **KEDA**.

Example ScaledObject:
```
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: llm-autoscaler
spec:
  scaleTargetRef:
    name: llm-inference
  minReplicaCount: 1
  maxReplicaCount: 4
  pollingInterval: 15
  cooldownPeriod: 120

  triggers:
    - type: prometheus
      metadata:
        serverAddress: http://prometheus-operated.monitoring.svc:9090
        metricName: inference_queue_size
        threshold: "20"
        query: sum(llm_requests_waiting)
```

What happens?
| Queue length | Action |
|---|---|
| 0–20 | Maintain current replicas |
| Above 20 | Scale up |
| Queue decreases | Consider scaling down |
| Maximum 4 replicas | Stop scaling |

This is an illustrative configuration. The Prometheus query and metric must match your actual serving stack.

Important: Scaling an LLM replica may require several GPUs. For example, if every replica requires 4 GPUs, you cannot schedule four replicas on a 16-GPU cluster if other workloads consume some of those GPUs.

Also, avoid scaling an LLM purely on GPU utilization. Queue length, time to first token (TTFT), inter-token latency, and request throughput are often better indicators of serving pressure.

### 6. GPU monitoring and autoscaling metrics
You should monitor the following metrics.
| Metric | Purpose |
|---|---|
| GPU utilization | GPU compute load |
| GPU memory utilization | Memory consumption |
| GPU memory temperature | Hardware health |
| GPU power consumption | Power monitoring |
| Requests per second | Incoming traffic |
| Pending request queue | Traffic pressure |
| TTFT | Time to first token |
| Token generation throughput | Model performance |
| P95/P99 latency | User experience |
| KV cache utilization | LLM memory pressure |


Recommended monitoring architecture:
```
NVIDIA GPUs
     |
     v
DCGM Exporter
     |
     v
Prometheus
     |
     +------------------+
     |                  |
     v                  v
   Grafana          KEDA / HPA
                        |
                        v
                 Kubernetes Scaling
```
Use NVIDIA DCGM Exporter:

NVIDIA DCGM Exporter Documentation

###7. Important challenge: GPU autoscaling is not CPU autoscaling
Consider this example:
```
You have 16 H100 GPUs.

Each model replica requires 4 GPUs.
```
Therefore:
```
Total GPUs = 16

Replica 1 = 4 GPUs
Replica 2 = 4 GPUs
Replica 3 = 4 GPUs
Replica 4 = 4 GPUs

Maximum replicas = 4
```
Now traffic increases.

KEDA requests 2 additional replicas.

However, Kubernetes cannot schedule them because there are no free GPUs.

This means:

**Application autoscaling does not guarantee GPU capacity.**

You need both:
1. Application-level autoscaling.
2. GPU-aware capacity management.
You should also consider:
- GPU fragmentation.
- Model loading time.
- GPU memory requirements.
- Network bandwidth.
- GPU topology and NVLink.
- Multi-node communication.
- Model warm-up time.

For large LLMs, keeping a minimum number of warm replicas is often better than scaling from zero.


### 8. Recommended production architecture

For a bare-metal GPU cluster, I would implement the following:

| Layer | Recommended solution |
|---|---|
| Infrastructure | Bare-metal GPU servers |
| OS | Ubuntu Server |
| Container runtime | containerd |
| Orchestration | Kubernetes |
| GPU management | NVIDIA GPU Operator |
| Scheduling | Kubernetes + Kueue |
| Model serving | vLLM |
| Serving orchestration | KServe or Ray Serve |
| Autoscaling | KEDA + HPA |
| Metrics | Prometheus |
| Dashboards | Grafana |
| GPU telemetry | DCGM Exporter |
| Model registry | MLflow |
| Model storage | MinIO |
| Infrastructure automation | Ansible |
| Physical provisioning | MAAS / Redfish |


Deployment lifecycle
```
1. User uploads model
         |
         v
2. Model registered in MLflow
         |
         v
3. Model artifacts stored in MinIO
         |
         v
4. Kubernetes deployment created
         |
         v
5. GPU scheduler allocates resources
         |
         v
6. vLLM loads model
         |
         v
7. Service becomes available
         |
         v
8. Prometheus monitors performance
         |
         v
9. KEDA/HPA adjusts replicas
         |
         v
10. GPU capacity controller handles
    additional node requirements
```

### 9. How I would implement this project
I would divide implementation into five phases.
| Phase | Implementation | Expected outcome |
|---|---|---|
| Phase 1 | Kubernetes + NVIDIA GPU Operator | GPU resources available in Kubernetes |
| Phase 2 | vLLM + model deployment | Model inference endpoint |
| Phase 3 | Prometheus + Grafana + DCGM | GPU and inference monitoring |
| Phase 4 | KEDA + GPU-aware scheduling | Automatic model scaling |
| Phase 5 | MAAS/Redfish + node provisioning | Bare-metal infrastructure scaling |


### My recommendation:

For a 16 × H100 bare-metal environment:
- Use Kubernetes to manage physical GPU servers.
- Use NVIDIA GPU Operator for GPU management.
- Use vLLM for LLM inference.
- Use Ray Serve or KServe for model serving.
- Use KEDA for request-based autoscaling.
- Use Prometheus and DCGM for GPU monitoring.
- Use Ansible and MAAS/Redfish for physical server provisioning.

One important architectural decision: If you are deploying large LLMs that need all 16 GPUs simultaneously, use distributed model parallelism. If you are deploying several independent models, use separate GPU-backed replicas and scale them independently. These are two different deployment strategies.

### 10. Let's determine the architecture for your cluster
One question will help determine the correct implementation:

What type of model deployment are you planning?
1. **LLM deployment**: Llama, Qwen, DeepSeek, etc., using vLLM with multi-GPU inference.
2. **Multiple AI models**: Deploy several independent models, each with dedicated GPU resources.
3. **Dynamic model serving**: Load and unload models depending on user requests.
4. **Complete AI platform**: Kubernetes-based GPU cluster with model registry, deployment, monitoring, autoscaling, and bare-metal node provisioning.
