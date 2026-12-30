| Tool | Best use case | Important capabilities |
|---|---|---|
| MLflow | Traditional ML + LLM evaluation | Experiments, model comparison, evaluation, tracing |
| Evidently AI | Traditional ML model monitoring | Data drift, data quality, prediction quality |
| DeepEval | LLM evaluation | Hallucination, answer relevance, correctness |
| Ragas | RAG evaluation | Faithfulness, context precision, context recall |
| Langfuse | LLM application monitoring | Tracing, evaluation, prompt management |
| Arize Phoenix | LLM observability | Tracing, evaluation, debugging |
| Promptfoo | Prompt and model testing | Model comparison, security testing, red teaming |

### which tools should you use?

| Your requirement | Recommended tool |
|---|---|
| Traditional ML model evaluation | MLflow |
| Data drift and quality monitoring | Evidently AI |
| LLM evaluation | DeepEval |
| RAG application evaluation | Ragas |
| LLM tracing and observability | Langfuse |
| LLM security testing | Promptfoo |

### What matrics do this tools evaluate?

| Metric | What it checks |
|---|---|
| Accuracy / Correctness | Is the answer correct? |
| Faithfulness | Is the answer supported by the retrieved context? |
| Hallucination | Is the model generating unsupported information? |
| Answer Relevance | Does the answer address the question? |
| Context Precision | Are retrieved documents relevant? |
| Context Recall | Did retrieval find the required information? |
| Latency | How long does the model take to respond? |
| Throughput | How many requests or tokens can it process? |
| Token Usage | How many input and output tokens are consumed? |

### Recommended MLOps Architecture
```
             Dataset
                |
                v
          ML Model / LLM
                |
                v
           Evaluation
                |
       +--------+--------+
       |                 |
       v                 v
    DeepEval            Ragas
       |                 |
       +--------+--------+
                |
                v
              MLflow
                |
       +--------+--------+
       |                 |
       v                 v
  Evaluation UI      Model Registry
       |
       v
   Deployment
       |
       v
  vLLM / KServe
       |
       v
 Prometheus + Grafana
```
