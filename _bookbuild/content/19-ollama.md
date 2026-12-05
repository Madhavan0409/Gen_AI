# Chapter 19 — Local Models with Ollama

Part VII · Local & Interop — source: `Ollama/test.ipynb`, `Ollama/test copy.ipynb`, `RAG_MCP/readme.md`
{: .chapter-meta }

> **The one-paragraph version**
> Ollama runs open-weight language models on your own machine and exposes them through a local HTTP API. You trade the quality of frontier models for privacy, zero marginal cost, and offline operation. It is the right tool for development, private data, and high-volume cheap tasks — and the wrong tool when you need frontier reasoning.

## 19.1 Install and run

```bash
ollama pull qwen2.5:1.5b
ollama list
ollama run qwen2.5:1.5b
```

`ollama pull` downloads weights to `~/.ollama/models`. `ollama run` starts an interactive chat. The server listens on `http://localhost:11434` and starts on demand.

```bash
curl http://localhost:11434/api/tags      # list installed models
```

## 19.2 From Python

```python
from langchain_ollama import ChatOllama

llm = ChatOllama(model="qwen2.5:1.5b", temperature=0)
print(llm.invoke("What is 125 * 24?").content)
```

Because Ollama also exposes an OpenAI-compatible endpoint, any OpenAI SDK can talk to it:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
resp = client.chat.completions.create(
    model="qwen2.5:1.5b",
    messages=[{"role": "user", "content": "Hello"}],
)
```

The API key is ignored but often required by the SDK.

## 19.3 What the numbers mean

Model names encode size: `1.5b`, `7b`, `8b`, `70b` mean billion parameters.

| Size | Typical RAM (Q4) | Runs on | Quality |
|---|---|---|---|
| 1–2B | 1–3 GB | Any laptop | Basic instructions, weak reasoning |
| 7–8B | 5–7 GB | 16 GB laptop / small GPU | Decent assistant |
| 13–14B | 9–12 GB | 24 GB GPU / 32 GB RAM | Good |
| 30–70B | 20–48 GB | Workstation / multi-GPU | Strong, near-frontier on some tasks |

Rough formula for quantised weights:

```text
RAM ≈ parameters × bytes_per_parameter + context_overhead
Q4 ≈ 0.5–0.6 bytes/parameter
Q8 ≈ 1 byte/parameter
FP16 ≈ 2 bytes/parameter
```

So a 7B model at Q4 is about 4–5 GB of weights, plus a KV cache that grows with context length.

> **Rule of thumb**
> If the model does not fit in memory, it will spill to disk and become unusably slow. Choose the largest model that fits with headroom for context.

## 19.4 Quantisation

Quantisation compresses weights with small quality loss.

| Format | Bits/weight | Quality | Size |
|---|---|---|---|
| `q8_0` | 8 | Near-original | 2× Q4 |
| `q5_k_m` | ~5 | Very good | 1.25× Q4 |
| `q4_k_m` | ~4 | Good default | 1× |
| `q3_k_m` | ~3 | Noticeable degradation | 0.75× |
| `q2_k` | ~2 | Poor | 0.5× |

Ollama tags encode this: `qwen2.5:1.5b-instruct-q4_K_M`. For most work, `q4_k_m` is the sweet spot.

## 19.5 The honest limits of small models

The repo uses `qwen2.5:1.5b` for a routing decision and a calculator. That is appropriate. It is not appropriate for:

- nuanced RAG answers over long contexts
- reliable structured output with many fields
- multi-step tool use
- instruction hierarchies and safety

A 1.5B model will often ignore "respond exactly with USE_TOOL" and emit a sentence instead. That is why Chapter 18 recommends schema-based routing.

| Task | 1.5B | 7–8B | 30B+ |
|---|---|---|---|
| Casual chat | OK | Good | Very good |
| Classification | OK | Good | Excellent |
| JSON extraction | Fragile | Good | Excellent |
| RAG answer synthesis | Weak | Decent | Strong |
| Multi-step agent | Poor | OK | Good |

## 19.6 Context length and `num_ctx`

Ollama defaults to a modest context window (often 2k–4k tokens depending on version and model). RAG prompts can exceed it silently.

```python
llm = ChatOllama(
    model="qwen2.5:7b",
    temperature=0,
    num_ctx=8192,        # request a larger window
)
```

Larger context costs memory and slows generation. Measure before raising it.

## 19.7 When local wins

| Situation | Local | Cloud |
|---|---|---|
| Regulated data cannot leave the building | ✅ | ❌ |
| Offline / air-gapped | ✅ | ❌ |
| Millions of cheap classification calls | ✅ | Costly |
| Frontier reasoning | ❌ | ✅ |
| No GPU available | Slow | ✅ |
| Rapid prototyping with best quality | ❌ | ✅ |

A common production split: local model for PII redaction and routing, cloud model for the final answer.

## 19.8 Operational details

- **Keep-alive**: Ollama unloads models after idle time; the first request after unload is slow. `keep_alive="30m"` keeps it warm.
- **Concurrency**: one model instance serialises requests unless configured otherwise; a queue forms under load.
- **Logs**: `ollama serve` logs to the console; check it when a request hangs.
- **Model updates**: tags move. Pin a digest for reproducibility.
- **Security**: the API has no auth by default and binds to localhost. Never expose port 11434 publicly.

## 19.9 The repo's local pipeline

`Ollama/test.ipynb` runs the entire agent on `qwen2.5:1.5b`, including the routing decision and answer synthesis. It works for `125 * 24` because the task is narrow and the tool does the arithmetic.

`test copy.ipynb` mixes a local model for routing with a cloud Gemini model for structured product extraction:

```python
llm = ChatOllama(model="qwen2.5:1.5b", temperature=0)
model = ChatGoogleGenerativeAI(model="gemini-3.5-flash").with_structured_output(Product)
```

That hybrid is a genuinely good pattern: cheap local routing, capable cloud extraction. It is also a reminder to check that both models see the same prompt format.

## 19.10 What happens without this knowledge

- You download a 70B model on a 16 GB laptop and conclude local models are unusable.
- You leave the default 2k context and silently truncate RAG prompts.
- You expect a 1.5B model to follow a 30-line system prompt.
- You expose the Ollama port and let the internet use your GPU.
- You benchmark one quantisation and generalise to all.

## 19.11 Check yourself

1. Estimate the RAM for a 7B model at Q4 with 8k context. What dominates?
2. Why does a small model fail at "respond exactly with USE_TOOL"?
3. Name two tasks you would keep local even if a cloud model were free.
4. What does `num_ctx` change, and what does it cost?
