# Chapter 3 — Talking to a Model: Providers and APIs

Part I · Foundations — source: `GEMINI_LLM/llm.ipynb`, `LLM/huggingface.ipynb`, `Ollama/*`
{: .chapter-meta }

> **The one-paragraph version**
> Every provider exposes the same shape: send a list of role-tagged messages plus parameters, receive a message plus token usage. SDKs differ in names, not in concept. Learn one SDK deeply, learn the raw HTTP shape once, and you can switch providers in an afternoon.

## 3.1 The universal request

```json
{
  "model": "some-model",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Explain GenAI in one sentence."}
  ],
  "temperature": 0.2
}
```

And the universal response:

```json
{
  "choices": [
    {"message": {"role": "assistant", "content": "Generative AI builds models that create new content..."}}
  ],
  "usage": {"prompt_tokens": 24, "completion_tokens": 31, "total_tokens": 55}
}
```

Roles:

| Role | Purpose |
|---|---|
| `system` | Persistent behaviour and constraints. Highest authority. |
| `user` | The request. |
| `assistant` | Prior model turns, used for history and few-shot examples. |
| `tool` | Results returned from a tool call (provider-specific shape). |

## 3.2 Google Gemini through LangChain

The repo's first real call:

```python
from langchain_google_genai import ChatGoogleGenerativeAI

llm_model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.environ["GEMINI_API_KEY"],
)

response = llm_model.invoke("Explain GenAI ?")
print(response.content)
```

Three things to notice:

1. **`invoke` accepts a plain string** and wraps it as a human message. Convenient, but explicit messages are clearer and less provider-dependent.
2. **The result is a message object**, not a string. `.content` is the text. Printing the object shows metadata, token usage, and finish reason.
3. **The model ID is configuration**, not code. Model names change; read them from config or environment.

```python
response = llm_model.invoke([
    ("system", "Answer in exactly one sentence."),
    ("human", "Explain GenAI."),
])
```

> **Rule of thumb**
> Use `ChatGoogleGenerativeAI` for Gemini, `ChatOpenAI` for OpenAI-compatible endpoints, `ChatOllama` for local models. They share the `BaseChatModel` interface: `invoke`, `batch`, `stream`, `with_structured_output`, `bind_tools`.

## 3.3 Raw HTTP: what the SDK hides

`LLM/huggingface.ipynb` skips the SDK and calls a chat-completions endpoint directly:

```python
import os, requests

API_URL = "https://router.huggingface.co/v1/chat/completions"
headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"}

def query(payload):
    response = requests.post(API_URL, headers=headers, json=payload, timeout=60)
    response.raise_for_status()
    return response.json()

response = query({
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "model": "deepseek-ai/DeepSeek-R1:novita",
})

print(response["choices"][0]["message"]["content"])
```

This is worth doing once. It teaches you:

- Authentication is a header, not magic.
- The SDK is a thin wrapper over JSON.
- `raise_for_status()` and a timeout are mandatory. The repo's version omits both, so a 401 or a hung connection looks like a mysterious empty result.

> **Rule of thumb**
> Any HTTP call to a model needs: a timeout, a status check, a retry policy for 429/5xx, and logging of token usage. The SDK version of these is convenient but not automatic.

## 3.4 Local models with Ollama

```bash
ollama pull qwen2.5:1.5b
ollama list
```

```python
from langchain_ollama import ChatOllama

llm = ChatOllama(model="qwen2.5:1.5b", temperature=0)
print(llm.invoke("What is 12 * 8?").content)
```

Ollama runs a local server (default `http://localhost:11434`) and exposes an OpenAI-compatible API. Advantages: no per-token cost, no data leaving the machine, works offline. Disadvantages: smaller models, slower on CPU, and weaker instruction-following.

The repo uses `qwen2.5:1.5b` — a 1.5-billion-parameter model. That is small. It is fine for a calculator demo; it will struggle with nuanced RAG answers. Chapter 19 covers model sizing and quantisation.

## 3.5 Choosing a provider

| Criterion | Cloud API | Local (Ollama) |
|---|---|---|
| Quality | Best available | Limited by hardware |
| Cost | Per token | Electricity |
| Latency | Network + queue | Fast on GPU, slow on CPU |
| Privacy | Data leaves your machine | Stays local |
| Ops | None | You manage the server |
| Rate limits | Yes | No |

The practical pattern is **hybrid**: local models for cheap, private, high-volume subtasks (classification, tagging, rewriting), cloud models for the final user-facing answer.

## 3.6 Parameters that matter

| Parameter | Effect | Typical |
|---|---|---|
| `temperature` | Randomness | 0 for extraction, 0.7 for ideation |
| `max_tokens` | Hard cap on output | 256–2048 |
| `top_p` | Nucleus sampling; alternative to temperature | Leave default |
| `stop` | Strings that end generation | `["\n\n"]` for short answers |
| `seed` | Best-effort reproducibility | Tests only |
| `stream` | Token-by-token delivery | Chat UIs |

Do not tune all of them. Pick temperature first; everything else is a micro-optimisation.

## 3.7 Cost and latency arithmetic

Suppose input costs \$0.10 per million tokens and output \$0.40 per million, and a request uses 2,000 input and 300 output tokens.

```text
input : 2,000 / 1,000,000 * 0.10 = $0.00020
output:   300 / 1,000,000 * 0.40 = $0.00012
total : $0.00032 per request
```

At 10,000 requests/day that is \$3.20/day, or about \$96/month — before retries, evaluation runs, and embeddings. RAG adds embedding cost at ingest (one-time) and query-embedding cost per request (tiny). Agents multiply cost because each tool loop is another model call.

> **Rule of thumb**
> Estimate cost per *user task*, not per call. One agent task can be 5–15 model calls.

## 3.8 Failures you will actually see

| Symptom | Likely cause | Fix |
|---|---|---|
| `401 Unauthorized` | Missing/invalid key | Load from env; never commit |
| `429 Too Many Requests` | Rate limit | Exponential backoff + jitter |
| `400 Bad Request` | Unsupported parameter or model ID | Check provider docs |
| Empty `content` | Safety block, tool call, or truncation | Inspect the full response object |
| Timeout | Long prompt or provider incident | Set timeout, retry, degrade |
| Different answers each run | Non-zero temperature or model update | Pin model version, set `temperature=0` |

The repo's notebooks often print `response` instead of `response.content` first. Do that while learning: the object reveals `response_metadata`, `usage_metadata`, and `finish_reason`, which explain most "why is the answer empty" mysteries.

## 3.9 What happens without this layer

- You copy a model ID from a tutorial that no longer exists and blame your code.
- You hardcode a key, leak it, and cannot rotate without redeploying.
- You build a RAG system on a model with a 4k context window and wonder why long contexts are truncated.
- You run an agent and are surprised by a bill, because you counted one call instead of twelve.

## 3.10 Check yourself

1. What does `.content` hide that the full response object reveals?
2. Why is `temperature=0` important for a JSON extraction chain but not for a brainstorming tool?
3. You need to process 50,000 support tickets privately. Cloud or local? What else would you check before deciding?
4. Add a timeout and a retry to the raw `requests` example. Which status codes would you retry?
