# Chapter 1 — What Generative AI Actually Is

Part I · Foundations — source: `GEMINI_LLM/llm.ipynb`, `LLM/huggingface.ipynb`
{: .chapter-meta }

> **The one-paragraph version**
> A generative model learns the statistical structure of its training data and then produces new samples from that structure. A Large Language Model (LLM) does this for text by repeatedly predicting the next token. Everything else in this book — embeddings, RAG, agents, MCP — exists to compensate for the three limits of that simple mechanism: **it only knows what it was trained on, it has a finite context window, and it cannot act on the world by itself**.

## 1.1 The core mechanism: next-token prediction

An LLM is a function that receives a sequence of tokens and returns a probability for every token in its vocabulary being the next one.

```text
Input:  "The capital of France is"
Output: {"Paris": 0.91, "the": 0.03, "a": 0.02, ...}
```

Generation repeats this: pick a token, append it, run again.

```text
"The capital of France is"            -> "Paris"
"The capital of France is Paris"      -> "."
"The capital of France is Paris."     -> <end>
```

Three consequences follow directly, and they explain almost every behaviour you will encounter:

1. **It is probabilistic.** The same prompt can produce different outputs. `temperature` controls how sharply the model prefers the top candidate.
2. **It has no database.** Facts are compressed into weights during training. If a fact was absent, rare, or has changed, the model may still produce fluent text — this is **hallucination**, not a bug but the predictable result of optimising for plausible continuations.
3. **It only sees the context window.** Anything not in the prompt does not exist for that call. This is the single most important architectural constraint in applied GenAI.

> **Rule of thumb**
> Never ask "does the model know X?" Ask "is X in the context I sent, or reliably in its training data?" If the answer is neither, the model will guess.

## 1.2 Training versus inference

| Phase | What happens | Who does it | Cost |
|---|---|---|---|
| Pre-training | Learn next-token prediction on trillions of tokens | Model vendors | Millions of dollars |
| Fine-tuning | Adjust weights on curated examples | You, sometimes | Tens to thousands of dollars |
| Inference | Run the trained model on your prompt | You, every call | Per-token pricing or local GPU time |
| Retrieval | Fetch relevant text at query time | You | Milliseconds to seconds |

This book is almost entirely about the last two rows. That is deliberate: **most production value comes from inference-time engineering, not from training your own model**.

## 1.3 Tokens, context windows, and why they matter

A token is a sub-word unit. English text averages roughly **4 characters or 0.75 words per token**, but code, JSON, and non-English text are less efficient.

```text
"Generative AI is fun"  ->  ["Gener", "ative", " AI", " is", " fun"]   (5 tokens)
```

The **context window** is the maximum number of tokens the model can attend to in one call — input plus output. Exceed it and the request fails or gets truncated.

Practical implications:

- A 300-page PDF does **not** fit in a prompt. That is why chunking exists (Chapter 6).
- Conversation history grows every turn. That is why memory needs a strategy (Chapter 15).
- Output tokens usually cost more than input tokens. Long chain-of-thought answers are expensive.
- "Lost in the middle": models attend better to the beginning and end of long contexts. Put instructions first and the most relevant retrieved text near the question.

## 1.4 Temperature, sampling, and determinism

`temperature` scales the logits before sampling.

| Temperature | Behaviour | Use for |
|---|---|---|
| `0` | Nearly deterministic, always the top token | Extraction, classification, code, RAG answers |
| `0.2–0.4` | Slight variation, still focused | Most assistants |
| `0.7–1.0` | Creative, more diverse | Brainstorming, marketing copy |
| `> 1.0` | Increasingly incoherent | Rarely useful |

The repo uses `temperature=0` for extraction and product lookup, and `0.2` for the expense assistant. That is the right instinct: **lower temperature for anything whose output you will parse or trust**.

Even at temperature 0, providers do not guarantee bit-identical output across model versions, so never write tests that assert exact strings.

## 1.5 The three ways to give a model knowledge

| Technique | What it does | Changes weights? | Freshness | Best for |
|---|---|---|---|---|
| **Prompting** | Put facts in the prompt | No | Instant | Small, per-request context |
| **RAG** | Retrieve relevant documents, then prompt | No | Instant | Private or changing corpora |
| **Fine-tuning** | Train on examples | Yes | Retrain to update | Style, format, narrow behaviour |

A useful decision rule:

- If the model needs to **know a fact** → retrieve it (RAG).
- If the model needs to **do something** → give it a tool (Chapter 16).
- If the model needs to **behave consistently** → fine-tune or use a strong system prompt.

Fine-tuning is the most over-used and least necessary option. The repo never fine-tunes, and neither will most products.

## 1.6 What "generative" adds beyond classification

Classical ML predicts a label. Generative models produce structured content. That changes the interface:

- Input is natural language, not a fixed feature vector.
- Output can be prose, JSON, code, or a plan.
- Correctness is fuzzy, so evaluation must be designed (Chapter 11).
- Failure is confident and fluent, so guardrails matter (Chapter 22).

The `Embeddings/mini_project.ipynb` spam classifier is a useful contrast: a `CountVectorizer` plus `KNeighborsClassifier` returns a label and a probability. A generative model asked "is this spam?" returns a sentence — and might be persuaded by the message itself. **Classification with an LLM is possible, but it is not automatically better than a 20-line classical baseline.**

## 1.7 The anatomy of a GenAI application

Every serious application in this repo has the same six layers, even when they are implicit:

```text
1. Input            user message, file, or event
2. Preparation      clean text, chunk, embed, validate (Ch 4–8)
3. Context          retrieve documents, history, tool results (Ch 10, 15)
4. Reasoning        the LLM call, prompt, structured output (Ch 3, 13, 14)
5. Action           tools, agents, graphs (Ch 16–18)
6. Delivery         API, CLI, MCP server, UI (Ch 20, 22)
```

When something feels "magical", find which layer is doing the work. When something breaks, isolate the layer before changing the prompt.

## 1.8 Common myths, corrected

| Myth | Reality |
|---|---|
| "The model knows my documents." | Only if you put them in the prompt. |
| "A bigger model removes the need for RAG." | It reduces some errors; it does not grant access to private data. |
| "Temperature 0 makes it deterministic." | Nearly, not exactly, and not across versions. |
| "Agents are always better than chains." | Agents add cost, latency, and unpredictability. Use them when the path is unknown. |
| "Embeddings understand meaning like a human." | They capture distributional similarity, including biases and blind spots. |
| "More context is always better." | Irrelevant context dilutes attention and increases cost. |

## 1.9 What happens without this foundation

If you skip the mental model, you will debug at the wrong layer. The classic symptoms:

- Blaming the model for a retrieval failure (the answer was never in the context).
- Adding "please be accurate" to a prompt when the real fix is chunk overlap.
- Switching models when the actual bug is a `re.sub` that deleted all spaces.
- Building an agent when a two-step chain would be cheaper and more reliable.

Every one of those bugs appears later in this book, in real code from the repo.

## 1.10 Check yourself

1. Why can an LLM produce a confident wrong answer about a document it has never seen?
2. You have a 500-page policy manual and 40 questions a day. Which of the three knowledge techniques fits, and why?
3. What breaks if you set `temperature=1.5` on a JSON extraction task?
4. Your RAG system answers "I don't know" for a question whose answer *is* in the corpus. Which layer do you inspect first?

Answers are less important than the reasoning. If you can name the layer, you can debug the system.
