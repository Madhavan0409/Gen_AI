# Chapter 13 — LCEL: Composing Chains

Part V · LangChain — source: `LCEL/template.ipynb`, `LCEL/parallel_lcel.ipynb`, `LCEL/Task1_LCEL.ipynb`
{: .chapter-meta }

> **The one-paragraph version**
> LCEL (LangChain Expression Language) is a small protocol plus a pipe operator. Anything implementing `Runnable` can be composed with `|`, and the result is itself a `Runnable`. That gives you `invoke`, `batch`, `stream`, and `ainvoke` for free on the whole pipeline. The only thing that ever breaks is **input/output shape** — which key goes into which step.

## 13.1 The three-piece chain

```python
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages([
    ("system", "You detect the language of the text. Reply with one word."),
    ("human", "{text}"),
])

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
parser = StrOutputParser()

chain = prompt | llm | parser

print(chain.invoke({"text": "Machine Learning oru easyana subject."}))
```

Read `|` as "output of the left becomes input of the right":

```text
dict  -> prompt -> PromptValue -> llm -> AIMessage -> parser -> str
```

The parser exists because `llm.invoke` returns a message object. `StrOutputParser` extracts `.content`. Without it, every downstream step receives an object it probably cannot use.

## 13.2 Prompt templates

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("human", "Resume: {resume}"),
])
```

- `{name}` declares an input variable.
- `invoke({...})` must supply every variable or you get a `KeyError`.
- Role tuples can be `system`, `human`, `ai`, or `tool`.

`PromptTemplate` is the single-string variant:

```python
from langchain_core.prompts import PromptTemplate

template = """Answer using the product details.
Product: {product}
Question: {question}"""
prompt = PromptTemplate.from_template(template)
```

Use `ChatPromptTemplate` for chat models; it maps cleanly onto the provider's message format.

## 13.3 `RunnableParallel` and `RunnablePassthrough`

`parallel_lcel.ipynb` runs three analyses of the same resume at once:

```python
from langchain_core.runnables import RunnableParallel

final_chain = RunnableParallel(
    skills=skill_chain,
    summarize=summarize_chain,
    missing_skills=missing_skills_chain,
)

result = final_chain.invoke({"resume": sample_resume})
print(result["skills"])
print(result["summarize"])
print(result["missing_skills"])
```

Each branch receives the same input dict and produces one key of the output dict. The calls happen concurrently, so latency is roughly the slowest branch rather than the sum.

`RunnablePassthrough` forwards its input unchanged, which is how you keep the original question alongside retrieved context:

```python
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

chain = RunnableParallel(
    context=retriever,
    question=RunnablePassthrough(),
) | prompt | llm | parser

chain.invoke("What is the refund policy?")
```

`RunnablePassthrough.assign(...)` adds keys without discarding the input:

```python
chain = (
    RunnablePassthrough.assign(context=retriever)
    | prompt
    | llm
    | parser
)
```

## 13.4 The shape bug (a real one from the repo)

`Task1_LCEL.ipynb` composes two chains directly:

```python
full_chain = translate_chain | summarize_chain
final_response = full_chain.invoke({
    "text": "Machine Learning oru easyana subject..."
})
```

`translate_chain` ends in `StrOutputParser`, so it outputs a **string**. `summarize_chain` starts with a prompt that declares `{text}`, so it expects a **dict**. The second step receives a string and fails with a missing-variable error.

The fix is to wrap the output in the shape the next prompt expects:

```python
from langchain_core.runnables import RunnableLambda

to_dict = RunnableLambda(lambda text: {"text": text})
full_chain = translate_chain | to_dict | summarize_chain
```

Or restructure so both prompts share the same variable name and use a passthrough:

```python
summarize_chain = (
    {"text": RunnablePassthrough()}
    | summarize_prompt
    | llm
    | parser
)
```

> **Rule of thumb**
> Before composing, write down each step's input type and output type. LCEL does not type-check the pipe; it fails at runtime on the first shape mismatch.

This class of bug is so common that it deserves a habit: invoke every chain with a single example before composing it with anything else.

## 13.5 `batch`, `stream`, and async

```python
responses = chain.batch([
    {"text": "hello"},
    {"text": "bonjour"},
    {"text": "hola"},
])
```

`batch` runs requests concurrently (with provider rate limits as the real constraint). The repo's Pydantic notebook uses `chain.batch(user_input)` for four product questions — the right instinct, since four sequential calls would take four times as long.

`stream` yields chunks:

```python
for chunk in chain.stream({"text": "Summarise this document"}):
    print(chunk, end="", flush=True)
```

Async variants (`ainvoke`, `abatch`, `astream`) matter in web servers where blocking a worker for two seconds per request is unacceptable.

## 13.6 `RunnableLambda` and branching

Any function can join a chain:

```python
from langchain_core.runnables import RunnableLambda

clean = RunnableLambda(lambda d: {**d, "text": d["text"].strip()})
chain = clean | prompt | llm | parser
```

Conditional routing:

```python
from langchain_core.runnables import RunnableBranch

branch = RunnableBranch(
    (lambda x: x["kind"] == "code", code_chain),
    (lambda x: x["kind"] == "math", math_chain),
    default_chain,
)
```

For anything more than a two-way branch, prefer LangGraph (Chapter 18). LCEL is for pipelines; graphs are for control flow.

## 13.7 Resilience: retries and fallbacks

```python
robust = chain.with_retry(stop_after_attempt=3)
fallback = chain.with_fallbacks([cheap_chain])
```

- `with_retry` handles transient provider errors.
- `with_fallbacks` switches models or providers when the primary fails.

In production, combine both: retry twice, then fall back to a smaller model, then return a safe message.

## 13.8 Debugging a chain

Three habits:

1. **Inspect the prompt** before sending it:

```python
print(prompt.invoke({"resume": "..."}).to_string())
```

2. **Log intermediate outputs** by inserting a lambda:

```python
def show(x):
    print("STEP:", type(x), repr(x)[:300])
    return x

chain = prompt | llm | RunnableLambda(show) | parser
```

3. **Invoke each step alone.** If `chain.invoke` fails, `prompt.invoke` and `llm.invoke` almost always reveal which one.

Common errors:

| Error | Cause |
|---|---|
| `KeyError: 'text'` | Missing prompt variable |
| `Expected a mapping` | String passed where a dict is required |
| `AttributeError: 'str' has no attribute ...` | Parser output used where a message is expected |
| `ValidationError` | Structured output does not match the schema |

## 13.9 What LCEL is *not*

- Not an agent framework: it has no loop, no tool selection, no state.
- Not a replacement for functions: a three-step chain is often clearer as plain Python.
- Not magic: it is method chaining over `Runnable` objects.

The value is uniformity: one interface for prompts, models, parsers, retrievers, functions, and the composition of all of them.

## 13.10 What happens without understanding shapes

- You spend an afternoon on a `KeyError` that a one-line print would have found.
- You compose a string-producing chain into a dict-consuming one and blame the model.
- You call `invoke` in a loop for 50 items and wait 50× longer than `batch`.
- You stream a chain whose parser buffers everything, so nothing streams.

## 13.11 Check yourself

1. What does `StrOutputParser` actually do, and when can you omit it?
2. Why does `RunnableParallel` reduce latency, and what limits that reduction?
3. Fix `translate_chain | summarize_chain` without changing either chain's internals.
4. When should you reach for LangGraph instead of LCEL branching?
