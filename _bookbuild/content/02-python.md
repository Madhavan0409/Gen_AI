# Chapter 2 — The Python You Actually Need

Part I · Foundations — source: `python_.ipynb`
{: .chapter-meta }

> **The one-paragraph version**
> GenAI code is ordinary Python wrapped around network calls. The parts that matter are the parts that make frameworks legible: classes and inheritance (tools, models, schemas), decorators (`@tool`, `@mcp.tool`), typed dictionaries (graph state), generators (streaming), context managers (files, sessions), and exceptions (retries and fallbacks). If these are shaky, every library looks like magic.

## 2.1 Classes: bundling data with behaviour

A class groups state and the functions that operate on it.

```python
class Document:
    def __init__(self, text: str, source: str):
        self.text = text
        self.source = source

    def preview(self) -> str:
        return self.text[:80]

doc = Document("Retrieval augments generation.", "notes.md")
print(doc.preview())
```

Why it matters here: LangChain's `Document` objects, Pydantic models, chat messages, and MCP tools are all classes. Reading `doc.page_content` is only confusing if you do not know what an attribute is.

### Inheritance

```python
class Animal:
    def speak(self) -> str:
        return "..."

class Dog(Animal):
    def speak(self) -> str:          # override
        return "Woof"

for a in (Animal(), Dog()):
    print(a.speak())                 # polymorphism
```

Frameworks use inheritance for extension points: custom retrievers, custom embeddings, custom tool classes. You will also see **composition** more often than inheritance — a `Runnable` holding another `Runnable` is composition, and it is why `|` works.

### Encapsulation, honestly

Python has no true private fields. `_name` means "internal by convention"; `__name` triggers name mangling. The repo's `TextNormalization` class stores `self.data` and mutates it step by step:

```python
class TextNormalization:
    def __init__(self, data: str):
        self.data = data

    def lowercase(self) -> None:
        self.data = self.data.lower()
```

That is a **pipeline object**. It is convenient for a demo and dangerous for production: each method mutates shared state, so call order matters and errors are hard to localise. Prefer pure functions that return new strings (see Chapter 4).

## 2.2 Decorators: functions that wrap functions

A decorator takes a function and returns a replacement.

```python
import functools

def logged(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        print(f"calling {fn.__name__}")
        return fn(*args, **kwargs)
    return wrapper

@logged
def add(a: int, b: int) -> int:
    return a + b
```

`@logged` is exactly `add = logged(add)`.

This is the mechanism behind three things you will use constantly:

```python
from langchain_core.tools import tool

@tool
def reverse_text(text: str) -> str:
    """Reverse the given text."""
    return text[::-1]
```

`@tool` reads the function **name**, **docstring**, and **type hints** and builds a schema the LLM can call. The docstring is not documentation for humans only — it is the tool description shown to the model.

```python
from mcp.server.mcpserver import MCPServer
mcp = MCPServer("RAG Server")

@mcp.tool()
def search_documents(query: str, k: int = 3) -> str:
    """Search data.txt and return the top k matching text chunks."""
    ...
```

Same pattern, different registry. Once you recognise it, the "magic" disappears.

## 2.3 Iterators and generators: why streaming works

An **iterable** can be looped over. An **iterator** produces values one at a time and remembers its position. A **generator** is the easiest way to write one.

```python
def count_up(n):
    for i in range(n):
        yield i * i

for value in count_up(4):
    print(value)          # 0 1 4 9
```

Nothing is computed until you iterate. That is why `for chunk in llm.stream(prompt)` can print tokens as they arrive instead of waiting for the full answer.

The repo demonstrates the memory point directly:

```python
gen = (num for num in range(10))   # generator expression
print(gen)                          # <generator object ...>
```

A list of 10 million embeddings would consume gigabytes; a generator yields one at a time.

> **Rule of thumb**
> Use a list when you need random access or `len()`. Use a generator when you are streaming, batching, or processing data larger than memory.

## 2.4 Comprehensions and the `bool` of empty containers

```python
squares = [x * x for x in range(5)]          # list
lookup  = {k: len(k) for k in ["a", "bb"]}   # dict
unique  = {x for x in [1, 1, 2]}             # set
```

Idiomatic Python relies on truthiness:

```python
chunks = []
if chunks:              # False when empty
    print("have data")
```

The retrieval-testing notebook uses `bool([]) == False` to explain why `if not relevant_set` is the correct guard before dividing by zero:

```python
return len(hits) / len(relevant_set) if relevant_set else 0.0
```

That single line prevents a `ZeroDivisionError` when a query has no labelled relevant documents.

## 2.5 Typing: the contract that frameworks read

```python
from typing import TypedDict

class AgentState(TypedDict):
    question: str
    decision: str
    tool_result: str
    answer: str
```

`TypedDict` describes a plain `dict` with known keys. LangGraph uses it to know which state channels exist. It is not enforced at runtime, which is why a missing key becomes a `KeyError`, not a type error.

Pydantic is the enforced version:

```python
from pydantic import BaseModel, Field

class Expense(BaseModel):
    amount: float = Field(gt=0)
    category: str
```

Type hints also drive **tool schemas** and **structured output**. A hint is not decoration; it is an API contract sent to the model.

## 2.6 Exceptions, retries, and graceful degradation

LLM calls fail: rate limits, timeouts, malformed JSON, unavailable models.

```python
import time

def call_with_retry(fn, attempts: int = 3, base_delay: float = 1.0):
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            if attempt == attempts - 1:
                raise
            time.sleep(base_delay * (2 ** attempt))
```

Notice the CLI scripts in `Chatgpt_terminal/` wrap the whole loop in `try/except` and `break` on error. That is acceptable for a demo, terrible for production: one transient 429 kills the session. Real code distinguishes **retryable** (timeout, 429, 5xx) from **permanent** (invalid key, bad request) errors.

When a tool fails inside an agent, return a message the model can read instead of raising:

```python
@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression."""
    try:
        return str(eval(expression))
    except Exception:
        return "Invalid mathematical expression"
```

The agent then has a chance to correct itself. (And yes — `eval` on model output is a security hole in any real system; see Chapter 22.)

## 2.7 Context managers

```python
with open("data.txt", "r", encoding="utf-8") as f:
    data = f.read()
```

The file closes even if reading raises. The repo sometimes opens files without `encoding="utf-8"`, which breaks on Windows when the file contains emoji or smart quotes — exactly the mojibake you can see in several notebooks (`â€™`, `Ã©`). Always pass `encoding="utf-8"` for text corpora.

## 2.8 Environment and project hygiene

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Never commit keys. The notebooks in this repo contain literal API keys; that is the single most common security mistake in tutorial code.

```python
import os
api_key = os.environ["GEMINI_API_KEY"]      # fail fast if missing
```

`os.environ[...]` raises `KeyError` when absent — better than sending `None` to an API and getting a confusing 401.

## 2.9 What happens if you skip this

- You will not understand why `@tool` needs a docstring, and your agent will call the wrong tool.
- You will mutate shared state in a class and spend hours chasing order-dependent bugs.
- You will treat a generator like a list, consume it twice, and get empty results the second time.
- You will hardcode a key, push it, and learn about key rotation the hard way.

## 2.10 Check yourself

1. Why does `@tool` change how the model behaves, when it looks like a no-op?
2. What is the difference between `list[Document]` and a generator of documents when building an index?
3. Why is `if relevant_set` safer than `if len(relevant_set) > 0` here? (Both work — which communicates intent better?)
4. Where would you add a retry in `Chatgpt_terminal/task.py`, and which exceptions would you retry?
