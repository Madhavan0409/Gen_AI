# Chapter 15 — Memory and Sessions

Part V · LangChain — source: `Memory/memory.ipynb`, `Chatgpt_terminal/task.py`, `Chatgpt_terminal/task_agent.py`
{: .chapter-meta }

> **The one-paragraph version**
> Chat APIs are stateless. The "memory" of a conversation is the list of previous messages that you resend with every request. Session memory is therefore three decisions: **where the history lives, how it is keyed to a user, and how it is trimmed** when it outgrows the context window.

## 15.1 The illusion and the mechanism

```python
llm.invoke("My name is Alice.")
llm.invoke("What is my name?")
# -> "I don't know"  (the second call never saw the first)
```

The second request contains only the second sentence. To make it work, resend both:

```python
messages = [
    ("human", "My name is Alice."),
    ("ai", "Nice to meet you, Alice."),
    ("human", "What is my name?"),
]
llm.invoke(messages)     # -> "Your name is Alice."
```

That is the entire mechanism. Frameworks add storage and trimming around it.

## 15.2 `MessagesPlaceholder`

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])
```

The placeholder marks where the stored messages are injected. Without it, history has nowhere to go and is silently ignored — a common source of "the memory does not work" bugs.

## 15.3 A session store

```python
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.output_parsers import StrOutputParser

chain = prompt | llm | StrOutputParser()

store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

chain_with_memory = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

chain_with_memory.invoke(
    {"input": "My name is Alice."},
    config={"configurable": {"session_id": "user_1"}},
)
```

Two keys matter:

| Key | Meaning |
|---|---|
| `input_messages_key="input"` | Which input field is the new user message |
| `history_messages_key="history"` | Which prompt variable receives the history |

The third key, `session_id`, is passed at call time through `config`, not baked into the chain. That is what makes one chain serve many users.

```python
answer = chain_with_memory.invoke(
    {"input": "What is my name?"},
    config={"configurable": {"session_id": "user_1"}},
)
# -> "Your name is Alice."
```

## 15.4 The repo's CLI implementations

`Chatgpt_terminal/task.py` is the correct pattern: a `store`, a factory, `RunnableWithMessageHistory`, and a loop that increments `session_id` when the user asks for a new session.

`Chatgpt_terminal/task_agent.py` is the cautionary version. It builds a plain list and appends dicts:

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("human", "{hisory}"),          # typo: "hisory"
])

history.append({"user_query": user_input})
response = chain.invoke({"history": history})   # key does not match "{hisory}"
```

Three separate bugs in five lines:

1. `{hisory}` is a typo, so the prompt variable is not the one being supplied.
2. The dict key is `history`, not `hisory`.
3. Appending dicts does not create message objects; a chat model expects roles/content.

It fails, is caught by the broad `except`, and prints "Error => ...". This is exactly why broad exception handling hides bugs — the loop `break`s and the user assumes the model is down.

> **Rule of thumb**
> Never wrap an LLM loop in a bare `except Exception: break`. Log the exception type and message, and distinguish configuration errors from transient failures.

## 15.5 Memory does not scale by default

Every turn appends two messages. Token usage grows roughly linearly, and latency grows with it. Eventually the context window overflows and the request fails — or, worse, the provider silently truncates and the model forgets the beginning.

Strategies:

| Strategy | How | Trade-off |
|---|---|---|
| **Window** | Keep the last N turns | Forgets old facts |
| **Token budget** | Keep newest messages under X tokens | Similar, more precise |
| **Summarisation** | Replace old turns with a summary | Costs a call; loses detail |
| **Retrieval memory** | Store turns, retrieve relevant ones | More infrastructure |
| **Entity memory** | Extract durable facts ("name: Alice") | Needs extraction logic |

A practical hybrid:

```python
MAX_TOKENS = 3000

def trim(messages, max_tokens=MAX_TOKENS):
    total, kept = 0, []
    for m in reversed(messages):
        t = count_tokens(m.content)
        if total + t > max_tokens:
            break
        kept.append(m)
        total += t
    return list(reversed(kept))
```

Keep the system message and the most recent user turn unconditionally; trim the middle first.

## 15.6 Persistence

`InMemoryChatMessageHistory` dies with the process. For anything real:

| Store | Use |
|---|---|
| Redis | Fast, TTL, multi-instance |
| Postgres | Durable, queryable, joins with users |
| DynamoDB / Firestore | Serverless apps |
| File | Prototypes only |

The interface stays the same: a function `session_id -> history object`. Only the implementation changes.

```python
def get_session_history(session_id: str):
    rows = db.query("SELECT role, content FROM messages WHERE session_id = ? ORDER BY id", session_id)
    hist = InMemoryChatMessageHistory()
    for role, content in rows:
        hist.add_user_message(content) if role == "user" else hist.add_ai_message(content)
    return hist
```

Serialisation of message objects is provider-specific; store `role` and `content`, not pickled LangChain objects.

## 15.7 Isolation and privacy

- **Never** key memory by something the client controls without authentication. `session_id="admin"` must not read another user's history.
- Include the tenant/user ID in the key and enforce it server-side.
- Set a retention period. Conversation logs are personal data in most jurisdictions.
- Redact secrets before storing: users paste keys and passwords into chat.
- Allow deletion. "Clear my history" is a product requirement and often a legal one.

## 15.8 What happens without deliberate memory design

- The assistant forgets the user's name between turns.
- History is injected into the wrong variable and silently ignored.
- Token usage grows until requests start failing at turn 30.
- A process restart erases every conversation.
- One user's history leaks to another because the session key was guessable.
- Summarisation is added only after the bill arrives.

## 15.9 Check yourself

1. Why is the model described as stateless when the chat UI feels stateful?
2. What do `input_messages_key` and `history_messages_key` control?
3. Which trimming strategy would you choose for a 200-turn support conversation, and why?
4. Name three things you must not store in conversation memory.

## 15.10 Lab: observe the failure

```python
# No memory
print(llm.invoke("My name is Alice.").content)
print(llm.invoke("What is my name?").content)

# With memory
chain_with_memory.invoke({"input": "My name is Alice."},
                         config={"configurable": {"session_id": "s1"}})
print(chain_with_memory.invoke({"input": "What is my name?"},
                               config={"configurable": {"session_id": "s1"}}).content)
```

Then inspect `store["s1"].messages` and count the tokens. Repeat for ten turns and watch the growth. That number is your future bill.
