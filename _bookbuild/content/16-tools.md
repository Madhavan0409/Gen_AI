# Chapter 16 — Tools: Giving the Model Hands

Part VI · Agents — source: `Agents/agent.ipynb`, `Final_Project/money_mentor_final_project.ipynb`
{: .chapter-meta }

> **The one-paragraph version**
> A tool is a normal function with a name, a description, and a typed signature, exposed to the model. The model does not run code; it emits a request to call a tool with arguments, your runtime executes it, and the result goes back into the conversation. Tools are how an LLM moves from talking to doing.

## 16.1 The smallest possible tool

```python
from langchain_core.tools import tool

@tool
def get_word_count(text: str) -> str:
    """Count the number of words in the given text."""
    return f"{len(text.split())} words"
```

`@tool` builds three things from the function:

| From the code | Becomes |
|---|---|
| name `get_word_count` | Tool name the model calls |
| docstring | Description the model reads when choosing |
| `text: str` | JSON Schema argument |

You can call it like a function for testing:

```python
print(get_word_count.invoke({"text": "Hello world this is LangChain"}))
# "5 words"
```

That direct invocation is important. **Test every tool without the model first.** If the tool is wrong, no amount of agent prompting will fix it.

## 16.2 The description is the interface

The model chooses tools by reading descriptions. Vague descriptions produce wrong calls.

```python
# Bad
@tool
def process(data: str) -> str:
    """Process the data."""

# Good
@tool
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Convert an amount between ISO currency codes, e.g. INR to USD.

    Use this whenever the user asks for a price in a different currency.
    Returns the converted amount with the target currency code.
    """
```

Rules for descriptions:

1. Say **when** to use it, not only what it does.
2. Name the units and formats.
3. State the return shape.
4. Mention failure behaviour ("returns an error string if the code is unknown").
5. Keep it to a few lines; long descriptions consume tokens on every call.

## 16.3 Good tool design

| Principle | Why |
|---|---|
| **One job per tool** | Easier selection, easier testing |
| **Typed, narrow arguments** | Fewer malformed calls |
| **Return strings or simple JSON** | The model must be able to read it |
| **Be idempotent where possible** | Retries are common |
| **Never return secrets** | Tool output enters the prompt and logs |
| **Fail with a readable message** | The agent can recover |
| **Authorise inside the tool** | The model cannot be trusted to enforce policy |

Example from the capstone:

```python
@tool
def log_expense(amount: float, category: str) -> str:
    """Save an expense into the ledger."""
    LEDGER.append({"amount": amount, "category": category.lower()})
    return f"Logged ₹{amount} under '{category}' ({len(LEDGER)} expenses saved)"
```

Simple, readable, and it returns a confirmation the model can quote. But note: it mutates a module-level list. In a real service that would be a database call with a user ID, and the tool would need to verify that the user is allowed to write.

## 16.4 Tool errors

Two philosophies:

```python
# Raise: the agent loop stops
def strict(x: str) -> str:
    return int(x)

# Return a message: the agent can retry
@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression."""
    try:
        return str(eval(expression))
    except Exception:
        return "Invalid mathematical expression"
```

For recoverable input errors, return a message. For authorisation failures or destructive-action refusals, raise — you do not want the model retrying a forbidden action.

> **Rule of thumb**
> Return errors the model can fix (bad format, missing value). Raise errors the model must not fix (permission denied, invalid target).

And never use bare `eval` on model output in anything exposed to users. A calculator should parse a restricted arithmetic grammar, not execute arbitrary Python.

## 16.5 Side effects and confirmation

Read-only tools can be called freely. Write tools need policy:

```text
read_file        -> allow
search_docs      -> allow
send_email       -> require confirmation
delete_account   -> require confirmation + role check
transfer_money   -> require confirmation + limit check
```

The confirmation must happen **outside** the model. A prompt that says "ask the user first" is not a security control; the model can be persuaded to skip it. Enforce with a permission layer that inspects the tool call and blocks or prompts.

## 16.6 Tool result shape

A tool should return something the model can consume in one read:

```python
# Good
"Order 1234: shipped, arrives 2026-11-28"

# Bad
"<Response [200]>"                  # no information
"{'status': 200, 'data': {...}}"    # unreadable blob
"Error!"                             # nothing to act on
```

If the raw API returns JSON, summarise the fields that matter:

```python
@tool
def order_status(order_id: str) -> str:
    """Look up the shipping status of an order by ID."""
    r = api.get(f"/orders/{order_id}").json()
    return f"Order {order_id}: {r['status']}, arrives {r['eta']}"
```

## 16.7 Tools in the repo

`Agents/agent.ipynb` defines two trivial tools and hands them to `create_agent`:

```python
@tool
def reverse_text(text: str) -> str:
    """Reverse the given text."""
    return text[::-1]

tools = [reverse_text, get_word_count]
agent = create_agent(llm, tools)

response = agent.invoke({
    "messages": [("user", "How many words are in 'Hello world this is LangChain'?")]
})
print(response["messages"][-1].content)
```

The interesting test is the second one:

```python
agent.invoke({"messages": [("user", "Explain Machine Learning?")]})
```

The model answers directly without calling a tool. That is correct behaviour: an agent should not use a hammer for every question. If it *did* call `reverse_text` for "Explain ML", the tool descriptions would be too broad.

## 16.8 What happens without disciplined tools

- The agent calls the wrong tool because descriptions overlap.
- A tool returns a 200 KB JSON blob and blows the context window.
- The model passes `"ten"` to a numeric argument and the tool crashes.
- A write tool is called twice because the retry was not idempotent.
- A prompt injection in a retrieved document triggers a destructive tool.
- `eval` executes model-authored code on your server.

## 16.9 Check yourself

1. What three things does `@tool` extract from a function?
2. Why must you test a tool with `.invoke()` before giving it to an agent?
3. Rewrite this description to be usable: `"""Process data."""`
4. Which failure should raise rather than return a message, and why?
