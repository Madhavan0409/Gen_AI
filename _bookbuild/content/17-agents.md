# Chapter 17 — Agents: Letting the Model Choose the Path

Part VI · Agents — source: `Agents/agent.ipynb`, `Final_Project/money_mentor_final_project.ipynb`
{: .chapter-meta }

> **The one-paragraph version**
> An agent is a model in a loop with tools. You give it a goal, it decides whether to call a tool, sees the result, and decides again — until it produces a final answer. That flexibility is powerful and expensive: every loop iteration is another model call, and every tool is another way to be wrong.

## 17.1 Chain vs agent

| | Chain | Agent |
|---|---|---|
| Path | Fixed at build time | Decided at runtime |
| Predictability | High | Moderate |
| Cost | Known | Variable |
| Debugging | Straightforward | Requires traces |
| Best for | Known workflows | Open-ended requests |

Use a chain when you can enumerate the steps. Use an agent when the user's request determines the steps.

```text
Chain:  extract -> validate -> save -> confirm
Agent:  "handle my expenses this week"  (unknown how many, which categories, what checks)
```

The capstone uses both, correctly: an LCEL chain extracts the expense, an agent decides when to log and check budgets, and a parallel chain gathers opinions.

## 17.2 The loop

```text
1. Send messages + tool schemas to the model
2. Model returns either:
     a. a final answer, or
     b. one or more tool calls
3. If tool calls: execute them, append results, go to 1
4. If final answer: stop
```

You never write that loop with `create_agent` — but you should know it exists, because every symptom maps to a step.

```python
from langchain.agents import create_agent

agent = create_agent(llm, tools)
result = agent.invoke({
    "messages": [("user", "How many words are in 'Hello world this is LangChain'?")]
})
print(result["messages"][-1].content)
```

The return value is the full message history, not just the answer. That is deliberate: the trace shows which tools ran.

## 17.3 Steering with a system prompt

```python
money_agent = create_agent(
    llm,
    tools,
    system_prompt=(
        "You are Money Mentor's accountant. "
        "Whenever the user reports an expense you MUST: "
        "1) call log_expense to save it, "
        "2) call check_budget for that category, "
        "3) reply in ONE short line confirming the log and the budget status."
    ),
)
```

A good agent system prompt specifies:

- **Role** — who it is
- **Mandatory steps** — what must happen before answering
- **Tool policy** — when to use which tool
- **Output shape** — how long, what format
- **Refusal policy** — what it must not do

Vague prompts produce agents that answer from memory instead of calling tools, or call every tool "just in case".

## 17.4 The capstone agent in action

```python
my_week = [
    "Spent ₹350 on zomato food delivery",
    "Auto fare to office, ₹60 cash",
    "Bought shoes online for ₹1800 by credit card",
]
for msg in my_week:
    reply = money_agent.invoke({"messages": [("user", msg)]})["messages"][-1].content
    print(reply)
```

Each message triggers two tool calls (`log_expense`, `check_budget`) and a final line. That is three model calls per expense, plus the tools. For 20 expenses a month, trivial. For 10,000 users, a cost model.

> **Rule of thumb**
> Estimate agent cost as `(1 + average_tool_calls) × calls × users`. Then decide whether a deterministic chain would do.

## 17.5 Termination and limits

Without a limit, an agent can loop: call a tool, misread the result, call it again, forever.

Guardrails:

```python
agent = create_agent(llm, tools, system_prompt="...")  # plus runtime limits
result = agent.invoke(
    {"messages": [("user", query)]},
    config={"recursion_limit": 10},
)
```

Also enforce at the application layer:

- **Max steps** per request.
- **Max wall-clock time**.
- **Max tokens**.
- **Max spend** per user per day.

Fail closed: when a limit is hit, return a safe message and log the trace.

## 17.6 Failure modes

| Failure | Symptom | Mitigation |
|---|---|---|
| **Tool loop** | Same tool called repeatedly | Step limit, clearer tool output, "stop when done" instruction |
| **Wrong tool** | Plausible but irrelevant call | Sharper descriptions, fewer tools |
| **Bad arguments** | `"ten"` for `float` | Strict schemas, validation, error message |
| **Over-eager tools** | Calls a tool for chit-chat | "Only use tools when..." instruction |
| **Under-eager** | Answers from memory when data exists | "You MUST call..." instruction |
| **Prompt injection** | Retrieved text triggers a tool | Treat retrieved content as data; authorise outside the model |
| **Non-determinism** | Different tools on identical input | Lower temperature, evaluation set |

The most dangerous is prompt injection, because the agent has *agency*. A RAG chain that is injected produces a bad answer; an agent that is injected can send an email, delete a record, or call a paid API. Chapter 22 treats this in depth.

## 17.7 Observability

Log, for every step:

```python
{
  "request_id": "...",
  "step": 2,
  "model": "...",
  "tool_calls": [{"name": "log_expense", "args": {...}}],
  "tool_result": "...",
  "tokens": {"in": 1200, "out": 80},
  "latency_ms": 840,
}
```

Without this you cannot answer "why did it do that?" — and with agents, that is the only question that matters.

## 17.8 The repo's two agent styles

| File | Style | Trade-off |
|---|---|---|
| `Agents/agent.ipynb` | `create_agent` (framework loop) | Less code, less control |
| `Ollama/test.ipynb` | Hand-built LangGraph loop | Full control, more code |
| `Final_Project` | `create_agent` + system prompt | Pragmatic |

Chapter 18 walks through the hand-built graph, because building the loop once teaches you what the framework is doing.

## 17.9 When *not* to use an agent

- The steps are known → chain.
- The task is one retrieval + one answer → RAG chain.
- Latency budget is tight → chain.
- Actions are destructive and the request is ambiguous → ask a clarifying question first.
- You cannot observe or bound the loop → do not ship it.

> **Rule of thumb**
> Start with a chain. Promote to an agent only when you can point at a request that a chain cannot handle.

## 17.10 What happens without agent discipline

- A simple expense logger becomes a 12-call, 8-second request.
- The agent calls `check_budget` before `log_expense` and reports a stale number.
- Identical inputs produce different tool sequences, so tests are flaky.
- A poisoned document causes a destructive action.
- The bill arrives before the observability does.

## 17.11 Check yourself

1. Describe the agent loop in four steps without naming a framework.
2. Why does `create_agent` return the full message list instead of the final string?
3. Give a task that looks agentic but should be a chain.
4. Which failure mode does a step limit mitigate, and which does it not?
