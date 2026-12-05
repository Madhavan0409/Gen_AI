# Chapter 18 — LangGraph: Agents as State Machines

Part VI · Agents — source: `Ollama/test.ipynb`, `Ollama/test copy.ipynb`
{: .chapter-meta }

> **The one-paragraph version**
> LangGraph models an agent as a graph: a typed state object flows through nodes, and edges decide where it goes next. Nodes are ordinary functions that read state and return updates. Conditional edges implement branching. Compiling produces a runnable app. It is the explicit, inspectable version of the loop that `create_agent` hides.

## 18.1 Why a graph at all

A chain is linear. An agent needs cycles: reason → act → observe → reason. LangGraph adds:

- **Explicit state** — you can see every field at every step.
- **Cycles with conditions** — retry, escalate, ask a human.
- **Deterministic control flow** where you want it, LLM decisions where you do not.
- **Checkpointing** — pause, resume, replay (in production setups).
- **Visualisation** — the graph is a diagram you can inspect.

If your workflow is "A then B then C", use LCEL. If it is "try A, maybe loop back, branch on the result", use a graph.

## 18.2 State

```python
from typing import TypedDict

class AgentState(TypedDict):
    question: str
    decision: str
    tool_result: str
    answer: str
```

`TypedDict` describes the shape. Every node receives the whole state and returns a dict of the fields it changed.

```python
def agent(state: AgentState):
    ...
    return {"decision": decision}       # partial update
```

LangGraph merges the returned dict into the state. You never mutate the input in place; return updates.

> **Rule of thumb**
> Keep state minimal and serialisable. If it cannot be written to JSON, it cannot be checkpointed, replayed, or debugged.

## 18.3 The repo's calculator agent

`Ollama/test.ipynb` builds a complete agent without `create_agent`. The flow:

```text
START -> agent (decide) -> [conditional] -> tool -> answer -> END
                                      \--> answer -> END
```

### Node 1: decide

```python
def agent(state: AgentState):
    prompt = f"""
You are an AI Agent.
User Question:
{state['question']}
If the question requires calculation, respond exactly: USE_TOOL
Otherwise respond exactly: DIRECT_ANSWER
"""
    decision = llm.invoke(prompt).content.strip()
    return {"decision": decision}
```

### Router

```python
def router(state: AgentState) -> str:
    if "USE_TOOL" in state["decision"]:
        return "tool"
    return "answer"
```

The router is a **pure function of state**. No LLM call, no side effects. This is where determinism lives.

### Node 2: use the tool

```python
def use_tool(state: AgentState):
    prompt = f"""
Extract only the mathematical expression from this question.
Question: {state['question']}
Example: "What is 25 * 10?" -> "25 * 10"
"""
    expression = llm.invoke(prompt).content.strip()
    result = calculator.invoke({"expression": expression})
    return {"tool_result": result}
```

Note the two-step pattern: the LLM converts natural language to arguments, then ordinary code executes. The tool itself never parses prose.

### Node 3: answer

```python
def final_answer(state: AgentState):
    if state.get("tool_result"):
        prompt = f"Question: {state['question']}\nCalculator: {state['tool_result']}\nGive only the final answer."
    else:
        prompt = f"Answer clearly: {state['question']}"
    return {"answer": llm.invoke(prompt).content}
```

### Wiring

```python
from langgraph.graph import StateGraph, START, END

graph = StateGraph(AgentState)
graph.add_node("agent", agent)
graph.add_node("tool", use_tool)
graph.add_node("answer", final_answer)

graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", router, {"tool": "tool", "answer": "answer"})
graph.add_edge("tool", "answer")
graph.add_edge("answer", END)

app = graph.compile()

result = app.invoke({
    "question": "What is 125 * 24?",
    "decision": "",
    "tool_result": "",
    "answer": "",
})
print(result["answer"])
```

That is the entire agent loop, made explicit.

## 18.4 Why the string-matching router is fragile

```python
if "USE_TOOL" in state["decision"]:
```

The small `qwen2.5:1.5b` model is asked to emit exactly `USE_TOOL`. It might emit:

```text
USE_TOOL.
I will use the tool.
use_tool
```

Substring matching catches the first and third; the second falls through to a direct answer. Models drift; prompts drift. Two better options:

1. **Structured output** for the decision:

```python
from pydantic import BaseModel
from typing import Literal

class Decision(BaseModel):
    route: Literal["tool", "answer"]
    expression: str | None = None

decider = llm.with_structured_output(Decision)
```

2. **Native tool calling** — let the model emit a tool call and route on `message.tool_calls`. This is what `create_agent` does.

> **Rule of thumb**
> Never parse free-form model text with string matching when a schema can express the same decision. The failure is silent and model-dependent.

## 18.5 Parallel and multi-agent graphs

A graph can fan out and fan in:

```python
graph.add_edge("classify", "billing")
graph.add_edge("classify", "technical")
graph.add_edge(["billing", "technical"], "merge")
```

State fields written by parallel nodes need **reducers** (for example `operator.add` for lists) so updates merge instead of overwriting:

```python
from typing import Annotated
import operator

class State(TypedDict):
    findings: Annotated[list[str], operator.add]
```

Multi-agent patterns — supervisor, handoff, debate — are graphs with more nodes. They are not automatically better; each extra agent adds cost and a new failure mode.

## 18.6 Checkpointing and human-in-the-loop

LangGraph's persistence layer can save state after each step and resume later. That enables:

- **Approval gates**: pause before a destructive tool, wait for a human `yes`.
- **Resume after failure**: restart from the last successful node.
- **Replay**: reproduce exactly what the agent saw.

Even without the built-in checkpointer, designing state as serialisable data is what makes these possible later.

## 18.7 Graph vs `create_agent`

| | `create_agent` | LangGraph |
|---|---|---|
| Code | A few lines | More |
| Control | Prompt-level | Node-level |
| Custom routing | Limited | Full |
| Inspectability | Trace | Graph + state |
| Best for | Standard tool loops | Multi-step, branching, approvals |

The repo uses both: `create_agent` for the expense assistant, a graph for the calculator. Learn the graph once; then the convenience API is no longer mysterious.

## 18.8 What happens without explicit state

- You cannot explain why the agent chose a branch.
- A failure mid-run loses all progress.
- Adding a step requires rewriting the loop.
- Human approval is impossible to insert cleanly.
- Tests assert on prose instead of state transitions.

## 18.9 Check yourself

1. What does a node return, and how is it merged into state?
2. Why is the router a separate pure function instead of another LLM call?
3. Replace the `"USE_TOOL" in decision` check with a typed decision. What changes?
4. When is a linear LCEL chain the better choice?

## 18.10 Lab: add a branch

Extend the calculator graph so that a question containing `"weather"` routes to a `weather` node that calls a mock API, while other non-math questions go straight to `answer`.

```python
def router(state):
    q = state["question"].lower()
    if "weather" in q:
        return "weather"
    if any(op in q for op in ["+", "-", "*", "/", "calculate"]):
        return "tool"
    return "answer"
```

Draw the resulting graph on paper before writing code. If you cannot draw it, the state machine is not clear enough to implement.
