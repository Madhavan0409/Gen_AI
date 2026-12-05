# Chapter 21 — Capstone: Money Mentor

Part VIII · Production — source: `Final_Project/money_mentor_final_project.ipynb`
{: .chapter-meta }

> **The one-paragraph version**
> Money Mentor is the repository's integration test: a personal expense tracker where you type plain English and the system extracts structured data, logs it, checks budgets, gathers three expert opinions in parallel, and produces a validated month-end report. It uses four ideas — Pydantic, agents, LCEL, and parallel execution — in the smallest useful combination.

## 21.1 The architecture

```text
 "spent ₹250 on swiggy"
          |
   [1] Expense extraction     Pydantic + with_structured_output
          |                   -> Expense(amount, category, payment_mode)
   [2] Log and check          Agent + 3 tools
          |                   -> LEDGER, BUDGETS
   [3] Expert opinions        LCEL RunnableParallel
          |                   -> analyst | coach | guard
   [4] Month-end report       Pydantic + LCEL
                              -> HealthCheck(score, status, biggest, tip)
```

Each stage uses the right tool for its shape:

| Stage | Shape | Technique |
|---|---|---|
| 1 | Unstructured → structured | Schema-constrained extraction |
| 2 | Multi-step action with decisions | Agent |
| 3 | Independent parallel analyses | `RunnableParallel` |
| 4 | Structured synthesis | Schema-constrained generation |

This is the architectural lesson of the whole book: **do not use one technique for every stage**.

## 21.2 Step 1 — Extraction

```python
class Expense(BaseModel):
    amount: float = Field(gt=0, description="Amount spent in rupees")
    category: str = Field(
        description="One of: food, travel, shopping, entertainment, others"
    )
    payment_mode: str = Field(description="e.g. cash, upi, credit card")

expense_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You extract expense details from casual messages. "
     "Category must be exactly one of: food, travel, shopping, entertainment, others."),
    ("human", "{message}"),
])

expense_chain = expense_prompt | llm.with_structured_output(Expense)
```

```python
expense = expense_chain.invoke(
    {"message": "Ordered biryani on swiggy for ₹280, paid by UPI"}
)
print(expense)
# amount=280.0 category='food' payment_mode='upi'
```

Why it works: the provider enforces the schema, `gt=0` rejects negative amounts, and `amount` is a float so arithmetic is safe.

Failure to watch: `"₹1,250"` must become `1250.0`. Test with Indian number formatting, decimals, and words ("twelve hundred"). Add those to a small evaluation set.

## 21.3 Step 2 — Tools and the agent

```python
LEDGER = []
BUDGETS = {"food": 3000, "travel": 1500, "shopping": 2000, "entertainment": 1000}

@tool
def log_expense(amount: float, category: str) -> str:
    """Save an expense into the ledger."""
    LEDGER.append({"amount": amount, "category": category.lower()})
    return f"Logged ₹{amount} under '{category}' ({len(LEDGER)} expenses saved)"

@tool
def check_budget(category: str) -> str:
    """Check how much budget is left for a spending category this month."""
    cat = category.lower()
    limit = BUDGETS.get(cat, 1000)
    spent = sum(e["amount"] for e in LEDGER if e["category"] == cat)
    left = limit - spent
    return (f"{cat}: spent ₹{spent} of ₹{limit}, ₹{left} left"
            if left >= 0 else
            f"{cat}: OVER budget by ₹{-left}! Limit was ₹{limit}")

@tool
def total_spent() -> str:
    """Get the total money spent so far from the ledger."""
    total = sum(e["amount"] for e in LEDGER)
    return f"Total spent so far: ₹{total} across {len(LEDGER)} expenses"
```

Test the tools directly before giving them to the model:

```python
print(log_expense.invoke({"amount": 280, "category": "food"}))
print(check_budget.invoke({"category": "food"}))
print(total_spent.invoke({}))
```

Then:

```python
money_agent = create_agent(
    llm,
    [log_expense, check_budget, total_spent],
    system_prompt=(
        "You are Money Mentor's accountant. "
        "Whenever the user reports an expense you MUST: "
        "1) call log_expense to save it, "
        "2) call check_budget for that category, "
        "3) reply in ONE short line confirming the log and the budget status."
    ),
)
```

The mandatory sequence is the key. Without it, the model might log without checking, or check before logging and report a stale total.

## 21.4 Step 3 — Parallel experts

```python
def expert(name: str, role: str):
    prompt = ChatPromptTemplate.from_messages([
        ("system", f"You are {name}. {role} Reply in max 2 short sentences."),
        ("human", "This month's expenses:\n{ledger}"),
    ])
    return prompt | llm | StrOutputParser()

experts_chain = RunnableParallel(
    analyst=expert("Analyst Ravi", "Find which category eats the most money."),
    coach=expert("Savings Coach Meena", "Give ONE practical tip to save more."),
    guard=expert("Budget Guard Vikram", "Warn about any overspending danger."),
)
```

```python
ledger_text = "\n".join(f"- ₹{e['amount']} on {e['category']}" for e in LEDGER)
opinions = experts_chain.invoke({"ledger": ledger_text})
```

Three model calls run concurrently, so latency is the slowest, not the sum. They are independent by design: no expert depends on another's output, which is exactly when parallelism is safe.

If you later make the coach depend on the analyst's finding, the parallelism disappears and you need sequencing (or a graph).

## 21.5 Step 4 — Structured synthesis

```python
class HealthCheck(BaseModel):
    score: int = Field(ge=0, le=100, description="Financial health score out of 100")
    status: str = Field(description="Exactly one of: 'Healthy', 'Watch out', 'Danger'")
    biggest_expense_category: str
    saving_tip: str = Field(description="The single best action to take next month")

report_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are Money Mentor writing the month-end report. "
     "Combine the experts' opinions into an honest verdict. "
     "Keep 'saving_tip' under 20 words."),
    ("human", "EXPENSES:\n{ledger}\n\nEXPERTS' OPINIONS:\n{opinions}"),
])

report_chain = report_prompt | llm.with_structured_output(HealthCheck)
```

```python
report = report_chain.invoke({
    "ledger": ledger_text,
    "opinions": "\n".join(f"{k}: {v}" for k, v in opinions.items()),
})
print(report.score, report.status, report.saving_tip)
```

`ge=0, le=100` is the business rule made executable. The model cannot return 140, and if it tries, you get a validation error instead of a corrupt dashboard.

## 21.6 What the capstone gets right

| Decision | Why it matters |
|---|---|
| Pydantic at both ends | No string parsing, no invalid scores |
| Tools are plain functions | Testable without the LLM |
| Agent only for the action stage | Cost and unpredictability contained |
| Parallel experts | Latency reduction with independent work |
| System prompt with mandatory steps | Predictable tool sequence |
| `temperature=0.2` | Mostly deterministic, slight natural variation |
| `StrOutputParser` only where text is needed | Objects stay objects |

## 21.7 What it would need for production

The notebook is a demo, and honest about it. Real deployment needs:

1. **Persistence** — `LEDGER` is a module-level list; it dies with the process. Use a database keyed by user and month.
2. **Multi-user isolation** — every tool needs a `user_id` and an authorisation check.
3. **Currency handling** — `₹` is embedded in strings; store amounts as integers in paise and a currency code.
4. **Idempotency** — a retried `log_expense` must not double-count. Accept a client-supplied `expense_id`.
5. **Validation of categories** — use `Literal[...]` instead of free-text `str`.
6. **Audit log** — record every tool call with arguments and result.
7. **Evaluation** — a labelled set of messages with expected extracted fields.
8. **Limits** — max expenses per message, max spend, rate limits.
9. **Secrets** — no keys in the notebook; load from environment.
10. **Tests** — unit tests for tools, schema tests for extraction, one end-to-end test with a fake LLM.

## 21.8 Extending it

A ladder of exercises, each adding one concept:

| Exercise | Concept |
|---|---|
| Persist the ledger in SQLite | State, transactions |
| Add `/report` command with an argument | CLI parsing, commands |
| Add a "delete last expense" tool | Destructive action + confirmation |
| Support multiple currencies | Schema design, conversion tool |
| Add a monthly summary chart | Data extraction → visualisation |
| Serve it over FastAPI | API design, streaming |
| Expose the tools over MCP | Chapter 20 |
| Add retrieval over past months | RAG over ledger notes |
| Add a supervisor agent | Multi-agent graphs |

## 21.9 The integration lesson

Every chapter appears here in miniature:

- Chapter 4: the message is messy natural language.
- Chapter 7–9: not used directly, but the same "represent, then compare" idea underpins extraction.
- Chapter 13: LCEL composes prompt, model, and parser.
- Chapter 14: Pydantic enforces the contract.
- Chapter 16: tools turn functions into actions.
- Chapter 17: the agent decides the sequence.
- Chapter 18: the same loop, if hand-built, would be a graph.
- Chapter 22: everything missing is a production concern.

A system is not the sum of its chapters; it is the **interfaces** between them. The schema is the interface between text and code. The tool is the interface between reasoning and action. The report schema is the interface between the model and the UI.

## 21.10 Check yourself

1. Why is `with_structured_output` used twice but `create_agent` only once?
2. What breaks if the agent checks the budget before logging the expense?
3. Why is parallel expert analysis safe here but not if the coach needed the analyst's output?
4. Pick three production gaps and describe the smallest fix for each.
