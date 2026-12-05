# Chapter 23 — What to Learn Next

Part VIII · Production — a roadmap from this repository to real systems
{: .chapter-meta }

> **The one-paragraph version**
> You now have the full spine: clean text → chunk → embed → retrieve → generate → structure → act → serve. The next step is not another framework. It is **depth on the parts you will actually operate**: evaluation, retrieval quality, cost, and security. Build one system end to end, then improve it with measurements.

## 23.1 The eight-week plan

| Week | Focus | Deliverable |
|---|---|---|
| 1 | Chapters 4–6 | Clean + chunk a real corpus; assert outputs |
| 2 | Chapters 7–9 | Build and persist an index with metadata |
| 3 | Chapter 10 | Working RAG with citations and refusal |
| 4 | Chapter 11 | 30-query evaluation set; baseline metrics |
| 5 | Chapters 12–14 | Hybrid + rerank + structured output |
| 6 | Chapters 15–18 | Memory, one tool, one agent, one graph |
| 7 | Chapters 19–20 | Local model fallback + MCP server |
| 8 | Chapter 22 | Tests, traces, cost cap, injection tests |

One deliverable per week. If week 4 slips, do not start week 5 — evaluation is the multiplier on everything else.

## 23.2 The project ladder

Build these in order. Each adds exactly one hard concept.

1. **CLI summariser** — one file in, one summary out. Prompt + parser.
2. **Document Q&A** — chunk, embed, FAISS, grounded prompt.
3. **Evaluated Q&A** — add 30 labelled queries and Recall@k.
4. **Multi-document assistant** — metadata filters, citations, deduplication.
5. **Structured extractor** — Pydantic schema + repair loop + batch.
6. **Support agent** — three tools, mandatory sequence, step limits.
7. **Graph workflow** — approval gate before a destructive tool.
8. **MCP tool server** — expose the retriever to another host.
9. **Production service** — API, traces, budget, fallbacks, tests.

Stop at any rung and you have something useful. Most portfolios contain too many rung-2 projects and none at rung 6.

## 23.3 Anti-patterns to unlearn

| Anti-pattern | Why it fails |
|---|---|
| Prompt-first debugging | Most failures are retrieval or data failures |
| Adding agents for simple flows | Cost, latency, nondeterminism |
| "Just use a bigger model" | Does not fix missing context or bad schemas |
| No evaluation set | Every change is a guess |
| One giant chunk per document | Retrieval precision collapses |
| Storing keys in notebooks | Immediate security incident |
| Screenshot-driven development | No regression detection |
| Fine-tuning before RAG | Expensive, slow to update, no citations |
| Ignoring token budgets | Surprise bills and truncated prompts |
| Trusting retrieved text | Prompt injection |

## 23.4 Where depth pays off

If you can only go deep on three things, choose:

1. **Retrieval quality** — chunking, hybrid search, reranking, evaluation. This is where most user-visible quality lives.
2. **Evaluation** — without it, the other two are unfalsifiable.
3. **Security and permissions** — the difference between a demo and something you can expose to users.

## 23.5 How to read a new framework

When a new library appears, ask five questions:

1. What is the core object? (`Runnable`, `Document`, `StateGraph`, `Tool`)
2. What is the composition operator? (`|`, edges, decorators)
3. Where does state live? (chain input, graph state, session store)
4. What is the failure mode? (shape mismatch, missing key, loop)
5. How do I observe it? (traces, callbacks, logs)

You will recognise 80% of any new GenAI library within an hour.

## 23.6 Keeping current without chasing hype

- Follow **release notes** of the three libraries you actually use, not twenty.
- Read **model cards** for context length, training data, and limitations.
- Benchmark on **your** data, not leaderboards.
- Prefer **boring, stable** components for infrastructure (Postgres, object storage, queues).
- Treat every new "agent framework" as a rewrite of the loop in Chapter 18 until proven otherwise.

## 23.7 The one thing to remember

> **The model is the least reliable component and the easiest to replace.**
> Invest in the data pipeline, the retrieval quality, the schema contracts, the evaluation harness, and the permissions. Those survive model upgrades. Prompts do not.

## 23.8 Final exercise

Take the repository's RAG pipeline and make it production-shaped without changing the model:

1. Fix normalization and add assertions.
2. Add chunk metadata and citations.
3. Build a 30-query evaluation set.
4. Add BM25 + RRF.
5. Add a reranker.
6. Add a refusal test and an injection test.
7. Log retrieval IDs with every answer.
8. Write the one-page runbook: how to re-index, roll back, and debug a bad answer.

If you can do that, you can operate a RAG system. Everything else is details.
