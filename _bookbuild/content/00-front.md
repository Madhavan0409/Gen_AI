# How to Use This Book

This book is not a summary of a folder. It is a **reconstruction of the mental model** behind that folder: every notebook in `gen-ai-work-master` is treated as evidence of a concept, and each concept is explained four ways — *what it is, why it exists, how to use it, and what breaks without it*.

The source repository is a learning trail, not a polished library. It contains experiments, duplicate notebooks, leftover cells, and a few genuine bugs. That is useful. Real GenAI work looks like that. Where the repo does something subtly wrong, this book says so and shows the fix, because **debugging a broken RAG pipeline teaches more than copying a working one**.

## Who this is for

You can read Python and run a notebook. You may have called an LLM API once. You want to understand the whole stack — from cleaning a text file to serving a tool over MCP — well enough to build and defend it.

No maths beyond dot products is assumed. Every formula is introduced with a concrete numeric example.

## The four questions every chapter answers

| Question | Where you will find it |
|---|---|
| **What is it?** | The opening definition and mental model |
| **Why does it exist?** | "The problem it solves" — the failure mode without it |
| **How do I use it?** | Working code, usually the repo's own, cleaned up |
| **What happens if I skip it?** | "Without it" sections and real failure examples |

## Conventions used

> **Rule of thumb**
> Boxed passages like this are heuristics you can apply immediately. They are opinions earned from the failure modes shown in the repo.

Code blocks are Python unless labelled otherwise. Paths such as `RAG/rag_architecture.ipynb` refer to files in the source repository. Outputs are shown as comments or separate `text` blocks.

> **Safety note**
> The source notebooks contain hardcoded API keys. They are **not reproduced in this book** and must be treated as compromised: revoke and rotate any key that ever appeared in a notebook, then load secrets from environment variables or a secret manager.

## Repository map: what teaches what

| Folder / file | What it demonstrates | Chapter |
|---|---|---|
| `python_.ipynb` | OOP, iterators, generators, decorators | 2 |
| `GEMINI_LLM/llm.ipynb` | First LLM call, model IDs, `invoke`, `content` | 3 |
| `LLM/huggingface.ipynb` | Raw HTTP chat-completions API | 3 |
| `Text_normalization/**` | Lowercasing, punctuation, emoji, contractions, spelling, NLTK, spaCy | 4, 5 |
| `chunking/**`, `Text_Normalization_Chunking/**` | Fixed-size and recursive chunking | 6 |
| `Embeddings/Embedding_models/ST.ipynb` | SentenceTransformer embeddings | 7 |
| `Embeddings/Faiss_db/vector_db.ipynb` | FAISS index, normalisation, top-k search | 8 |
| `Embeddings/mini_project.ipynb` | Sparse vectors + k-NN classifier baseline | 7 |
| `RAG/rag_architecture.ipynb` | End-to-end RAG from scratch | 10 |
| `RAG/rag_architecture 2.ipynb` | LangChain FAISS wrapper version | 9, 10 |
| `Retrieval_Testing/scores.ipynb` | Recall@k, Precision@k, MRR | 11 |
| `LCEL/**` | Prompt templates, chains, parallel chains, composition | 13 |
| `Pydantic/pydantic_.ipynb` | Structured output, validation, batching | 14 |
| `Memory/memory.ipynb`, `Chatgpt_terminal/*.py` | Conversation memory, session IDs, CLI | 15 |
| `Agents/agent.ipynb` | Tools and `create_agent` | 16, 17 |
| `Ollama/test.ipynb` | Local LLM + LangGraph state machine | 18, 19 |
| `RAG_MCP/readme.md` | MCP server/client, stdio transport | 20 |
| `Final_Project/money_mentor_final_project.ipynb` | Capstone combining everything | 21 |

## Recommended reading paths

**If you want to build a RAG product:** Chapters 4 → 6 → 7 → 8 → 10 → 11 → 12 → 14 → 22.

**If you want to build agents:** Chapters 2 → 3 → 13 → 14 → 16 → 17 → 18 → 20.

**If you are preparing for interviews:** Chapters 1, 7, 8, 10, 11, 13, 17, 18, plus the glossary and cheat sheets.

## The concept dependency graph

```text
Python (2)
   |
LLM API (3) ──────────────┐
   |                      |
Text cleaning (4,5)       |
   |                      |
Chunking (6)              |
   |                      |
Embeddings (7)            |
   |                      |
Vector search (8,9)       |
   |                      |
RAG (10,11,12) ───────────┤
   |                      |
LCEL (13) ── Pydantic (14)┘
   |
Memory (15) ── Tools (16) ── Agents (17) ── LangGraph (18)
   |
Local models (19) ── MCP (20) ── Capstone (21) ── Production (22)
```

Read left to right and top to bottom. Nothing later depends on a concept you have not met.
