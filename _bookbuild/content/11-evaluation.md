# Chapter 11 — Retrieval Evaluation: Proving It Works

Part IV · RAG — source: `Retrieval_Testing/scores.ipynb`, `Retrieval_Testing/rag_architecture 2 copy.ipynb`
{: .chapter-meta }

> **The one-paragraph version**
> Retrieval evaluation answers one question: **did the search return the documents that actually contain the answer?** You need a small labelled set, four metrics (Recall@k, Precision@k, Reciprocal Rank, MRR), and the discipline to change one variable at a time. Without this, every RAG decision is a vibe.

## 11.1 Why "it looks good" is not evaluation

A demo answers three questions correctly and feels ready. In production it fails on the fourth because:

- The corpus grew and the old chunking no longer works.
- A query uses different vocabulary from the document.
- The model changed and the prompt no longer lands.

You cannot detect any of these by trying a few prompts. You need a **repeatable measurement** over a fixed query set.

## 11.2 Ground truth

Ground truth maps each query to the document IDs that genuinely answer it.

```python
ground_truth = {
    "What is Python?": ["doc_0"],
    "Explain machine learning": ["doc_1", "doc_3"],
    "How does FAISS work?": ["doc_2", "doc_8"],
    "What is a RAG system?": ["doc_5", "doc_2", "doc_7"],
    "Tell me about NLP": ["doc_4", "doc_6"],
}
```

How to build it honestly:

1. **Sample real queries** from logs, support tickets, or user interviews — not invented ones.
2. **Label per chunk**, not per document, if retrieval works at chunk level.
3. **Include hard cases**: multi-hop, negations, exact IDs, questions with no answer.
4. **Include unanswerable queries** to test the refusal path.
5. **Get a second annotator** on a subset and measure agreement.
6. **Version it.** Ground truth changes when the corpus changes.

Twenty well-chosen queries beat two hundred random ones. Start small and grow where you see failures.

## 11.3 The four metrics

Let `retrieved` be the ranked list returned by search and `relevant` the labelled set.

### Recall@k

> Of all the relevant documents, how many did we find in the top k?

```python
def recall_at_k(retrieved, relevant, k):
    hits = set(retrieved[:k]) & set(relevant)
    return len(hits) / len(relevant) if relevant else 0.0
```

This is the metric that matters most for RAG. If the answer is not retrieved, no prompt can save you.

### Precision@k

> Of the k results we returned, how many were relevant?

```python
def precision_at_k(retrieved, relevant, k):
    hits = set(retrieved[:k]) & set(relevant)
    return len(hits) / k
```

Precision matters for cost and noise: irrelevant chunks consume context and distract the model.

### Reciprocal Rank (RR)

> How high did the *first* relevant result appear? `1 / rank`.

```python
def reciprocal_rank(retrieved, relevant):
    relevant = set(relevant)
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0
```

### Mean Reciprocal Rank (MRR)

> The average RR across queries.

```python
def mean_reciprocal_rank(rr_scores):
    return sum(rr_scores) / len(rr_scores) if rr_scores else 0.0
```

MRR is the right headline metric when the user reads the **first** result and stops, as in a Q&A assistant.

## 11.4 A worked example

From the repo's notebook:

```python
retrieved = ["c1", "c3", "c10"]
relevant  = ["c1", "c5", "c8"]
```

```text
Recall@3    = |{c1}| / |{c1,c5,c8}| = 1/3 = 0.33
Precision@3 = |{c1}| / 3            = 1/3 = 0.33
RR          = 1/1                   = 1.00   (c1 is first)
```

A second case:

```python
retrieved = ["c3", "c11", "c81"]
relevant  = ["c5", "c1", "c8"]
# Recall@3 = 0.0, Precision@3 = 0.0, RR = 0.0
```

Across both queries: `MRR = (1.0 + 0.0) / 2 = 0.5`.

Notice how different the stories are. The first query found something relevant immediately but missed two of three. The second found nothing. A single "accuracy" number would hide both facts.

## 11.5 What the metrics miss

| Blind spot | Consequence |
|---|---|
| Relevance is binary | A chunk that partially answers counts the same as a perfect one |
| No notion of order beyond first hit | nDCG handles graded relevance; RR does not |
| No answer quality | All relevant chunks retrieved, model still answers badly |
| No diversity | Five near-duplicate chunks all count as hits |
| No refusal testing | Unanswerable queries are invisible |

Add:

- **nDCG@k** when relevance is graded (0/1/2).
- **Context precision/recall** for the assembled prompt, not just the search results.
- **Faithfulness** — is every claim in the answer supported by the context?
- **Answer relevance** — does the answer address the question?
- **Refusal accuracy** — does it say "I don't know" when the corpus lacks the answer?

## 11.6 Evaluating generation

Retrieval metrics are cheap and deterministic. Generation metrics need either human labels or a judge model.

**Human rubric** (10–20 examples is enough to start):

| Score | Criterion |
|---|---|
| 2 | Correct, grounded, cites sources, concise |
| 1 | Partially correct or missing citation |
| 0 | Wrong, hallucinated, or ungrounded |

**LLM-as-judge** is useful at scale but must be calibrated:

- Give the judge the question, the context, and the answer.
- Ask a narrow binary question: "Is every factual claim supported by the context?"
- Randomise order and hide model identity.
- Compare judge scores to human scores on 30 examples before trusting it.
- Judge models are biased toward verbose answers and toward the first option shown.

> **Rule of thumb**
> Use retrieval metrics for fast iteration, human labels for direction, and an LLM judge only for regression monitoring — never as the sole evidence that quality improved.

## 11.7 The tuning loop

Change **one** variable per run:

```text
baseline: chunk 200/40, k=3, MiniLM
run 1:    chunk 400/80   -> Recall@3 0.55 -> 0.62
run 2:    chunk 400/80, k=5 -> Recall@5 0.71
run 3:    add hybrid BM25 -> Recall@5 0.78
run 4:    add reranker     -> MRR 0.51 -> 0.74
```

Record:

- corpus version and document count
- normalization version
- embedding model + revision
- chunk size/overlap
- k
- index type
- the metric table

If you cannot reproduce a run, it did not happen.

## 11.8 Offline vs online

| | Offline | Online |
|---|---|---|
| Data | Labelled set | Real traffic |
| Metrics | Recall, MRR, nDCG | CTR, thumbs, escalation rate, time-to-answer |
| Speed | Minutes | Days |
| Risk | None | User-facing |

Offline evaluation catches regressions before deploy. Online evaluation catches the gap between your labels and what users actually want. You need both, but start offline.

## 11.9 Reading the repo's notebook

`Retrieval_Testing/scores.ipynb` builds a ten-document corpus, labels five queries, retrieves top-3, and prints per-query and aggregate metrics. It is a complete, minimal evaluation harness — copy its structure into every RAG project.

One weakness: ten documents is too small to distinguish chunking strategies. Recall@3 on ten documents is noisy; a single mislabel moves the number by 20 points. Use at least 50 documents and 20 queries before drawing conclusions.

## 11.10 What happens without evaluation

- You "improve" the prompt when the real problem is retrieval.
- You switch embedding models and cannot say whether it helped.
- You ship a chunk-size change that breaks a use case nobody tested.
- You cannot answer "is this better than last week?" except with anecdotes.
- You optimise for the three demo questions you remember.

## 11.11 Check yourself

1. Compute Recall@3, Precision@3, and RR for `retrieved=[a,b,c]`, `relevant=[c,d]`.
2. Why can Recall@k be high while the final answer is still bad?
3. What is the minimum viable evaluation set for a new RAG project, and how would you build it in a day?
4. Why must ground truth be versioned when the corpus changes?
