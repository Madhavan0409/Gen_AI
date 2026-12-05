# Chapter 10 — RAG End to End

Part IV · RAG — source: `RAG/rag_architecture.ipynb`, `RAG/rag_architecture 2.ipynb`, `RAG_MCP/readme.md`
{: .chapter-meta }

> **The one-paragraph version**
> Retrieval-Augmented Generation means: search your documents first, put the matching text into the prompt, then let the LLM answer from it. It is an open-book exam. The model supplies language and reasoning; your index supplies facts. RAG exists because models do not know your private data, cannot be trusted to recall facts exactly, and cannot be retrained every time a document changes.

## 10.1 The problem it solves

An LLM asked about your internal policy will do one of three things:

1. Say it does not know (best case).
2. Answer from general knowledge, which may be wrong for your organisation.
3. Invent a plausible policy (worst case, and very common).

RAG replaces "recall from weights" with "read from the provided context". The model's job narrows to comprehension and composition — tasks it is good at.

```text
Without RAG:  question -> LLM -> maybe right, maybe hallucinated
With RAG:     question -> retrieve -> [question + evidence] -> LLM -> grounded answer
```

## 10.2 Index time vs query time

Most RAG bugs are index-time bugs that surface at query time. Separate the two phases explicitly.

### Index time (offline, once per corpus change)

```text
load documents
  -> normalize text          (Chapter 4)
  -> chunk                   (Chapter 6)
  -> embed                   (Chapter 7)
  -> store vectors + text + metadata   (Chapter 8/9)
```

### Query time (online, every request)

```text
user question
  -> normalize the same way
  -> embed the query with the same model
  -> search top-k
  -> assemble context (dedupe, order, budget)
  -> prompt the LLM with instructions + context + question
  -> return answer + citations
```

If these two pipelines disagree on any step — especially normalization or embedding model — retrieval quality collapses without an error message.

## 10.3 The repo pipeline, step by step

`RAG/rag_architecture.ipynb` is the clearest artifact in the repository. Here is what it does, in order, with the important corrections.

### Step 1 — Load

```python
data = open("data.txt").read()
```

Fine for a toy file. For real documents, use a loader that preserves metadata:

```python
from langchain_community.document_loaders import PyPDFLoader

pages = PyPDFLoader("handbook.pdf").load()   # one Document per page
```

### Step 2 — Normalize

```python
data = data.lower()
data = re.sub(r"\s{2,}", " ", data)          # FIXED: collapse, keep one space
data = re.sub(r"\d+\.", "", data)
data = contractions.fix(data)
data = re.sub(r"[^0-9a-zA-Z\s]", "", data)
```

Then spaCy lemmatization:

```python
nlp = spacy.load("en_core_web_sm")
tokens = nlp(data)
data = " ".join(t.lemma_ for t in tokens if not t.is_stop)
```

Two cautions:

- The original notebook uses `re.sub(r'\s{2,}', '', data)`, which deletes spaces and merges words. Always assert the output.
- Stopword removal and lemmatization are optional. Measure their effect (Chapter 11) rather than assuming they help.

### Step 3 — Chunk

```python
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=40)
chunks = splitter.create_documents([data])
for i, c in enumerate(chunks):
    c.metadata = {"source": "data.txt", "chunk_id": i}
```

### Step 4 — Embed and store

```python
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectordb = FAISS.from_documents(chunks, emb)
```

### Step 5 — Retrieve

```python
def r_search(query: str, k: int = 3) -> str:
    docs = vectordb.similarity_search(query, k=k)
    return "\n\n".join(d.page_content for d in docs)
```

### Step 6 — Generate

```python
prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".
Do not use outside knowledge.

Context:
{context}

Question: {question}
"""
answer = llm.invoke(prompt).content
```

The grounding instruction is the most important line in the whole notebook. It converts a chat model into a reader.

## 10.4 The grounding prompt, properly

A production prompt separates five things:

```text
ROLE      You are a support assistant for Acme.
TASK      Answer the user's question.
EVIDENCE  <context>...</context>
RULES     Use only the evidence. If it is insufficient, say you don't know.
          Cite the source markers like [1], [2].
OUTPUT    A short paragraph, then a bullet list of sources.
```

Why each part matters:

- **Role** narrows style and scope.
- **Evidence markers** let the model cite and let you verify.
- **"Only the evidence"** reduces hallucination but does not eliminate it.
- **Explicit refusal** gives the model a legitimate escape hatch; without it, models tend to guess.
- **Output shape** makes parsing and display predictable.

Test the refusal path deliberately:

```python
ask("What is the capital of France?")   # data.txt has no France
# -> "I don't know."
```

The repo's MCP README documents exactly this test, and it passes. That is a good sign: the pipeline is grounded, not just fluent.

## 10.5 Context assembly: the unglamorous 80%

Retrieval returns chunks. Pasting them in raw order is a mistake.

```python
def assemble(docs, max_chars=6000):
    seen, parts, used = set(), [], 0
    for d in docs:
        key = d.page_content.strip()[:120]
        if key in seen:
            continue
        if used + len(d.page_content) > max_chars:
            break
        seen.add(key)
        parts.append(f"[{len(parts)+1}] {d.page_content}")
        used += len(d.page_content)
    return "\n\n".join(parts)
```

Rules:

1. **Deduplicate** — overlap and near-duplicate chunks waste tokens.
2. **Budget** — cap characters or tokens; do not rely on the model to truncate gracefully.
3. **Order** — put the strongest evidence first and the question last; models attend to both ends.
4. **Label** — number sources so the answer can cite them.
5. **Preserve metadata** — you will need it for citations and debugging.

## 10.6 A failure taxonomy

When a RAG answer is wrong, classify before fixing:

| Failure | Symptom | Fix |
|---|---|---|
| **Retrieval miss** | The right chunk is not in the top-k | Better chunking, hybrid search, query rewriting |
| **Context miss** | Right chunk retrieved but truncated out of the prompt | Raise budget, rerank, reduce k |
| **Generation ignore** | Right chunk present, model answered from memory | Stronger grounding prompt, lower temperature |
| **Hallucinated detail** | Answer plausible, not in any chunk | Citation requirement, refusal instruction, verification |
| **Stale index** | Document changed, answer did not | Re-index pipeline, versioning |
| **Query mismatch** | User vocabulary differs from corpus | Query expansion, synonyms, hybrid |

> **Rule of thumb**
> Log the retrieved chunk IDs with every answer. Without them you cannot tell retrieval failure from generation failure, and you will "fix" the prompt forever.

## 10.7 RAG vs long context vs fine-tuning

| Approach | Cost | Freshness | Traceability | Best for |
|---|---|---|---|---|
| Long context (paste everything) | Very high per call | Instant | Good | Small, static corpora |
| RAG | Low per call, index cost | Instant | Excellent | Large, changing corpora |
| Fine-tuning | Training cost | Retrain | None | Style, format, narrow tasks |
| Hybrid | Moderate | Instant | Good | Most production systems |

A 200k-token context window does not replace RAG. It replaces *some* retrieval for a single document, at 50–100× the input cost per query, with worse attention over the middle of the context.

## 10.8 Beyond naive RAG

The repo implements **naive RAG**: one query, one retrieval, one generation. Production systems add:

- **Hybrid retrieval** — BM25 + dense, merged with Reciprocal Rank Fusion. Recovers exact IDs and names that embeddings miss.
- **Reranking** — a cross-encoder scores the top 20–50 candidates; keep 3–5. Big quality gain, modest latency.
- **Multi-query** — generate 3 paraphrases, retrieve for each, merge. Helps with vocabulary mismatch.
- **Parent-child** — retrieve small chunks, expand to the parent section before prompting.
- **Query routing** — decide whether to retrieve at all; chit-chat does not need a search.
- **Agentic RAG** — let the model decide when and what to search, and iterate (Chapter 17).
- **Self-check** — verify that the answer is supported by the retrieved context before returning it.

Add these one at a time, measuring each. Complexity without evaluation is just more ways to fail.

## 10.9 What happens without RAG (or with bad RAG)

- The model answers policy questions from general knowledge and is confidently wrong.
- You paste whole documents and pay 20× more per query for worse answers.
- You build an index that is never refreshed, and the assistant cites last quarter's prices.
- You cannot cite sources, so nobody trusts the output.
- You tune the prompt for weeks because you never logged retrieval results.

## 10.10 Check yourself

1. Name the index-time and query-time steps that must match, and what happens if one does not.
2. Why is "If the answer is not in the context, say I don't know" not sufficient on its own?
3. You have a wrong answer and the correct chunk *was* retrieved. Which failure class is it, and what do you change?
4. When is long-context prompting a legitimate alternative to RAG?
