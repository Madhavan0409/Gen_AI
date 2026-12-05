# Chapter 8 — Vector Search with FAISS

Part III · Embeddings & Retrieval — source: `Embeddings/Faiss_db/vector_db.ipynb`, `RAG/rag_architecture.ipynb`
{: .chapter-meta }

> **The one-paragraph version**
> FAISS is a library for fast nearest-neighbour search over vectors. You give it a matrix of embeddings; it gives you the `k` vectors closest to a query. For a few thousand vectors, a brute-force index is exact and fast enough. For millions, you trade a little recall for a lot of speed using approximate indexes. FAISS is a library, not a database: no server, no persistence by default, no metadata filtering.

## 8.1 The problem: comparing a query to everything

Given 50,000 chunk embeddings, finding the closest one means computing 50,000 dot products per query. That is fine in NumPy for small corpora:

```python
scores = embeddings @ query          # (n,)
best = scores.argsort()[-3:][::-1]
```

FAISS exists because at 10 million vectors, or 1,000 queries per second, you need SIMD, blocking, and approximate indexes. It gives you the same API at every scale.

## 8.2 Building an index

The repo's canonical sequence:

```python
import faiss
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

data = open("data.txt").read()
chunks = RecursiveCharacterTextSplitter(
    chunk_size=200, chunk_overlap=40
).split_text(data)

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
embeddings = model.encode(chunks).astype("float32")   # (n, 384)

faiss.normalize_L2(embeddings)
dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)   # IP = inner product
index.add(embeddings)
print(index.ntotal)                    # number of vectors stored
```

Four invariants:

1. `embeddings` is 2-D and `float32`.
2. `dimension` matches the model (384).
3. Every row is L2-normalized.
4. The **same** normalization is applied to queries.

Break any one and results degrade silently — FAISS will not complain.

## 8.3 Searching

```python
query = "Explain Machine Learning?"
q = model.encode(query).astype("float32").reshape(1, -1)
faiss.normalize_L2(q)

distances, indices = index.search(q, k=3)
print(distances)   # [[0.59, 0.51, 0.49]]
print(indices)     # [[10, 42, 28]]

results = [chunks[i] for i in indices[0]]
```

Two return values, both 2-D arrays with shape `(n_queries, k)`:

| Output | Meaning with `IndexFlatIP` on normalized vectors |
|---|---|
| `distances` | Cosine similarity — **higher is better** |
| `indices` | Row numbers in the matrix you added |

Name them `scores` and `indices` when using IP, because "distance" is misleading. The repo's own comment gets this wrong:

```python
index = faiss.IndexFlatIP(dimension)  # dot product
# index = faiss.IndexFlatIP()          # euclidean distance   <- wrong class in comment
```

`IndexFlatL2` is the Euclidean variant. With `IndexFlatIP`, smaller numbers are **worse**.

## 8.4 Inner product vs L2: choose once

| Index | Score | Better | Normalize? |
|---|---|---|---|
| `IndexFlatIP` | Dot product | Higher | Yes, to get cosine |
| `IndexFlatL2` | Squared L2 | Lower | Optional |

For unit vectors there is a monotonic relationship:

```text
‖a − b‖² = 2 − 2(a · b)
```

so ranking by L2 and by cosine gives the same order. Pick one and document it.

> **Rule of thumb**
> Normalize, use `IndexFlatIP`, call the output `scores`, and add a `score >= threshold` filter. Never compare score numbers across different models or corpora.

## 8.5 How many neighbours (`k`)?

```python
k = 3
```

| k | Effect |
|---|---|
| 1 | Sharpest, brittle; one bad chunk ruins the answer |
| 3–5 | Good default for focused Q&A |
| 10–20 | Better recall; more prompt tokens; more noise |
| 50+ | Usually needs reranking before generation |

Retrieve more than you show. A common pattern: `k=20` from the vector store, rerank with a cross-encoder, keep the top 3–5 for the prompt. The repo retrieves 3 and concatenates them directly — fine for a demo, fragile in production.

## 8.6 Persistence: FAISS does not save itself

```python
faiss.write_index(index, "index.faiss")

# reload
index = faiss.read_index("index.faiss")
```

But the index stores only vectors — **not the text or metadata**. You must persist the chunk list separately and keep the order in sync:

```python
import json, pickle

with open("chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)

with open("meta.json", "w") as f:
    json.dump(INDEX_META, f)
```

If chunk order changes and the index does not, `chunks[i]` returns the wrong text for every query. This is the most common FAISS production bug.

> **Rule of thumb**
> Store a stable `chunk_id` in both the vector payload and the metadata store. Rebuild both together, never one alone.

## 8.7 Flat vs approximate indexes

`IndexFlatIP` is **exact** brute force. It scans every vector: O(n) per query.

| Index | Build | Query | Recall | Use when |
|---|---|---|---|---|
| `IndexFlatIP` | Fast | O(n) | 100% | < ~100k vectors |
| `IndexIVFFlat` | Needs training | O(n/ nlist) | ~95% | 100k–10M |
| `IndexHNSWFlat` | Slower build | ~log n | 95–99% | Low latency, large |
| `IndexIVFPQ` | Needs training | Very fast | 90–95% | Memory-constrained, 10M+ |

IVF partitions vectors into `nlist` cells and searches only `nprobe` of them:

```python
quantizer = faiss.IndexFlatIP(dimension)
index = faiss.IndexIVFFlat(quantizer, dimension, nlist=100, faiss.METRIC_INNER_PRODUCT)
index.train(embeddings)     # required
index.add(embeddings)
index.nprobe = 10           # trade recall for speed
```

Approximate indexes can miss the true nearest neighbour. Measure recall against a flat index before adopting one.

## 8.8 Updates and deletes

`IndexFlat` supports `add` but not efficient removal. Options:

- **Rebuild** for batch changes (simplest, correct).
- `IndexIDMap` to attach your own IDs, then `remove_ids`.
- Use a real vector database if you need frequent updates (Chapter 9).

```python
index = faiss.IndexIDMap(faiss.IndexFlatIP(dimension))
index.add_with_ids(embeddings, np.arange(len(chunks)).astype("int64"))
index.remove_ids(np.array([5, 9], dtype="int64"))
```

## 8.9 The repo's hidden bug

`RAG/rag_architecture 2.ipynb` defines `r_search` like this:

```python
def r_search(query, k=3):
    query_embeddings = embedding_model.encode(query).astype("float32")
    query_embeddings = query_embeddings.reshape(1, -1)
    faiss.normalize_L2(query_embeddings)      # NameError: faiss not imported
    distance, index = index_faiss_db.search(...)   # NameError: undefined
```

`faiss` and `index_faiss_db` are leftovers from the previous notebook. The cell fails with `NameError`. This is what happens when code is copied between notebooks without its setup cells — a strong argument for extracting pipelines into modules with tests.

The LangChain version of the same notebook avoids the issue because `FAISS.from_documents` encapsulates index creation.

## 8.10 Performance intuition

| Vectors | Flat query (CPU) | Notes |
|---|---|---|
| 1,000 | < 1 ms | Anything works |
| 100,000 | ~5–20 ms | Flat still fine |
| 1,000,000 | ~50–200 ms | Consider IVF/HNSW |
| 10,000,000 | seconds | Approximate + sharding |

Numbers vary by hardware and dimension. Measure on your machine; do not tune from a table.

## 8.11 What happens without this concept

- You forget `normalize_L2` and interpret raw dot products as confidence.
- You persist the index but not the chunks, and every citation is wrong.
- You use `IndexFlatL2` and then sort scores descending.
- You scale to a million vectors on a flat index and blame the model for latency.
- You copy a search function without its index setup and get a `NameError` in production.

## 8.12 Check yourself

1. What does `index.search(q, k=3)` return, and which value is better with IP?
2. Why is `‖a − b‖² = 2 − 2(a · b)` useful when choosing a metric?
3. What must be persisted alongside a FAISS index, and why in the same order?
4. When would `IndexIVFFlat` be the wrong choice even at 500k vectors?
