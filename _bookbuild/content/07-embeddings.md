# Chapter 7 — Embeddings: Meaning as Numbers

Part III · Embeddings & Retrieval — source: `Embeddings/Embedding_models/ST.ipynb`, `Embeddings/mini_project.ipynb`
{: .chapter-meta }

> **The one-paragraph version**
> An embedding maps text to a fixed-length vector such that texts with similar meaning land close together. That is the whole idea. Everything else — cosine similarity, FAISS, vector databases, RAG — is engineering built on top of this one property. The model that produces the vectors is called an **embedding model**, and it is different from the LLM that generates answers.

## 7.1 The problem: keyword search cannot see meaning

Ask a keyword index for `"how do I reset my password"` and it will miss a document titled `"Account recovery steps"` — zero shared words, identical intent.

Embeddings solve this by representing intent geometrically:

```text
"reset my password"      -> [ 0.12, -0.08,  0.33, ... ]   (384 numbers)
"account recovery steps" -> [ 0.11, -0.07,  0.31, ... ]   close
"weather in Chennai"     -> [-0.40,  0.25, -0.02, ... ]   far
```

Similar meaning becomes similar direction. Retrieval becomes nearest-neighbour search.

## 7.2 The model used throughout the repo

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
vectors = model.encode(["hello world", "hi there"])
print(vectors.shape)     # (2, 384)
```

`all-MiniLM-L6-v2` is a small, fast, English sentence-transformer:

| Property | Value |
|---|---|
| Dimensions | 384 |
| Parameters | ~22 million |
| Max input | 256 word pieces |
| Training | ~1 billion sentence pairs |
| Speed | Thousands of sentences/second on CPU |
| Licence | Apache 2.0 |

It is an excellent default for prototypes and a reasonable production choice for English semantic search. It is **not** multilingual, and anything beyond 256 tokens is silently truncated.

> **Rule of thumb**
> The embedding model's max sequence length is a hard ceiling. If your chunks are longer than it can read, the tail is thrown away before it ever reaches the vector. Chunk to the model, not to the context window.

For a 384-dimension MiniLM, 256 word pieces is roughly 180–220 words, or about 1,000–1,400 characters of English. A 2,000-character chunk loses the end silently.

## 7.3 Encoding: shapes and dtypes

```python
texts = ["first sentence", "second sentence"]
V = model.encode(texts)
print(V.shape)        # (2, 384)
print(V.dtype)        # float32

single = model.encode("first sentence")
print(single.shape)   # (384,)  <- 1-D, not (1, 384)
```

The 1-D vs 2-D distinction causes real bugs. FAISS expects a 2-D array:

```python
query = model.encode("first sentence").reshape(1, -1)   # (1, 384)
```

or pass a list:

```python
query = model.encode(["first sentence"])                # (1, 384)
```

The repo does exactly this:

```python
query_embeddings = embedding_model.encode(Query).astype("float32")
query_embeddings = query_embeddings.reshape(1, -1)
```

`astype("float32")` matters because FAISS does not accept `float64`.

## 7.4 Similarity: dot product, cosine, Euclidean

For vectors **a** and **b**:

```text
dot product       a · b           = Σ aᵢbᵢ
cosine similarity (a · b) / (‖a‖ ‖b‖)
Euclidean distance ‖a − b‖₂
```

If both vectors are normalized to length 1 (`‖a‖ = ‖b‖ = 1`), then:

```text
a · b = cosine similarity
```

That is why the repo normalizes before using an inner-product index:

```python
import faiss
faiss.normalize_L2(embeddings)      # scale every row to unit length
```

Cosine similarity ranges from `-1` (opposite) through `0` (unrelated) to `1` (identical direction). In practice, sentence-transformer similarities for related text typically land in `0.3–0.9`; the absolute values matter less than the ranking within one corpus.

| Metric | Range | Better when |
|---|---|---|
| Inner product | unbounded | Vectors normalized; equivalent to cosine |
| Cosine | −1 to 1 | Standard for text |
| L2 distance | 0 to ∞ | Lower is better; fine when normalized |

> **Rule of thumb**
> Pick one metric, normalize consistently, and use the same embedding model at index time and query time. Mixing models produces meaningless distances and is the most common "my RAG is broken" cause.

## 7.5 Dense vs sparse: two kinds of vectors

The repo contains both, and the contrast is instructive.

**Sparse (lexical)** — `CountVectorizer`:

```python
from sklearn.feature_extraction.text import CountVectorizer

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["v2"]).toarray()
print(X.shape)      # (n_documents, vocabulary_size)
```

Each dimension is a word in the vocabulary; most values are zero. No notion of synonymy: `car` and `automobile` are orthogonal. But exact terms, IDs, and rare names are preserved perfectly.

**Dense (semantic)** — SentenceTransformer:

```python
V = model.encode(texts)     # (n_documents, 384)
```

Every dimension is a learned feature; values are rarely zero. `car` and `automobile` are close. But a rare product code may be poorly represented.

| | Sparse (TF-IDF / counts) | Dense (embeddings) |
|---|---|---|
| Dimensions | Vocabulary (10k–1M+) | 384–3,072 |
| Synonyms | No | Yes |
| Exact IDs / codes | Excellent | Weak |
| Storage | Sparse, compact | Dense, larger |
| Training | None | Pre-trained |
| Best for | Keyword, SKUs, names | Semantic search, Q&A |

**Hybrid retrieval** combines both: dense for meaning, sparse for exact terms, then merges with a score like Reciprocal Rank Fusion. Most serious systems do this (Chapter 12).

## 7.6 A complete, honest baseline

`Embeddings/mini_project.ipynb` classifies SMS messages as spam or ham:

```python
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.neighbors import KNeighborsClassifier

df = pd.read_csv("spam.csv")
X, y = df["v2"], df["v1"]

vectorizer = CountVectorizer()
X_vec = vectorizer.fit_transform(X).toarray()

model = KNeighborsClassifier()
model.fit(X_vec, y)

new = vectorizer.transform([df["v2"][0]]).toarray()
print(model.predict(new))
```

This is a **vector representation plus nearest-neighbour lookup** — the same skeleton as RAG, minus the LLM. Understanding it makes RAG demystified:

| RAG component | This baseline |
|---|---|
| Embedding model | `CountVectorizer` |
| Vector store | In-memory NumPy matrix |
| Retrieval | k-NN |
| Generation | The classifier's label |

It also sets a baseline you should beat. If a 20-line TF-IDF + logistic regression reaches 97% on your classification task, an LLM may not be worth 100× the cost.

## 7.7 Choosing an embedding model

| Need | Candidate |
|---|---|
| English, fast, cheap | `all-MiniLM-L6-v2` (384d) |
| Higher quality English | `all-mpnet-base-v2` (768d) |
| Multilingual | `paraphrase-multilingual-MiniLM-L12-v2` |
| Code | a code-specific embedding model |
| Domain-specific (legal, medical) | fine-tuned or domain model |
| Hosted | provider embedding APIs (dimensions vary) |

Criteria, in order:

1. **Language coverage.** A monolingual model on multilingual data is a silent failure.
2. **Max sequence length** vs your chunk size.
3. **Retrieval quality on *your* data** — measure, do not trust leaderboards.
4. **Latency and cost** at your query volume.
5. **Dimensions** — 384 vs 3,072 changes storage and search cost linearly.

## 7.8 Normalization and storage consistency

Index-time and query-time must match in four ways:

```text
same model        same revision
same preprocessing (or none)
same normalization (L2 or not)
same metric (IP / cosine / L2)
```

Record them with the index:

```python
INDEX_META = {
    "model": "sentence-transformers/all-MiniLM-L6-v2",
    "revision": "main@<commit>",
    "dimensions": 384,
    "normalized": True,
    "metric": "ip",
    "normalization_version": "v3",
}
```

If any of these changes, rebuild the index. There is no partial migration.

## 7.9 What embeddings do *not* do

- They do not understand negation well: `"good"` and `"not good"` can be close.
- They do not preserve exact numbers or identifiers reliably.
- They are biased by training data.
- They cannot explain *why* two texts are similar.
- They do not replace reranking: a cross-encoder is more accurate and much slower.

## 7.10 What happens without this concept

- You treat embeddings as magic and cannot debug why retrieval fails.
- You compare vectors from two different models and get random results.
- You forget normalization and interpret inner-product scores as if they were cosine.
- You embed 3,000-character chunks into a 256-token model and lose half the text.
- You assume semantic search handles exact error codes, and it does not.

## 7.11 Check yourself

1. Why does `a · b` equal cosine similarity when both vectors are unit length?
2. Your corpus is Tamil and English. What breaks with `all-MiniLM-L6-v2`?
3. A chunk is 2,500 characters. What happens before embedding, and how would you detect it?
4. When would `CountVectorizer` beat a dense embedding model?

## 7.12 Lab: see similarity for yourself

```python
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")
sentences = [
    "How do I reset my password?",
    "Account recovery instructions",
    "The weather in Chennai is hot",
    "I forgot my login credentials",
]
emb = model.encode(sentences, convert_to_tensor=True)
print(util.cos_sim(emb, emb).round(decimals=3))
```

Read the matrix. The first, second, and fourth sentences should cluster; the weather sentence should sit apart. If they do not, your model is wrong for the language or domain.
