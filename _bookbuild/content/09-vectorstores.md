# Chapter 9 — Vector Stores and the Document Abstraction

Part III · Embeddings & Retrieval — source: `RAG/rag_architecture 2.ipynb`
{: .chapter-meta }

> **The one-paragraph version**
> FAISS is an index. A vector store is an index plus documents, metadata, persistence, and a query interface. LangChain's `Document` object carries text and metadata together, and `FAISS.from_documents` wires embedding, indexing, and retrieval into one call. Use the wrapper for prototypes; move to a real database when you need filtering, updates, or concurrency.

## 9.1 The `Document` object

```python
from langchain_core.documents import Document

doc = Document(
    page_content="Refunds are processed within 5 business days.",
    metadata={"source": "policy.pdf", "page": 4, "section": "Refunds"},
)

print(doc.page_content)
print(doc.metadata["page"])
```

Everything downstream — splitting, embedding, retrieval, prompting — passes `Document` objects so provenance survives the whole pipeline. This is the single biggest practical improvement over raw strings.

The repo's `RecursiveCharacterTextSplitter.create_documents([data])` returns `list[Document]`; `split_text(data)` returns `list[str]`. Choose deliberately:

| Method | Returns | Metadata |
|---|---|---|
| `split_text` | `list[str]` | None — you must attach it |
| `create_documents` | `list[Document]` | Empty dict, ready to fill |

## 9.2 Building a store in one call

```python
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

text = open("data.txt").read()
chunks = RecursiveCharacterTextSplitter(
    chunk_size=200, chunk_overlap=40
).create_documents([text])

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectordb = FAISS.from_documents(documents=chunks, embedding=embeddings)
```

What this does internally:

1. Calls the embedding model on every document's `page_content`.
2. Builds a FAISS index with the right dimension.
3. Keeps a parallel `docstore` mapping index rows to `Document` objects.
4. Returns a store whose `similarity_search` returns Documents, not row numbers.

That is why it avoids the "index and chunks out of sync" bug from Chapter 8 — the coupling is encapsulated.

## 9.3 Searching

```python
results = vectordb.similarity_search("What is Machine Learning?", k=4)

for doc in results:
    print(doc.metadata.get("source"), "->", doc.page_content[:80])
```

**Default `k` is 4.** The repo calls `similarity_search(user_query)` with no `k`, then converts the results to a set of strings — which silently discards metadata and order. If citations matter, keep the Document objects.

With scores:

```python
pairs = vectordb.similarity_search_with_score("What is Machine Learning?", k=4)
for doc, score in pairs:
    print(f"{score:.3f}", doc.page_content[:60])
```

For a FAISS store the score semantics depend on the distance strategy: by default LangChain's FAISS uses L2, so **lower is better**. If you configured `normalize_L2=True` and `distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT`, higher is better. Read the configuration; never assume.

## 9.4 Retriever interface

A retriever is anything with `invoke(query) -> list[Document]`:

```python
retriever = vectordb.as_retriever(search_kwargs={"k": 3})
docs = retriever.invoke("What is Machine Learning?")
```

This is the seam that lets you swap FAISS for a database, a BM25 index, or a custom hybrid retriever without touching the rest of the chain. In LCEL:

```python
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | parser
)
```

## 9.5 Persistence

```python
vectordb.save_local("faiss_index")          # writes index.faiss + index.pkl

vectordb = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True,   # pickle: only for trusted files
)
```

The warning is real: `load_local` unpickles a file. Never load an index from an untrusted source.

Persist the configuration too:

```python
{
  "embedding_model": "all-MiniLM-L6-v2",
  "dimensions": 384,
  "chunk_size": 200,
  "chunk_overlap": 40,
  "normalization_version": "v3",
  "created_at": "..."
}
```

## 9.6 Metadata filtering

FAISS supports filtering at query time:

```python
results = vectordb.similarity_search(
    "refund policy",
    k=4,
    filter={"tenant_id": "acme"},
)
```

The filter is applied during search; whether it is pre- or post-filtering depends on the store. Post-filtering can return fewer than `k` results when many candidates are excluded — a subtle bug in multi-tenant systems.

Metadata filtering is the difference between a demo and a product: per-user documents, per-language corpora, per-version indexes.

## 9.7 When to leave FAISS

| Need | FAISS | Real vector DB |
|---|---|---|
| Local prototype | ✅ | Overkill |
| Persistence with concurrency | Manual | ✅ |
| Metadata filters at scale | Limited | ✅ |
| Frequent updates/deletes | Painful | ✅ |
| Hybrid (dense + keyword) | DIY | ✅ built-in |
| Multi-tenant isolation | DIY | ✅ |
| Managed hosting | ❌ | ✅ |
| Zero ops | ✅ | Depends |

Options:

| Store | Shape | Good for |
|---|---|---|
| **Chroma** | Embedded/server | Local dev, small apps |
| **pgvector** | Postgres extension | You already run Postgres |
| **Qdrant** | Dedicated server | Filtering, hybrid, scale |
| **Weaviate** | Dedicated server | Hybrid + modules |
| **Pinecone** | Managed | Zero-ops production |
| **Milvus** | Distributed | Very large scale |

> **Rule of thumb**
> Start with FAISS or Chroma. Move when a concrete requirement forces you: concurrency, filtering, updates, or >1M vectors. "It might scale" is not a requirement.

## 9.8 A production-shaped query

```python
def retrieve(query: str, k: int = 20, tenant: str = "acme"):
    candidates = vectordb.similarity_search_with_score(
        query, k=k, filter={"tenant_id": tenant}
    )
    # normalize scores, dedupe by chunk_id, then rerank
    seen, unique = set(), []
    for doc, score in candidates:
        cid = doc.metadata.get("chunk_id")
        if cid not in seen:
            seen.add(cid)
            unique.append((doc, score))
    return unique
```

Retrieve wide, deduplicate, rerank, then send a narrow context to the LLM. This is the shape most production RAG converges on.

## 9.9 What happens without this layer

- You hand-roll FAISS and lose the mapping between vectors and text.
- You return strings and cannot cite sources or filter by tenant.
- You accept the default `k=4` and never tune it.
- You assume higher scores are better without checking the distance strategy.
- You keep FAISS in production and spend weeks building filtering and concurrency that a database gives you for free.

## 9.10 Check yourself

1. What does `FAISS.from_documents` do that raw FAISS does not?
2. Why is `similarity_search`'s default `k=4` a poor choice to leave implicit?
3. When does a metadata filter return fewer than `k` results, and why?
4. Name two requirements that justify migrating from FAISS to Qdrant or pgvector.
