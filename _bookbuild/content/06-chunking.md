# Chapter 6 — Chunking: Making Documents Retrievable

Part II · Preparing Text — source: `chunking/**`, `Text_Normalization_Chunking/clean.ipynb`, `RAG/*`
{: .chapter-meta }

> **The one-paragraph version**
> A chunk is the unit of retrieval. You cannot embed a 300-page manual, and even if you could, one vector cannot represent 300 pages of distinct ideas. Chunking cuts a document into pieces small enough to embed precisely and large enough to answer a question. **Chunk size is the single highest-leverage hyperparameter in a RAG system** — more important than the model you choose for generation.

## 6.1 Why chunk at all

Four constraints force it:

1. **Embedding quality** — one vector averages everything in its input. A 10,000-word chunk produces a blurry average that matches nothing specifically.
2. **Context window** — you can only paste so many retrieved characters into the prompt.
3. **Cost** — every retrieved chunk is input tokens you pay for on every request.
4. **Precision** — small chunks let you retrieve exactly the paragraph that answers the question, rather than a whole chapter that merely mentions it.

The goal is a **self-contained, topically coherent unit**: a paragraph, a section, a function, a FAQ entry. Not a fixed number of characters for its own sake.

## 6.2 Fixed-size chunking, by hand

The repo implements it explicitly:

```python
with open("data.txt") as file:
    data = file.read()

chunks = []
fixed_size = 20
overlap = 4

for index in range(0, len(data), fixed_size - overlap):
    chunk = data[index:index + fixed_size]
    chunks.append(chunk)

print(chunks)
```

The arithmetic matters:

```text
stride = fixed_size - overlap = 20 - 4 = 16
starts: 0, 16, 32, 48, ...
chunk 0: data[0:20]
chunk 1: data[16:36]   <- 4 chars overlap with chunk 0
```

Properties:

- **Simple and predictable.**
- **Cuts mid-word**: `"mach" | "ine learning"`. Retrieval suffers because neither half contains the full term.
- **Overlap is the only defence** against boundary loss.
- The final chunk may be shorter than `fixed_size`; filter empties.

If you must use fixed-size chunking, snap boundaries to whitespace:

```python
def fixed_chunks(text: str, size: int, overlap: int):
    step = size - overlap
    for start in range(0, len(text), step):
        piece = text[start:start + size]
        if piece.strip():
            yield piece
```

Better yet, use a splitter that respects separators.

## 6.3 Recursive character chunking

This is the workhorse used throughout the repo:

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=40,
    separators=["\n\n", "\n", " ", ""],
)

texts = splitter.split_text(data)            # list[str]
docs  = splitter.create_documents([data])    # list[Document] with metadata
```

How it works:

1. Try to split on `"\n\n"` (paragraphs). If a piece fits, keep it.
2. If a piece is still too large, split it on `"\n"`.
3. Then on `" "`.
4. Finally on `""` (character level) for pathological input.

So it prefers the largest semantic boundary that keeps chunks under the limit. It never intentionally cuts a word unless a single word exceeds `chunk_size`.

`chunk_size` is measured in **characters** by default (`length_function=len`). That is not tokens. For English, 200 characters is roughly 50 tokens; for code or JSON it can be far more.

> **Rule of thumb**
> Think in tokens, configure in characters, and verify with a tokenizer. A "500-token chunk" is about 2,000 characters of prose, not 500.

## 6.4 Overlap: what it buys and what it costs

```python
RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
```

With size 100 and overlap 20, consecutive chunks share 20 characters (20% overlap).

| Overlap | Effect |
|---|---|
| `0` | Boundaries can cut an answer in half; cheapest index |
| `10–20%` | Good default; preserves cross-boundary context |
| `> 50%` | Heavy duplication; index bloat; near-duplicate results crowd out diversity |

Overlap is insurance, not a substitute for good boundaries. If your chunks split sentences, increase `chunk_size` or improve separators before raising overlap.

The repo uses 100/20, 200/40, and 300/50 in different notebooks. All are reasonable starting points; none is validated. That is the gap Chapter 11 fills.

## 6.5 Choosing a size

There is no universal answer, but there are useful regimes:

| Size (chars) | ~Tokens | Good for | Risks |
|---|---|---|---|
| 200–400 | 50–100 | FAQ, definitions, precise lookup | Fragmented answers, pronoun references broken |
| 500–1,000 | 125–250 | General prose, docs, policies | Some dilution |
| 1,000–2,000 | 250–500 | Narrative, legal clauses, code files | Multiple topics per chunk |
| 4,000+ | 1,000+ | Summarisation, "stuff the section" | Retrieval precision collapses |

Selection procedure:

1. Build three indexes at different sizes.
2. Use a labelled query set (even 20 questions).
3. Measure Recall@k and answer correctness (Chapter 11).
4. Pick the smallest size that preserves recall.

> **Rule of thumb**
> Start at 800–1,200 characters with 10–15% overlap for prose. Measure before tuning further.

## 6.6 Structure-aware chunking

Characters are a proxy. Structure is the real signal:

- **Markdown**: split on `##` headings, keep the heading in each chunk's text or metadata.
- **HTML**: split on block elements, strip navigation.
- **PDF**: use page numbers and headings; never split a table across chunks if avoidable.
- **Code**: split by function or class, not by line count.
- **Chat logs**: split by conversation, then by turn window.

```python
def chunk_markdown(text: str, max_chars: int = 1200):
    sections = re.split(r"(?m)^(#{1,3} .*)$", text)
    # sections alternate [preamble, heading, body, heading, body, ...]
    ...
```

The payoff: every chunk is a coherent unit and carries its own context ("Pricing > Enterprise > Refunds"), which improves both retrieval and generation.

## 6.7 Metadata: the part everyone forgets

A chunk is not just text. It needs provenance:

```python
from langchain_core.documents import Document

doc = Document(
    page_content=chunk_text,
    metadata={
        "source": "handbook.pdf",
        "page": 12,
        "section": "Refunds",
        "chunk_id": "handbook-p12-c03",
        "normalization": "v3",
        "created_at": "2026-11-24",
    },
)
```

Why it matters:

- **Citations**: show the user where the answer came from.
- **Filtering**: restrict retrieval to a product, tenant, or date range.
- **Debugging**: reproduce exactly which chunk produced a bad answer.
- **Re-indexing**: delete and rebuild only the affected document.

The repo sets metadata on exactly one chunk:

```python
chunks[0].metadata = {"file_name": "data.txt"}   # only the first one!
```

That is a bug in intent. Use a loop or a loader that attaches metadata to every document:

```python
for i, chunk in enumerate(chunks):
    chunk.metadata.update({"file_name": "data.txt", "chunk_id": i})
```

## 6.8 Deduplication: careful what you throw away

The repo does this in one notebook:

```python
chunks = list(set(splitter.split_text(data)))
```

It removes duplicate chunks, which is sometimes desirable — but:

- `set` **destroys order**, so chunk IDs no longer correspond to document position.
- If the input was `Document` objects, they are unhashable and this raises `TypeError`.
- Near-duplicates (differing by one space) survive anyway.

If you need deduplication, do it deliberately and keep the first occurrence:

```python
seen, unique = set(), []
for chunk in chunks:
    key = chunk.strip()
    if key not in seen:
        seen.add(key)
        unique.append(chunk)
```

## 6.9 Chunking code and tables

Code and tables break character-based assumptions:

- A function split mid-body is useless; split on `def`/`class` boundaries.
- A table split mid-row corrupts meaning; keep the header with each slice.
- JSON should be split by object, not by byte offset.

For code, `RecursiveCharacterTextSplitter.from_language(Language.PYTHON, ...)` uses language-aware separators. For tables, convert rows to text records (`"Product: X | Price: Y"`) before chunking.

## 6.10 Measuring chunk quality

Before trusting an index, run these checks:

```python
lengths = [len(c) for c in texts]
print("count", len(lengths))
print("min/median/max", min(lengths), sorted(lengths)[len(lengths)//2], max(lengths))
print("empty", sum(1 for c in texts if not c.strip()))
print("no_letters", sum(1 for c in texts if not re.search(r"[A-Za-z]", c)))
```

And eyeball ten random chunks. If they start mid-sentence or contain three unrelated topics, the splitter is wrong for this corpus.

## 6.11 What happens without deliberate chunking

| Mistake | Consequence |
|---|---|
| One giant chunk per document | Retrieval returns whole documents; prompt overflows; cost explodes |
| Fixed size with no overlap | Answers split across boundaries; recall drops |
| Chunks too small | Pronouns lose referents; "it", "they", "the above" become meaningless |
| Chunks too large | Multiple topics per vector; semantic similarity becomes noise |
| No metadata | No citations, no filtering, impossible debugging |
| Dedup with `set` | Lost order and provenance; non-reproducible results |
| Different cleaning for docs and queries | Silent mismatch; retrieval quality collapses |

## 6.12 Check yourself

1. With `chunk_size=100` and `chunk_overlap=20`, what is the stride, and how many chunks for a 1,000-character document (ignoring the tail)?
2. Why is `chunk_size` in characters a trap when budgeting a context window?
3. When is a 200-character chunk better than a 1,000-character chunk?
4. What metadata would you need to cite a specific paragraph in a PDF?
