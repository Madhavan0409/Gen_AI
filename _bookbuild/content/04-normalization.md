# Chapter 4 — Text Normalization: Turning Messy Text into Usable Text

Part II · Preparing Text — source: `Text_normalization/**`, `Text_Normalization_Chunking/clean.ipynb`, `RAG/rag_architecture.ipynb`
{: .chapter-meta }

> **The one-paragraph version**
> Normalization is the deliberate reduction of variation that carries no meaning. "Deep Learning", "deep learning", "deep-learning", and "DL" should not look like four different concepts to a retrieval system. But every reduction also destroys information, so normalization is a set of **trade-offs**, not a checklist to apply blindly.

## 4.1 The problem: vocabulary explosion

A retrieval system compares representations. If the same idea appears in many surface forms, the index fragments:

```text
"Machine Learning"   "machine learning"   "ML"   "machine-learning"
"don't"              "do not"             "dont"
"I'm"                "I am"               "Im"
"₹1,250"             "Rs 1250"            "1250 rupees"
```

Each variant competes for attention and embedding space. Normalization collapses variants so that similarity reflects meaning rather than typography.

But over-normalize and you destroy the distinctions that matter:

- Removing punctuation turns `3.5` into `35` — a tenfold error.
- Removing stopwords turns `not good` into `good` — a polarity flip.
- Lowercasing turns `US` (United States) into `us` (pronoun).
- Spell-correcting turns `Kubernetes`, `FAISS`, and `LangGraph` into nonsense.

> **Rule of thumb**
> Normalize **documents and queries with the same function**. If you clean the corpus but send raw queries, you create a train/test mismatch inside your own retrieval system.

## 4.2 The pipeline, in order

The repo's notebooks apply these steps in roughly this order. Order matters.

```text
raw text
  -> decode/encode safely (UTF-8)
  -> Unicode normalization (NFKC)
  -> lowercase
  -> expand contractions
  -> handle emoji
  -> remove/collapse whitespace
  -> remove punctuation and special characters
  -> (optional) spell correction
  -> (optional) tokenize
  -> (optional) remove stopwords
  -> (optional) stem or lemmatize
clean text
```

Why this order:

1. **Decode first.** Mojibake cannot be fixed downstream. If you see `â€™` instead of `'`, the file was read with the wrong encoding.
2. **Unicode before regex.** `ﬁ` (ligature) and `Ｆ` (fullwidth) are not matched by `[a-z]` until normalized.
3. **Lowercase before matching.** Otherwise every rule needs case-insensitive flags.
4. **Contractions before punctuation removal.** `don't` → `do not`; if you strip the apostrophe first you get `dont`, and the contraction library no longer recognises it.
5. **Emoji before special-character removal.** `emoji.demojize("🔥")` gives `:fire:`; stripping non-ASCII first deletes the signal entirely.
6. **Whitespace last-ish.** Removing tokens leaves double spaces; collapse after, not before.

## 4.3 Lowercasing

```python
data = data.lower()
```

What it buys: `Deep` and `deep` become one token.

What it costs: case can be meaningful.

| Text | Lowercased | Problem |
|---|---|---|
| `US` | `us` | Country vs pronoun |
| `Python` | `python` | Language vs snake (rarely matters) |
| `iPhone` | `iphone` | Brand styling lost (usually fine) |
| `A/B test` | `a/b test` | Still fine |

For search over prose, lowercase. For code, legal citations, or product SKUs, consider case-preserving normalization plus a case-insensitive index instead.

## 4.4 Whitespace: the repo bug worth understanding

The notebooks contain this line repeatedly:

```python
data = re.sub(r'\s{2,}', '', data)      # BUG: deletes the whitespace
```

`\s{2,}` matches two or more whitespace characters and replaces them with the empty string. The result is words glued together:

```text
"open     file and return a stream"
-> "openfile and return a stream"      # "open" + "file" merged
```

The correct replacement is a single space:

```python
data = re.sub(r'\s{2,}', ' ', data)     # collapse, do not delete
```

Even better, normalize all whitespace including tabs and newlines when you do not need layout:

```python
data = re.sub(r'\s+', ' ', data).strip()
```

This bug is a perfect example of why normalization must be **tested with assertions**, not eyeballed:

```python
assert "open file" in clean("open     file and return a stream")
```

A one-line test would have caught it in the notebook.

> **Rule of thumb**
> Every cleaning step should have an input/output example and an assertion. Normalization silently corrupts data; the only defence is a test.

## 4.5 Punctuation and special characters

Two common approaches:

```python
import string, re

# 1. Remove every ASCII punctuation character
data = data.translate(str.maketrans('', '', string.punctuation))

# 2. Keep only letters, digits, and whitespace
data = re.sub(r'[^0-9a-zA-Z\s]', '', data)
```

The second is the repo's favourite. It is aggressive: it also deletes `-`, `.`, `@`, `/`, `₹`, and all non-ASCII letters (Hindi, Tamil, accented names). For an English ML corpus that is acceptable. For anything multilingual it is destructive.

Better: whitelist what you need.

```python
# Keep letters (any language), digits, spaces, and a few separators
data = re.sub(r'[^\w\s.\-@/]', ' ', data, flags=re.UNICODE)
```

And when removing punctuation, replace with a **space**, not nothing — otherwise `end.Start` becomes `endStart`.

### Numbers and list markers

```python
data = re.sub(r'\b\d+\.\b', '', data)   # removes "1." "2." list markers
```

Careful: this also removes the decimal point in `3.5` if the pattern is written loosely. The repo uses `r'\d+\.'` in one notebook, which turns `3.5` into `5` and `2024.` into an empty string. Anchor it to line starts if the intent is list numbering:

```python
data = re.sub(r'(?m)^\s*\d+\.\s*', '', data)
```

## 4.6 Emoji

Emoji carry sentiment and intent. Two strategies:

```python
import emoji

emoji.replace_emoji("Great job 🔥", replace="")      # "Great job "
emoji.demojize("Great job 🔥")                        # "Great job :fire:"
```

- **Remove** when emoji are noise (formal document search).
- **Demojize** when sentiment matters (`:fire:` is a searchable token, and a classifier can learn from it).

Never let a generic `[^a-zA-Z0-9\s]` rule run before this step; it deletes the emoji and the information with it.

## 4.7 Contractions and abbreviations

```python
import contractions

contractions.fix("I'm not okay")            # "I am not okay"
contractions.fix("I'll try to complete")    # "I will try to complete"
```

Note what it does **not** do: `btw`, `ASAP`, `FYI`, `IMO` are abbreviations, not contractions. The repo's `expandwords_abb.ipynb` illustrates the gap — `contractions.fix("btw ASAP I'll try")` expands `I'll` but leaves `btw` and `ASAP`.

For domain text, add an explicit map:

```python
ABBREVIATIONS = {
    "btw": "by the way",
    "asap": "as soon as possible",
    "fyi": "for your information",
    "imo": "in my opinion",
}

def expand_abbreviations(text: str) -> str:
    words = text.split()
    return " ".join(ABBREVIATIONS.get(w.lower(), w) for w in words)
```

Keep this list **per corpus**. Expanding `ML` to `machine learning` helps a general corpus and destroys a medical corpus where `ML` means millilitre.

## 4.8 Spelling correction: powerful and dangerous

```python
from textblob import TextBlob

TextBlob("I havv corret the wods").correct().string
# "I have correct the words"
```

It works well on casual English and badly on:

- proper nouns (`RaghuNaik` → `Raghunaik`)
- product names (`OnePlus` → `One Plus`)
- technical terms (`LangGraph`, `FAISS`, `Qdrant`)
- code identifiers (`get_user_id`)

> **Rule of thumb**
> Never spell-correct the corpus before indexing. Correct **queries** only if your evaluation shows it helps, and maintain a protected-terms list.

The safer pattern is a domain dictionary plus edit distance, or simply leaving spelling alone and relying on sub-word embeddings, which handle typos reasonably well.

## 4.9 Unicode normalization and encoding

```python
import unicodedata

text = unicodedata.normalize("NFKC", text)
```

NFKC folds compatibility characters: fullwidth `Ａ` → `A`, ligature `ﬁ` → `fi`, superscripts, and some emoji variants. This is essential when text comes from PDFs, Word documents, or the web.

Encoding is a separate issue:

```python
with open(path, "r", encoding="utf-8", errors="replace") as f:
    text = f.read()
```

The repo's `clean.ipynb` explicitly switches to `encoding="utf-8"` after hitting errors — a lesson worth copying. `errors="replace"` prevents a crash but inserts `�`; log how many replacements occurred, because a high count means you are losing data.

## 4.10 The full function

A production-shaped version of the repo's pipeline, with flags:

```python
import re
import unicodedata
import contractions
import emoji

def normalize(
    text: str,
    *,
    lowercase: bool = True,
    expand_contractions: bool = True,
    keep_emoji: bool = False,
    strip_punctuation: bool = True,
    collapse_whitespace: bool = True,
) -> str:
    text = unicodedata.normalize("NFKC", text)

    if lowercase:
        text = text.lower()

    if expand_contractions:
        text = contractions.fix(text)

    if not keep_emoji:
        text = emoji.replace_emoji(text, replace=" ")
    else:
        text = emoji.demojize(text)

    if strip_punctuation:
        # keep letters/digits/space; replace the rest with a space
        text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)

    if collapse_whitespace:
        text = re.sub(r"\s+", " ", text).strip()

    return text
```

Test it:

```python
sample = "  I'm   LOVING this!!! 🔥  Deep-Learning  is  great.  "
print(normalize(sample))
# "i am loving this deep learning is great"
```

## 4.11 The normalization contract

Whatever pipeline you choose, freeze it as a contract:

1. **Same function for corpus and query.** Store the function version alongside the index.
2. **Idempotent.** `normalize(normalize(x)) == normalize(x)`.
3. **Lossy by design, documented.** List what is removed.
4. **Tested.** Assertions for URLs, emails, decimals, emoji, non-English.
5. **Versioned.** If you change it, rebuild the index and re-run retrieval evaluation.

A useful check:

```python
for s in ["3.5", "user@example.com", "₹1,250", "not good", "café"]:
    print(repr(s), "->", repr(normalize(s)))
```

If the output for `not good` lost the negation, your downstream sentiment or retrieval will be wrong.

## 4.12 What happens without normalization

| Skipped step | Symptom |
|---|---|
| Encoding | Mojibake in embeddings; `donâ€™t` becomes a unique token |
| Lowercasing | `Deep` and `deep` retrieve different chunks |
| Whitespace collapse (done wrong) | Words merged; embeddings degrade silently |
| Contractions | `don't` and `do not` split the concept |
| Emoji handling | Sentiment lost or replaced by `????` |
| Punctuation policy | `3.5` corrupted; emails and URLs destroyed |
| Spell correction (misapplied) | Product names and proper nouns corrupted |

The RAG notebook in this repo uses exactly this pipeline and still works — because the corpus is simple English. The moment you point it at support tickets, code, or multilingual text, the shortcuts surface.

## 4.13 Check yourself

1. Why must contractions be expanded before punctuation is removed?
2. Fix `re.sub(r'\s{2,}', '', data)` and write an assertion that would have caught it.
3. Give one corpus where removing stopwords is harmful, and explain why.
4. What would you store alongside a FAISS index to make normalization changes reproducible?
