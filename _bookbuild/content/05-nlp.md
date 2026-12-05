# Chapter 5 — Tokenization and Classical NLP

Part II · Preparing Text — source: `Text_normalization/NLP/**`
{: .chapter-meta }

> **The one-paragraph version**
> Tokenization splits text into units. Stemming and lemmatization reduce inflected words to a base form. Stopword removal deletes frequent, low-information words. POS tagging and NER attach grammatical and entity structure. These are pre-neural techniques, and they still earn their place: they are cheap, explainable, deterministic, and excellent for metadata, filters, and hybrid retrieval.

## 5.1 Tokenization: words and sentences

```python
from nltk.tokenize import word_tokenize, sent_tokenize

text = "Dr. Rao bought 3.5 kg for ₹1,250. Isn't that cheap?"

print(word_tokenize(text))
# ['Dr.', 'Rao', 'bought', '3.5', 'kg', 'for', '₹1,250', '.', 'Isn', "'t", 'that', 'cheap', '?']

print(sent_tokenize(text))
# ['Dr. Rao bought 3.5 kg for ₹1,250.', "Isn't that cheap?"]
```

Sentence tokenization handles `Dr.` as an abbreviation, not a sentence boundary. That is why `text.split(".")` is not a tokenizer:

```python
"Dr. Rao bought 3.5 kg.".split(".")
# ['Dr', ' Rao bought 3', '5 kg', '']     <- wrong on abbreviations and decimals
```

NLTK needs the `punkt` data:

```python
import nltk
nltk.download("punkt")
```

spaCy does both in one pass:

```python
import spacy
nlp = spacy.load("en_core_web_sm")
doc = nlp(text)
print([t.text for t in doc])
```

| | NLTK | spaCy |
|---|---|---|
| Style | Toolkit, composable functions | Pipeline, one object |
| Speed | Moderate | Fast |
| POS / NER | Separate calls | Built into `doc` |
| Lemmatization | WordNet + POS argument | `token.lemma_` automatic |
| Best for | Teaching, quick scripts | Production preprocessing |

> **Rule of thumb**
> LLMs tokenize for *themselves*. Your tokenizer is for **your** index, filters, and metrics. Do not assume `word_tokenize` and the model's tokenizer agree — they do not.

## 5.2 Stemming: crude, fast, predictable

Stemming chops affixes with hand-written rules. It does not know whether the result is a word.

```python
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()
for w in ["running", "runs", "ran", "easily", "fairness", "studies"]:
    print(w, "->", stemmer.stem(w))
```

```text
running  -> run
runs     -> run
ran      -> ran        # irregular past tense not handled
easily   -> easili     # not a word, but consistent
fairness -> fair
studies  -> studi
```

Snowball is a newer, language-aware family:

```python
from nltk.stem import SnowballStemmer
snow = SnowballStemmer("english")
print(snow.stem("organization"))   # organ
```

Properties:

- **Fast and deterministic.**
- **Over-stems**: `organization` and `organ` collapse, which may or may not be desirable.
- **Produces non-words**, which is fine for matching but bad for display.
- **No POS awareness**: `better` stays `better`, `ran` stays `ran`.

Use stemming when you need aggressive recall on a large keyword index and do not care about readability.

## 5.3 Lemmatization: dictionary-based, slower, readable

Lemmatization maps a word to a valid dictionary form, using vocabulary and part of speech.

```python
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()
print(lemmatizer.lemmatize("running"))            # running  (defaults to noun!)
print(lemmatizer.lemmatize("running", pos="v"))   # run
print(lemmatizer.lemmatize("better", pos="a"))    # good
print(lemmatizer.lemmatize("children"))           # child
```

The default `pos="n"` is the classic trap. `running` is treated as a noun, so nothing happens.

The repo solves this by tagging first and mapping Penn Treebank tags to WordNet tags:

```python
import nltk
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

def wordnet_pos(tag: str) -> str:
    if tag.startswith("J"): return wordnet.ADJ
    if tag.startswith("V"): return wordnet.VERB
    if tag.startswith("N"): return wordnet.NOUN
    if tag.startswith("R"): return wordnet.ADV
    return wordnet.NOUN

text = "The children are running and ate apples happily."
tokens = word_tokenize(text)
tagged = nltk.pos_tag(tokens)

print([lemmatizer.lemmatize(w, wordnet_pos(t)) for w, t in tagged])
# ['the', 'child', 'be', 'run', 'and', 'eat', 'apple', 'happily']
```

Note `are` → `be` and `ate` → `eat`: real lemmatization needs morphology, not suffix rules.

spaCy gives the same for free:

```python
doc = nlp("The children are running and ate apples happily.")
print([t.lemma_ for t in doc if not t.is_stop])
# ['child', 'run', 'eat', 'apple', 'happily']
```

### Stemming vs lemmatization

| | Stemming | Lemmatization |
|---|---|---|
| Method | Rules | Dictionary + morphology |
| Speed | Faster | Slower |
| Output | May be a non-word | Always a word |
| Needs POS | No | Yes (for quality) |
| Recall | Higher | Moderate |
| Precision | Lower | Higher |
| Use for | Keyword search, huge corpora | Display, semantics, RAG preprocessing |

> **Rule of thumb**
> For RAG, lemmatize lightly or not at all. Modern embedding models already handle inflection; aggressive lemmatization can remove nuance the model would have used.

## 5.4 Stopwords: the most context-dependent step

```python
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

stop_words = set(stopwords.words("english"))
tokens = word_tokenize("The quick brown fox jumps over the lazy dog.")
print([t for t in tokens if t.lower() not in stop_words])
# ['quick', 'brown', 'fox', 'jumps', 'lazy', 'dog', '.']
```

Why remove them: they are frequent, carry little topical signal, and inflate the index.

Why not to:

```text
"not good"          -> "good"          (polarity flipped)
"to be or not to be" -> "be"           (meaning destroyed)
"the who"           -> "who"           (band name broken)
"vitamin A"         -> "vitamin"       (domain term broken)
```

The repo's crude variant is instructive:

```python
stop_words = ["a", "in"]
data = "absoulte inplace a in"
for word in stop_words:
    if word in data:
        data = data.replace(word, "")     # BUG: substring replacement
```

`data.replace("a", "")` removes every letter `a` inside every word, not the word `a`. Token-aware filtering is mandatory:

```python
tokens = word_tokenize(data)
data = " ".join(t for t in tokens if t.lower() not in stop_words)
```

> **Rule of thumb**
> Never remove stopwords from **queries** by default. Keep them in the index or let the embedding model handle them. If you must remove them, add negation words (`not`, `no`, `never`, `without`) to a protected list.

## 5.5 POS tagging and NER

```python
doc = nlp("Bengaluru to Madras, flight price is 5,000. Mail pyspiders@gmail.com")

for token in doc:
    print(f"{token.text:12} {token.pos_:6} {token.tag_:6} {token.ent_type_}")

for ent in doc.ents:
    print(ent.text, ent.label_)
```

Typical output:

```text
Bengaluru    PROPN  NNP  GPE
Madras       PROPN  NNP  GPE
5,000        NUM    CD   MONEY
pyspiders@gmail.com  ...

Bengaluru GPE
Madras GPE
5,000 MONEY
```

Why this still matters in the LLM era:

- **Metadata filters**: index only chunks mentioning `ORG` or `PERSON`, or route by detected language.
- **Redaction**: find `PERSON`, `GPE`, `EMAIL` before sending text to a provider.
- **Hybrid search**: boost chunks whose entities match the query.
- **Evaluation**: compare entities in the answer with entities in the source to detect hallucinated names.

spaCy's `en_core_web_sm` is the small model — fast, less accurate. `en_core_web_trf` is transformer-based, slower, better. Choose by measurement.

## 5.6 Does classical NLP still belong in a GenAI pipeline?

Yes, in four places:

1. **Cheap preprocessing** before expensive embedding or generation.
2. **Structure extraction** for metadata and filters.
3. **Guardrails** (PII detection, language detection).
4. **Evaluation** (entity overlap, keyword coverage).

It does **not** belong as a mandatory step in every RAG pipeline. The repo's RAG notebook lemmatizes and removes stopwords before embedding. That is a defensible choice for a toy corpus, but modern practice often skips it: the embedding model was trained on natural text, and over-cleaning makes the corpus look unlike the queries.

> **Rule of thumb**
> Clean for **format** (encoding, whitespace, junk), preserve for **meaning** (case, negation, entities). Measure any step that changes meaning.

## 5.7 A sane preprocessing profile for RAG

```python
def preprocess_for_index(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text)
    text = emoji.replace_emoji(text, " ")
    text = contractions.fix(text)
    return text.strip()

def preprocess_for_query(text: str) -> str:
    return preprocess_for_index(text).lower()
```

No stemming, no stopword removal, no spell correction. Keep lemmatization as an experiment, not a default. If your evaluation (Chapter 11) improves with it, adopt it and record the version.

## 5.8 What happens without this knowledge

- You stem `organization` and `organ` together and retrieve anatomy papers for a business query.
- You lemmatize with the default noun tag and wonder why verbs never reduce.
- You remove stopwords from queries and break `not` and `without`.
- You use `data.replace("a", "")` and silently delete letters inside words.
- You assume your tokenizer matches the LLM's and mis-budget your context window.

## 5.9 Check yourself

1. Why does `lemmatize("running")` return `running`, and what fixes it?
2. Give two queries where stopword removal changes the answer.
3. When would stemming beat lemmatization for retrieval?
4. Name three uses of NER in a RAG system that have nothing to do with generation.
