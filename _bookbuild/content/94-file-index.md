# Appendix E — Repository File Index

Every file in `gen-ai-work-master`, what it teaches, and what to watch for.

## E.1 Top level

| File | Teaches | Notes |
|---|---|---|
| `python_.ipynb` | OOP, inheritance, encapsulation, iterators, generators, decorators | Foundation for reading frameworks |
| `check.txt` | Memory chain snippet | Duplicate of `Memory/memory.ipynb`; typo `hisory` nearby |
| `.gitignore` | Repo hygiene | Confirm notebooks and keys are ignored |

## E.2 Agents

| File | Teaches | Notes |
|---|---|---|
| `agent.ipynb` | `@tool`, `create_agent`, tool selection | Second test correctly avoids a tool for a general question |

## E.3 Chatgpt_terminal

| File | Teaches | Notes |
|---|---|---|
| `task.py` | `RunnableWithMessageHistory`, CLI loop, session switching | Correct memory pattern |
| `task_agent.py` | Attempted memory without message objects | Bug: `{hisory}` typo, dicts appended to a list, broad `except` hides it |

## E.4 Chunking

| File | Teaches | Notes |
|---|---|---|
| `fixed_size_chunking.ipynb` | Manual fixed-size windows with overlap | Cuts mid-word; good for understanding stride |
| `recursive_chunking.ipynb` | `RecursiveCharacterTextSplitter`, separators | The practical default |

## E.5 Embeddings

| File | Teaches | Notes |
|---|---|---|
| `Embedding_models/ST.ipynb` | SentenceTransformer, encode, chunk sizes | No similarity step — see Chapter 7 lab |
| `Faiss_db/vector_db.ipynb` | FAISS build, normalize, search, scores | Comment mislabels IP as Euclidean |
| `mini_project.ipynb` | CountVectorizer + k-NN classifier | Sparse baseline; useful contrast to dense |
| `spam.csv` | Labelled SMS data | 5,572 rows; good classification practice |

## E.6 Final_Project

| File | Teaches | Notes |
|---|---|---|
| `money_mentor_final_project.ipynb` | Pydantic + agent + LCEL parallel + report | Capstone; see Chapter 21 for gaps |

## E.7 GEMINI_LLM

| File | Teaches | Notes |
|---|---|---|
| `llm.ipynb` | First Gemini call, `.content`, model IDs | Hardcoded key; rotate if real |

## E.8 LCEL

| File | Teaches | Notes |
|---|---|---|
| `template.ipynb` | `ChatPromptTemplate | llm | StrOutputParser` | Clean minimal chain |
| `parallel_lcel.ipynb` | `RunnableParallel`, document loaders | Resume analysis; good parallel demo |
| `Task1_LCEL.ipynb` | Detect → translate → summarize | Shape bug in `translate_chain | summarize_chain` |
| `Task2.ipynb` | Empty placeholder | Not used |

## E.9 LLM

| File | Teaches | Notes |
|---|---|---|
| `huggingface.ipynb` | Raw HTTP chat completions, HF router | No timeout or `raise_for_status` |

## E.10 Memory

| File | Teaches | Notes |
|---|---|---|
| `memory.ipynb` | `InMemoryChatMessageHistory`, session IDs | The canonical memory example |

## E.11 Ollama

| File | Teaches | Notes |
|---|---|---|
| `test.ipynb` | LangGraph calculator agent, `qwen2.5:1.5b` | Clean state-machine example |
| `test copy.ipynb` | Hybrid local routing + cloud structured extraction | `product_detail` tool is a stub |

## E.12 Pydantic

| File | Teaches | Notes |
|---|---|---|
| `pydantic_.ipynb` | `BaseModel`, `Field`, structured output, batching | `price: str` modelling mistake |

## E.13 RAG

| File | Teaches | Notes |
|---|---|---|
| `rag_architecture.ipynb` | End-to-end RAG from scratch | Whitespace bug; good structure |
| `rag_architecture 2.ipynb` | LangChain FAISS wrapper + HuggingFace embeddings | `r_search` references undefined `faiss`/`index_faiss_db` |
| `rag_architecture 2 copy.ipynb` | Duplicate | Prefer the non-copy version |

## E.14 RAG_MCP

| File | Teaches | Notes |
|---|---|---|
| `readme.md` | MCP + RAG, server/client, stdio, setup, errors | The best-written document in the repo; 630 lines |

## E.15 Retrieval_Testing

| File | Teaches | Notes |
|---|---|---|
| `scores.ipynb` | Recall@k, Precision@k, RR, MRR | Minimal, complete evaluation harness |
| `rag_architecture 2 copy.ipynb` | RAG plus metric cells | Duplicate with extra evaluation code |

## E.16 Text_normalization

| File | Teaches | Notes |
|---|---|---|
| `intro.ipynb` | Contractions, emoji, TextBlob | Quick tour |
| `lower_case.ipynb` | Lowercasing | One-liner |
| `punctuation.ipynb` | `string.punctuation` removal | Character loop |
| `spl_char.ipynb` | Special-character handling, `ord` | Basic |
| `removing_extra_space.ipynb` | Whitespace collapsing | Watch for the delete-instead-of-collapse bug |
| `emojis.ipynb` | `replace_emoji`, `demojize` | Two strategies |
| `expandwords_abb.ipynb` | Contractions vs abbreviations | `btw` is not expanded |
| `correcting_words.ipynb` | `TextBlob.correct` | Dangerous on names and products |
| `text_normalization.py` | Class-based pipeline | Mutates shared state; educational |

## E.17 Text_normalization/NLP

| File | Teaches | Notes |
|---|---|---|
| `nltk_tokenize.ipynb` | Word and sentence tokenization | Shows why `split('.')` fails |
| `nltk_stopwords.ipynb` | Stopword filtering, POS→WordNet mapping | Crude `replace` bug in one cell |
| `nltk_stemming.ipynb` | Porter and Snowball | Side-by-side comparison |
| `nltk_lemmatize.ipynb` | WordNet lemmatization with POS | The POS trap, solved |
| `spacy_lemmatize.ipynb` | spaCy lemmas, stopwords, POS, NER | Best modern-NLP demo in the repo |

## E.18 Text_Normalization_Chunking

| File | Teaches | Notes |
|---|---|---|
| `clean.ipynb` | Full clean → chunk pipeline, UTF-8 handling | Consolidates the normalization notebooks |

## E.19 What is missing from the repository

Honest gaps, and where this book fills them:

| Missing | Covered in |
|---|---|
| Retrieval evaluation tied to chunking choices | Chapter 11 |
| Hybrid search and reranking | Chapter 12 |
| Prompt-injection defences | Chapters 12, 22 |
| Token counting and cost control | Chapters 3, 22 |
| Tests for normalization and tools | Chapter 22, Appendix D |
| Index versioning and rebuild procedure | Chapters 6, 9, 22 |
| Persistence for the capstone | Chapters 21, 22 |
| Async serving | Chapters 13, 22 |
| Multilingual handling | Chapters 4, 7 |
| Observability and tracing | Chapter 22 |

The repository is a strong learning trail. This book turns it into a map of the territory — including the parts the trail has not reached yet.
