# Appendix C — Troubleshooting

Every entry below corresponds to an error that appears, or is directly caused by code, in this repository.

## C.1 Environment and imports

| Error | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'langchain_google_genai'` | Package not installed in the active interpreter | `pip install langchain-google-genai`; check `pip -V` matches your kernel |
| `No module named 'mcp.server.fastmcp'` | MCP 2.x renamed the class | `from mcp.server.mcpserver import MCPServer` |
| `ModuleNotFoundError: faiss` | `faiss-cpu` missing | `pip install faiss-cpu` |
| `ImportError: DLL load failed` for FAISS | Wrong wheel / Python version | Use a supported Python, reinstall `faiss-cpu` |
| `OSError: [E050] Can't find model 'en_core_web_sm'` | spaCy model not downloaded | `python -m spacy download en_core_web_sm` |
| `LookupError: Resource punkt not found` | NLTK data missing | `nltk.download('punkt')` |
| `LookupError: Resource wordnet not found` | NLTK data missing | `nltk.download('wordnet')` |
| `UnicodeDecodeError` | File read with wrong encoding | `open(path, encoding='utf-8')` |

## C.2 API and provider

| Error | Cause | Fix |
|---|---|---|
| `401 Unauthorized` from Hugging Face | `HF_TOKEN` not visible to the process | Pass `env=dict(os.environ)` in the MCP client; export the variable |
| `403 PERMISSION_DENIED` from Gemini | Key invalid or API not enabled | Check key, enable the API in the cloud console |
| `429 Too Many Requests` | Rate limit | Exponential backoff; reduce concurrency; raise quota |
| `400 Bad Request: model not found` | Stale model ID | List current models; move the ID into config |
| Empty `response.content` | Safety block, tool call, or truncation | Print the full response object and inspect metadata |
| `Connection refused` on `:11434` | Ollama not running | Start the Ollama app or `ollama serve` |
| `model 'qwen2.5:1.5b' not found` | Model not pulled | `ollama pull qwen2.5:1.5b` |
| Requests hang forever | No timeout | Add `timeout=` and retry policy |

## C.3 LangChain and LCEL

| Error | Cause | Fix |
|---|---|---|
| `KeyError: 'text'` | Prompt variable not supplied | Pass every `{variable}` in the input dict |
| `Expected a mapping` | A string was passed to a prompt expecting a dict | Wrap: `{"text": value}` |
| `Input to PromptTemplate is missing variables` | Same as above | Inspect each step's output type |
| `AttributeError: 'str' object has no attribute 'content'` | Parser output used where a message is expected | Reorder: put `StrOutputParser` last |
| `ValidationError` from structured output | Model output violated the schema | Retry with the error text; tighten descriptions; raise `max_tokens` |
| `OutputParserException: Could not parse` | Model added prose around JSON | Use `with_structured_output`; add a repair chain |
| `RateLimitError` during `batch` | Too many concurrent requests | Reduce batch size; add retry with jitter |
| Chain returns a dict when you expected a string | Last step is `RunnableParallel` | Select a key, or add a parser |

## C.4 Retrieval and RAG

| Error | Cause | Fix |
|---|---|---|
| `NameError: name 'faiss' is not defined` | `r_search` copied without its setup cell | Import `faiss` and rebuild the index in the same pipeline |
| `NameError: name 'index_faiss_db' is not defined` | Same | Use `vectordb` from `FAISS.from_documents` |
| `AssertionError: assert d == 384` | Query and index dimensions differ | Same embedding model for both |
| All scores identical | Vectors not normalized, or model returns constants | Normalize; check the model loaded correctly |
| Results seem random | Index built with model A, queried with model B | Rebuild with one model; record it |
| Retrieval returns unrelated chunks | Chunks too large or text corrupted | Inspect chunks; fix normalization; reduce size |
| `ZeroDivisionError` in metrics | Empty relevant set | Guard: `if not relevant: return 0.0` |
| `TypeError: unhashable type: 'Document'` | `set()` applied to Documents | Deduplicate by `page_content` or `chunk_id` |
| Wrong citation after re-index | Chunks and index out of sync | Persist and rebuild together; store stable IDs |
| "I don't know" for an answerable question | Retrieval miss or normalization mismatch | Log retrieved IDs; check query cleaning |

## C.5 Agents, graphs, memory

| Error | Cause | Fix |
|---|---|---|
| Agent calls the same tool repeatedly | Unclear tool output or no stop condition | Step limit; clearer results; "stop when done" instruction |
| Agent never calls tools | Prompt does not require it | "You MUST call X" plus tool descriptions that say *when* |
| `KeyError` in graph node | State field never initialised | Pass all fields to `invoke` |
| Router always picks one branch | String matching against model prose | Use structured output or native tool calls |
| Memory not used | `MessagesPlaceholder` missing or key mismatch | Check `history_messages_key` and the prompt variable |
| Memory grows until it fails | No trimming | Window or summarise; cap tokens |
| Conversation leaks between users | Session key guessable or global | Authenticate and scope the key server-side |

## C.6 MCP

| Error | Cause | Fix |
|---|---|---|
| Client connects then immediately closes | Server crashed on startup | Run `python server.py` alone and read stderr |
| `MCPError: Connection closed` | Traceback printed to stdout | Log to stderr only |
| Tools list is empty | Decorator missing or server not started | Add `@mcp.tool()`; call `mcp.run()` |
| 401 inside the server, works outside | Environment not forwarded | `env=dict(os.environ)` |
| `FileNotFoundError: data.txt` | Relative path resolved from another cwd | Use absolute paths based on `__file__` |
| Host cannot find the command | `python` not on the host's PATH | Use the absolute interpreter path |

## C.7 Data quality symptoms

| Symptom | Likely cause |
|---|---|
| Words joined together in chunks | `re.sub(r'\s{2,}', '', text)` — should be `' '` |
| Emoji become `????` | Encoding or premature special-character removal |
| `donâ€™t` in text | File read as Latin-1 instead of UTF-8 |
| Product names mangled | `TextBlob.correct()` applied to the corpus |
| Numbers like `3.5` become `35` | Punctuation/decimal stripping |
| Negation disappears | Stopword removal on `not`/`no` |
| Only the first chunk has metadata | Metadata set on `chunks[0]` only |
| Duplicate results fill top-k | Overlap too high or no deduplication |
| Answers contradict the document | Stopwords/lemmatization removed distinguishing terms |

## C.8 A debugging order that works

1. **Read the error type.** `KeyError` is shape; `401` is auth; `NameError` is setup.
2. **Print the prompt.** What the model actually received is often not what you think.
3. **Inspect retrieval.** Log chunk IDs and scores for the failing query.
4. **Test the tool alone.** Call `tool.invoke({...})` without the model.
5. **Reduce to one step.** Run `prompt.invoke`, then `llm.invoke`, then the parser.
6. **Check versions.** Model, library, index, normalization.
7. **Only then change the prompt.** It is the most tempting and least likely fix.
