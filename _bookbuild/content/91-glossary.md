# Appendix B — Glossary

| Term | Plain meaning |
|---|---|
| **Agent** | A model in a loop with tools, deciding its own steps. |
| **AgentEnv** | A packaged environment used by REA-style tooling to reproduce an app for analysis. |
| **ANN (approximate nearest neighbour)** | Faster vector search that may miss the true nearest result. |
| **Attention** | The mechanism that lets a transformer weigh parts of its input against each other. |
| **Batch** | Send several inputs to a model or chain at once. |
| **BM25** | A strong lexical ranking function based on term frequency and rarity. |
| **Chunk** | A small, retrievable unit of a document. |
| **Chunk overlap** | Text repeated between adjacent chunks to preserve boundary context. |
| **Context window** | Maximum tokens a model can process in one call, input plus output. |
| **Contraction** | A shortened word form such as `don't`; expanded to `do not` in normalization. |
| **Cosine similarity** | The cosine of the angle between two vectors; 1 means same direction. |
| **Cross-encoder** | A model that scores a query and a document together; accurate, slower than embeddings. |
| **Dense vector** | An embedding where most dimensions are non-zero. |
| **Document (LangChain)** | Text plus metadata, passed through splitting, embedding, and retrieval. |
| **Embedding** | A fixed-length numeric vector representing meaning. |
| **Embedding model** | The model that converts text to vectors; separate from the generation model. |
| **FAISS** | Facebook AI Similarity Search; a library for fast vector search. |
| **Faithfulness** | Whether every claim in an answer is supported by the provided context. |
| **Fine-tuning** | Further training of a model on your examples, changing its weights. |
| **Function calling** | A provider feature where the model emits structured tool calls. |
| **Generative AI** | Models that produce new content rather than only classifying existing content. |
| **Grounding** | Constraining an answer to supplied evidence. |
| **Hallucination** | Fluent output that is not supported by evidence or facts. |
| **Hybrid search** | Combining lexical (BM25) and semantic (dense) retrieval. |
| **Index (vector)** | The data structure that enables nearest-neighbour search. |
| **Inner product** | Sum of element-wise products; equals cosine when vectors are unit length. |
| **IVF** | Inverted-file index; partitions vectors into cells for faster search. |
| **k** | Number of nearest neighbours retrieved. |
| **KV cache** | Stored key/value tensors that speed up autoregressive generation. |
| **LangGraph** | A library for building stateful, graph-structured agent workflows. |
| **LCEL** | LangChain Expression Language; composition via the `|` operator. |
| **Lemmatization** | Reducing a word to its dictionary form using morphology and POS. |
| **LLM** | Large Language Model; a next-token predictor trained on large text corpora. |
| **MCP** | Model Context Protocol; a standard for exposing tools to AI hosts. |
| **Metadata filter** | Restricting retrieval by attributes such as tenant, date, or source. |
| **MRR** | Mean Reciprocal Rank; average of 1/rank of the first relevant result. |
| **NER** | Named Entity Recognition; finding people, places, organisations, amounts. |
| **Normalization** | Reducing surface variation in text (case, punctuation, whitespace, emoji). |
| **Ollama** | A local runtime and server for open-weight models. |
| **Overlap** | See chunk overlap. |
| **POS tagging** | Labelling tokens as noun, verb, adjective, etc. |
| **Precision@k** | Fraction of the top k results that are relevant. |
| **Prompt injection** | Malicious instructions embedded in content the model reads. |
| **Quantisation** | Compressing model weights to fewer bits to reduce memory. |
| **RAG** | Retrieval-Augmented Generation; retrieve evidence, then generate. |
| **Recall@k** | Fraction of all relevant documents found in the top k. |
| **Reranker** | A second-stage model that reorders retrieved candidates by relevance. |
| **RRF** | Reciprocal Rank Fusion; merges ranked lists using 1/(k + rank). |
| **Runnable** | LangChain's composable interface: invoke, batch, stream, async variants. |
| **Semantic search** | Search by meaning using embeddings rather than exact words. |
| **Session** | A conversation identified by an ID, used to scope memory. |
| **Sparse vector** | A vector with mostly zero values, as in bag-of-words. |
| **Stemming** | Crude suffix stripping to a base form, not necessarily a word. |
| **Stopword** | A frequent, low-information word such as `the` or `of`. |
| **Structured output** | Model output constrained to a schema. |
| **Temperature** | Sampling randomness; 0 is nearly deterministic. |
| **Token** | A sub-word unit of text; roughly 4 characters in English. |
| **Tool** | A function exposed to a model with a name, description, and schema. |
| **Transformer** | The neural architecture behind modern LLMs. |
| **Vector database** | A store optimised for vector search plus metadata and persistence. |
| **Vector store** | An index plus documents and metadata, with a query interface. |
| **Zero-shot** | Performing a task without task-specific training examples. |
