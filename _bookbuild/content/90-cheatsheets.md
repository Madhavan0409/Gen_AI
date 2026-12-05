# Appendix A — Cheat Sheets

## A.1 Text normalization

```python
import re, unicodedata, contractions, emoji

def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = contractions.fix(text)
    text = emoji.replace_emoji(text, " ")     # or demojize to keep sentiment
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text
```

Rules:

- Same function for corpus and query.
- Collapse whitespace to **one space**, never to empty.
- Expand contractions before stripping punctuation.
- Handle emoji before removing non-ASCII.
- Never spell-correct the corpus by default.
- Version the function; rebuild the index on change.

## A.2 Tokenization and NLP

```python
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import PorterStemmer, SnowballStemmer, WordNetLemmatizer
from nltk.corpus import stopwords

tokens = word_tokenize(text)
sents  = sent_tokenize(text)

PorterStemmer().stem("running")             # run
SnowballStemmer("english").stem("organize") # organ
WordNetLemmatizer().lemmatize("running", "v")  # run

[stopwords.words("english")]
```

spaCy:

```python
import spacy
nlp = spacy.load("en_core_web_sm")
doc = nlp(text)
[t.lemma_ for t in doc if not t.is_stop]
[(e.text, e.label_) for e in doc.ents]
```

| Task | NLTK | spaCy |
|---|---|---|
| Tokenize | `word_tokenize` | `nlp(text)` |
| Lemma | `WordNetLemmatizer` + POS | `token.lemma_` |
| Stopwords | `stopwords.words` | `token.is_stop` |
| NER | `nltk.ne_chunk` | `doc.ents` |

## A.3 Chunking

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120,
    separators=["\n\n", "\n", " ", ""],
)
docs = splitter.create_documents([text])
for i, d in enumerate(docs):
    d.metadata.update({"chunk_id": i, "source": "file.txt"})
```

| Knob | Typical | Effect |
|---|---|---|
| `chunk_size` | 500–1200 chars | Bigger = more context, less precision |
| `chunk_overlap` | 10–15% | Preserves boundaries |
| `separators` | paragraph → line → space | Prefer semantic boundaries |

Check: min/median/max length, empty chunks, ten random chunks by eye.

## A.4 Embeddings and FAISS

```python
from sentence_transformers import SentenceTransformer
import faiss, numpy as np

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
V = model.encode(chunks).astype("float32")      # (n, 384)
faiss.normalize_L2(V)

index = faiss.IndexFlatIP(V.shape[1])
index.add(V)

q = model.encode([query]).astype("float32")     # (1, 384)
faiss.normalize_L2(q)
scores, idx = index.search(q, k=5)              # higher score = better
```

Invariants: same model, same normalization, float32, 2-D query, dimension match.

## A.5 RAG prompt

```text
You are a support assistant for {company}.

Answer the question using ONLY the sources below.
If the sources do not contain the answer, say exactly: "I don't know."
Cite sources with [n]. Do not use outside knowledge.

Sources:
[1] ...
[2] ...

Question: {question}
```

Log `retrieved_chunk_ids`, `k`, `scores`, and the assembled context length with every answer.

## A.6 Retrieval metrics

```python
def recall_at_k(retrieved, relevant, k):
    return len(set(retrieved[:k]) & set(relevant)) / len(set(relevant))

def precision_at_k(retrieved, relevant, k):
    return len(set(retrieved[:k]) & set(relevant)) / k

def reciprocal_rank(retrieved, relevant):
    for i, d in enumerate(retrieved, 1):
        if d in set(relevant):
            return 1 / i
    return 0.0
```

`MRR = mean(RR)`. Recall is the metric that matters most for RAG.

## A.7 LCEL

```python
chain = prompt | llm | StrOutputParser()
chain.invoke({"text": "..."})
chain.batch([{"text": "a"}, {"text": "b"}])
chain.stream({"text": "..."})

from langchain_core.runnables import RunnableParallel, RunnablePassthrough

RunnableParallel(a=chain_a, b=chain_b)
RunnablePassthrough()
RunnablePassthrough.assign(context=retriever)
```

Shape rule: `dict -> prompt -> PromptValue -> llm -> AIMessage -> parser -> str`.

## A.8 Pydantic structured output

```python
from pydantic import BaseModel, Field
from typing import Literal

class Expense(BaseModel):
    amount: float = Field(gt=0)
    category: Literal["food", "travel", "shopping", "other"]

chain = prompt | llm.with_structured_output(Expense)
obj = chain.invoke({"message": "..."})
obj.model_dump_json()
```

Use `Literal` for closed sets, constraints for ranges, numeric types for arithmetic.

## A.9 Memory

```python
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

store = {}
def history_for(session_id):
    return store.setdefault(session_id, InMemoryChatMessageHistory())

chain = RunnableWithMessageHistory(
    prompt | llm | StrOutputParser(),
    history_for,
    input_messages_key="input",
    history_messages_key="history",
)
chain.invoke({"input": "hi"}, config={"configurable": {"session_id": "u1"}})
```

Trim by tokens; persist outside the process; isolate by authenticated user.

## A.10 Tools and agents

```python
from langchain_core.tools import tool
from langchain.agents import create_agent

@tool
def lookup(order_id: str) -> str:
    """Look up an order's status by ID, e.g. 'ORD-123'."""
    return api.status(order_id)

agent = create_agent(llm, [lookup], system_prompt="...")
result = agent.invoke({"messages": [("user", "where is ORD-123?")]})
result["messages"][-1].content
```

Add step limits, tool-level authorisation, and traces.

## A.11 LangGraph

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

class State(TypedDict):
    question: str
    answer: str

def think(state): return {"answer": llm.invoke(state["question"]).content}

g = StateGraph(State)
g.add_node("think", think)
g.add_edge(START, "think")
g.add_edge("think", END)
app = g.compile()
app.invoke({"question": "...", "answer": ""})
```

## A.12 Ollama

```bash
ollama pull qwen2.5:7b
ollama list
ollama run qwen2.5:7b
```

```python
from langchain_ollama import ChatOllama
llm = ChatOllama(model="qwen2.5:7b", temperature=0, num_ctx=8192)
```

## A.13 MCP

```python
from mcp.server.mcpserver import MCPServer
mcp = MCPServer("My Server")

@mcp.tool()
def search(query: str, k: int = 3) -> str:
    """Search the knowledge base and return the top k chunks."""
    return "\n\n".join(docs[:k])

if __name__ == "__main__":
    mcp.run()
```

```python
from mcp import Client
from mcp.client.stdio import StdioServerParameters

params = StdioServerParameters(
    command=sys.executable,
    args=[os.path.abspath("server.py")],
    env=dict(os.environ),
)
async with Client(params) as client:
    tools = await client.list_tools()
    out = await client.call_tool("search", {"query": "..."})
    print(out.content[0].text)
```

Never print to stdout in a stdio server.

## A.14 Cost estimate

```text
cost = (input_tokens  / 1e6) * input_price
     + (output_tokens / 1e6) * output_price
agent_cost ≈ (1 + tool_calls) * per_call_cost
```

Measure tokens; do not estimate from words.
