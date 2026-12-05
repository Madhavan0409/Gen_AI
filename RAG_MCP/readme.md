# MCP + RAG Project

A small RAG system that answers questions from our own text file, served
through an MCP server so that any MCP app can use it. That includes our own
`client.py`, Claude Desktop, and Claude Code.

**Who this is for:** freshers who know basic Python but have never built RAG
or used MCP.

**What you will learn:**

- What RAG is and why we need it
- What MCP is and how a server and a client talk to each other
- How every line of the three Python files works
- How to run the project, fix common errors, and extend it

---

## Contents

- [Quick start](#quick-start)
- [Part 1: The two ideas](#part-1-the-two-ideas)
- [Part 2: Project files](#part-2-project-files)
- [Part 3: rag.py step by step](#part-3-ragpy-step-by-step)
- [Part 4: server.py step by step](#part-4-serverpy-step-by-step)
- [Part 5: client.py step by step](#part-5-clientpy-step-by-step)
- [Part 6: One question from start to end](#part-6-one-question-from-start-to-end)
- [Part 7: Full setup and running](#part-7-full-setup-and-running)
- [Part 8: Common errors](#part-8-common-errors)
- [Part 9: Things to try next](#part-9-things-to-try-next)
- [Key terms](#key-terms)
- [Quick summary](#quick-summary)

---

## Quick start

If Python and Ollama are already installed, these commands are enough:

```bash
pip install -r requirements.txt
ollama pull qwen2.5:1.5b
cd MCP_RAG
python client.py
```

Type a question, press Enter, and type `exit` when you are done.

If something fails, see [Part 7](#part-7-full-setup-and-running) for the full
setup and [Part 8](#part-8-common-errors) for common errors.

---

## Part 1: The two ideas

### 1.1 What is RAG?

RAG stands for **Retrieval Augmented Generation**.

**The problem:** an LLM only knows what it learned during training. It has
never seen your company notes, your PDF, or our `data.txt` file. If you ask
about them, it either says it doesn't know or makes something up.

**The fix:** before asking the LLM, we search our own documents, pick the few
parts that match the question, and paste them into the prompt. Now the LLM
answers from our data.

Think of an open-book exam:

| Open-book exam | RAG |
|----------------|-----|
| The textbook | `data.txt` |
| Finding the right page | **Retrieval**: searching with FAISS |
| Writing the answer from that page | **Generation**: the LLM |

So RAG means: **search first, then ask the LLM using what you found.**

### 1.2 What is MCP?

MCP stands for **Model Context Protocol**. It is a standard way for an AI app
to find and use tools.

Think of a restaurant:

| Restaurant | MCP |
|------------|-----|
| The kitchen, which can cook some dishes | **MCP server** |
| The menu, which lists the dishes | **Tool list** |
| The customer, who reads the menu and orders by name | **MCP client** |

The customer doesn't need to know how the kitchen works. In the same way, the
client doesn't need to know how our RAG works. It asks the server "what tools
do you have?" and then calls one by name.

**Why bother?** Without MCP, every AI app needs its own custom code to use
your tool. With MCP, you write the server once and every MCP app can use it.

### 1.3 How they fit together

```
  client.py                    server.py                  rag.py
 ───────────               ────────────────          ──────────────
  "What tools                search_documents  ───►   search()  ──► FAISS
   do you have?"  ────►      ask_question      ───►   search()  ──► FAISS
                                  │                                  │
  "Call ask_question              │                              data.txt
   with this question" ───►       └───► Ollama (qwen2.5:1.5b)
                                         writes the answer
```

- `rag.py` does the RAG work.
- `server.py` turns that work into MCP tools.
- `client.py` connects to the server and uses the tools.

[Part 6](#part-6-one-question-from-start-to-end) follows one real question
through this diagram step by step.

---

## Part 2: Project files

```
MCP_RAG/
├── data.txt          the knowledge base (copied from RAG/data.txt)
├── rag.py            load, clean, chunk, embed, search
├── server.py         MCP server with 2 tools
├── client.py         MCP client that asks questions
├── requirements.txt  packages to install
└── README.md         this file
```

### A note about `data.txt`

`data.txt` is **generated practice text**. Its sentences mix machine learning
terms at random, for example:

```
for speech recognition deep learning leverages decision trees and
tokenization to build adaptable and accurate models.
```

That is not true in real life, but it is what the file says. So if an answer
sounds strange, check the file first. The RAG is working correctly when it
repeats what the file says, because its job is to answer from **our data**,
not from general knowledge.

---

## Part 3: rag.py step by step

This file follows the same steps as `RAG/rag_architecture.ipynb`, written as
normal Python code instead of notebook cells.

```
data.txt → clean → split into chunks → embeddings → FAISS → search()
```

### Step 1: Load and clean the text

```python
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\s{2,}', ' ', text)
    text = re.sub(r'[^0-9a-zA-Z\s.]', '', text)
    return text
```

Each line does one job. Take this input:

```
"Deep Learning's   GREAT!!"
```

| Line | What it does | Result |
|------|--------------|--------|
| `text.lower()` | Makes everything small letters | `"deep learning's   great!!"` |
| `re.sub(r'\s{2,}', ' ', text)` | Turns many spaces into one | `"deep learning's great!!"` |
| `re.sub(r'[^0-9a-zA-Z\s.]', '', text)` | Keeps only letters, numbers, spaces and dots | `"deep learnings great"` |

**Why:** so that `"Deep"` and `"deep"` count as the same word, and symbols
don't add noise to the search.

### Step 2: Split the text into chunks

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)
chunks = splitter.split_text(data)
```

We can't send the whole file to the LLM for every question, so we cut it into
small pieces called **chunks**.

- `chunk_size=300`: each chunk is at most 300 characters.
- `chunk_overlap=50`: up to 50 characters at the end of one chunk are
  repeated at the start of the next, so an idea on the border isn't cut in
  half.
- The splitter prefers to cut at line breaks and spaces, so it never breaks
  a word in the middle.

**Example** (real output, with small numbers so it is easy to see):

```python
text = "machine learning uses support vector machines to improve loss functions"
RecursiveCharacterTextSplitter(chunk_size=30, chunk_overlap=10).split_text(text)
```

```
Chunk 1: "machine learning uses support"
Chunk 2: "support vector machines to"      <- "support" repeated from chunk 1
Chunk 3: "to improve loss functions"       <- "to" repeated from chunk 2
```

With our real settings, `data.txt` becomes **44 chunks**.

### Step 3: Turn every chunk into numbers (embeddings)

```python
embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
chunk_embeddings = embedding_model.encode(chunks).astype('float32')
faiss.normalize_L2(chunk_embeddings)
```

Computers can't compare meaning directly, but they can compare numbers. An
**embedding** is a list of numbers that represents the meaning of a sentence.
This model gives **384 numbers** for every sentence.

The key idea: **sentences with similar meaning get similar numbers.**

```
"deep learning for speech"     ->  [0.12, -0.08, 0.33, ...]
"speech recognition with DL"   ->  [0.11, -0.07, 0.31, ...]   close
"weather in Chennai today"     ->  [-0.40, 0.25, -0.02, ...]  far away
```

(These numbers are made up to show the idea. Real ones have 384 values.)

After this step, `chunk_embeddings` has the shape `(44, 384)`: 44 chunks
with 384 numbers each.

`normalize_L2` scales every vector to length 1. We need this for the next
step, so that the score we get is the **cosine similarity**: 1.0 means the
same meaning and 0 means unrelated.

### Step 4: Store the numbers in FAISS

```python
dimension = chunk_embeddings.shape[1]          # 384
index_faiss_db = faiss.IndexFlatIP(dimension)
index_faiss_db.add(chunk_embeddings)
```

**FAISS** is a library from Meta that searches through vectors very fast.
Here it works as our vector database.

`IndexFlatIP` means "compare using Inner Product". Because we normalized the
vectors in Step 3, the inner product gives the same result as cosine
similarity.

### Step 5: Search

```python
def search(query, k=3):
    query_embedding = embedding_model.encode([clean_text(query)]).astype('float32')
    faiss.normalize_L2(query_embedding)
    scores, index = index_faiss_db.search(query_embedding, k)
    return [chunks[i] for i in index[0]]
```

When a question comes in:

1. Clean it the same way as the data.
2. Turn it into 384 numbers with the same model.
3. Ask FAISS for the `k` closest chunks.
4. Use the positions FAISS returns to pick the actual text from `chunks`.

**Example** (real output):

```python
search("How is deep learning used in speech recognition?")
```

FAISS returns:

```
scores = [0.59, 0.51, 0.49]    how close each chunk is (higher is better)
index  = [10,   42,   28]      position of each chunk in the chunks list
```

So the answer is `chunks[10]`, `chunks[42]` and `chunks[28]`. The best one,
`chunks[10]`, contains:

```
for speech recognition deep learning leverages decision trees and
tokenization to build adaptable and accurate models.
```

The search found it by meaning, not by matching the question word for word.

**Try it:**

```bash
python rag.py
```

---

## Part 4: server.py step by step

### 4.1 Create the server

```python
from mcp.server.mcpserver import MCPServer
mcp = MCPServer('RAG Server')
```

This creates an empty MCP server named "RAG Server". It has no tools yet.

### 4.2 Add the first tool: search only

```python
@mcp.tool()
def search_documents(query: str, k: int = 3) -> str:
    """Search data.txt and return the top k matching text chunks."""
    results = search(query, k)
    return '\n\n'.join(results)
```

The `@mcp.tool()` line above the function is a **decorator**. It tells the
server: "put this function on the menu".

The server reads three things from the function by itself:

| From the code | Becomes |
|---------------|---------|
| Function name `search_documents` | Tool name |
| Docstring `"""Search data.txt..."""` | Tool description that the client sees |
| Type hints `query: str, k: int = 3` | The tool's inputs and their types |

So the docstring matters. An AI like Claude reads it to decide when to use the
tool, so write it clearly.

### 4.3 Add the second tool: full RAG

```python
@mcp.tool()
def ask_question(question: str) -> str:
    """Answer a question using the documents in data.txt (RAG)."""
    context = '\n\n'.join(search(question, k=3))

    prompt = f"""Answer the question using only the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}
"""
    response = llm.invoke(prompt)
    return response.content
```

This is RAG in a few lines:

| Code | RAG part |
|------|----------|
| `search(question, k=3)` | **R**etrieval: find the matching chunks |
| Putting `context` into the prompt | **A**ugmentation: add them to the prompt |
| `llm.invoke(prompt)` | **G**eneration: the LLM writes the answer |

The line `If the answer is not in the context, say "I don't know"` stops the
LLM from making up answers. Real results from our test:

| Question | Answer |
|----------|--------|
| How is deep learning used in speech recognition? | Deep learning is used in speech recognition through the use of decision trees and tokenization to build adaptable and accurate models. |
| What is the capital of France? | I don't know. |

France is not in `data.txt`, so the model correctly says it doesn't know.

### 4.4 Start the server

```python
if __name__ == '__main__':
    mcp.run()
```

`mcp.run()` starts the server using **stdio** (standard input and output). It
reads requests from standard input and writes replies to standard output. No
ports and no URLs: the client starts the server as a child process and talks
to it through these two pipes.

> **Important:** never use `print()` inside `server.py`. Standard output is
> the channel for MCP messages, and a stray print breaks the conversation
> between the client and the server.

---

## Part 5: client.py step by step

### 5.1 Tell the client how to start the server

```python
server = StdioServerParameters(
    command=sys.executable,
    args=[SERVER_FILE],
    env=dict(os.environ)
)
```

This is the same as typing `python server.py` in the terminal.

| Setting | Why |
|---------|-----|
| `command=sys.executable` | Uses the same Python that runs `client.py`, so the server sees the same installed packages |
| `args=[SERVER_FILE]` | The full path of `server.py`, so it works from any folder |
| `env=dict(os.environ)` | Passes your environment variables to the server |

The last one is easy to miss. By default, the MCP client passes only a few
basic environment variables. Without this line, `HF_TOKEN` doesn't reach the
server, and loading the embedding model fails with `401 Unauthorized`. We hit
exactly this error while building the project.

### 5.2 Connect and list the tools

```python
async with Client(server) as client:
    tools = await client.list_tools()
    for tool in tools.tools:
        print(f'  - {tool.name}: {tool.description}')
```

`async with Client(server)` starts `server.py` and connects to it. When the
block ends, the server is stopped.

Output:

```
Available tools:
  - search_documents: Search data.txt and return the top k matching text chunks.
  - ask_question: Answer a question using the documents in data.txt (RAG).
```

This is the client reading the menu. We never typed these names in
`client.py`. The client got them from the server.

### 5.3 Call a tool

```python
result = await client.call_tool('ask_question', {'question': question})
print(result.content[0].text)
```

| Part | Meaning |
|------|---------|
| `'ask_question'` | The tool name |
| `{'question': question}` | The inputs. The keys must match the parameter names in `server.py` |
| `result.content[0].text` | The reply. `content` is a list, and our tools return one piece of text |

### 5.4 Why `async` and `await`?

Talking to another process takes time. `await` means "wait for the reply
before moving on". The MCP Python library is built this way, so every client
call needs `await` and must be inside an `async def` function.
`asyncio.run(main())` at the bottom of the file starts that function.

That is all the async you need for this project.

---

## Part 6: One question from start to end

You type: `How is deep learning used in speech recognition?`

| Step | Where | What happens |
|------|-------|--------------|
| 1 | `client.py` | Calls the tool `ask_question` with `{"question": "How is deep learning used in speech recognition?"}` |
| 2 | stdin pipe | The request travels to `server.py` |
| 3 | `server.py` | Runs the `ask_question()` function |
| 4 | `rag.py` | `search()` cleans the question and turns it into 384 numbers |
| 5 | FAISS | Returns the 3 closest chunks out of 44 (positions 10, 42, 28) |
| 6 | `server.py` | Puts the chunks and the question into the prompt |
| 7 | Ollama | `qwen2.5:1.5b` reads the prompt and writes the answer |
| 8 | stdout pipe | The answer travels back to the client |
| 9 | `client.py` | Prints the answer |

---

## Part 7: Full setup and running

### 7.1 Install the Python packages

```bash
pip install -r requirements.txt
```

| Package | Used for |
|---------|----------|
| `mcp` | The MCP server and client (version 2.x) |
| `sentence-transformers` | Turning text into embeddings |
| `faiss-cpu` | The vector database |
| `langchain-text-splitters` | Splitting text into chunks |
| `langchain-ollama` | Talking to the local LLM |

### 7.2 Install Ollama and download the model

Install Ollama from https://ollama.com, then run:

```bash
ollama pull qwen2.5:1.5b
ollama list
```

You should see `qwen2.5:1.5b` in the list.

### 7.3 Test the RAG part alone

```bash
cd MCP_RAG
python rag.py
```

Expected: `Total chunks: 44`, followed by three chunks about machine learning.

### 7.4 Run the client

```bash
python client.py
```

For each question you see two things: the chunks that were found
(`[Retrieved chunks]`) and the final answer (`[Answer]`). Type `exit` to stop.

### 7.5 (Optional) Use the server from Claude

**Claude Code:**

```bash
claude mcp add rag -- python "C:\Users\Administrator\OneDrive\Desktop\Gen_AI_\MCP_RAG\server.py"
```

**Claude Desktop:** open `claude_desktop_config.json` and add:

```json
{
  "mcpServers": {
    "rag": {
      "command": "python",
      "args": ["C:\\Users\\Administrator\\OneDrive\\Desktop\\Gen_AI_\\MCP_RAG\\server.py"]
    }
  }
}
```

Now Claude can call `search_documents` and `ask_question` by itself whenever
a question is about your data. This is the real benefit of MCP: we wrote the
server once, and both our client and Claude use it without any changes.

---

## Part 8: Common errors

| Error | Reason | Fix |
|-------|--------|-----|
| `No module named 'mcp.server.fastmcp'` | You have mcp 2.x. In 1.x the class was `FastMCP`; in 2.x it is `MCPServer`. | Use `from mcp.server.mcpserver import MCPServer` |
| `401 Client Error: Unauthorized` from huggingface.co | `HF_TOKEN` did not reach the server | Keep `env=dict(os.environ)` in `client.py` |
| `Connection refused` on port 11434 | Ollama is not running | Open the Ollama app or run `ollama serve` |
| `model 'qwen2.5:1.5b' not found` | The model is not downloaded | `ollama pull qwen2.5:1.5b` |
| `MCPError: Connection closed` | The server crashed while starting | Run `python server.py` alone and read the error it prints |
| `FileNotFoundError: data.txt` | `data.txt` is missing from the folder | Keep `data.txt` in `MCP_RAG/`, next to `rag.py` |
| Answer sounds wrong | The answer comes from `data.txt`, which is practice text | Check the text in `[Retrieved chunks]`. See [the note about data.txt](#a-note-about-datatxt) |

---

## Part 9: Things to try next

Change one small thing at a time and watch what happens. That is the fastest
way to learn.

1. **Change `k`.** In `ask_question`, change `k=3` to `k=1`, then `k=6`. Does
   the answer get better or worse?
2. **Change the chunk size.** In `rag.py`, try `chunk_size=100` and
   `chunk_size=600`. Run `python rag.py` and watch the chunk count change.
3. **Add your own data.** Add a few lines about yourself to `data.txt`, then
   ask a question about them.
4. **Show the scores.** In `search()`, the `scores` variable is not used.
   Print it to see how close each chunk is to the question.
5. **Add a new tool.** Add this to `server.py`, then call it from `client.py`
   with `await client.call_tool('count_chunks', {})`:

   ```python
   @mcp.tool()
   def count_chunks() -> int:
       """Return how many chunks are stored in the vector database."""
       from rag import chunks
       return len(chunks)
   ```

---

## Key terms

| Term | Simple meaning |
|------|----------------|
| **LLM** | Large Language Model. An AI that reads and writes text, like `qwen2.5` |
| **RAG** | Search your documents first, then let the LLM answer using what was found |
| **Chunk** | A small piece of the document, at most 300 characters here |
| **Embedding** | A list of numbers (384 here) that stands for the meaning of a text |
| **Cosine similarity** | A score from 0 to 1 for how close two meanings are |
| **FAISS** | A fast library for finding the closest embeddings, used as our vector database |
| **Ollama** | A program that runs LLMs on your own computer |
| **MCP** | Model Context Protocol. A standard way for AI apps to find and call tools |
| **MCP server** | The program that offers tools (`server.py`) |
| **MCP client** | The program that uses the tools (`client.py`, Claude) |
| **Tool** | A function on the server that clients can call by name |
| **stdio** | Standard input and output, the pipes the client and server talk through |
| **Decorator** | The `@something` line above a function that adds extra behavior to it |

---

## Quick summary

- **RAG:** search your documents first, then give the matching parts to the
  LLM so it answers from your data.
- **MCP:** a standard menu of tools. The server lists them, and the client
  calls them by name.
- **`rag.py`:** clean, chunk, embed, store in FAISS, search.
- **`server.py`:** `@mcp.tool()` turns a Python function into a tool.
- **`client.py`:** `list_tools()` reads the menu and `call_tool()` uses a
  tool.
