# Chapter 20 — MCP: One Server, Every Client

Part VII · Local & Interop — source: `RAG_MCP/readme.md`
{: .chapter-meta }

> **The one-paragraph version**
> The Model Context Protocol is a standard way for an AI application to discover and call tools. You write a server once; any MCP client — your own script, Claude Desktop, Claude Code, an IDE — can list its tools and call them by name. It replaces the N×M problem (N apps × M tools) with N+M.

## 20.1 The problem MCP solves

Before MCP, every AI app needed custom integration code for every tool:

```text
3 apps × 5 tools = 15 integrations
```

With a protocol:

```text
3 clients + 5 servers = 8 implementations
```

The client asks "what can you do?", receives a machine-readable tool list, and calls tools by name. It does not need to know how the tool works.

```text
Host app (Claude, IDE, your CLI)
   └── MCP client  <--stdio or HTTP-->  MCP server  --> your code / database / API
```

## 20.2 The three primitives

| Primitive | Meaning | Example |
|---|---|---|
| **Tools** | Functions the model can call | `search_documents(query)` |
| **Resources** | Read-only data the client can load | a file, a record |
| **Prompts** | Reusable prompt templates | "review this diff" |

This chapter focuses on tools, which is what the repo implements.

## 20.3 Transports

| Transport | How | Use |
|---|---|---|
| **stdio** | Client spawns the server as a child process; JSON-RPC over stdin/stdout | Local tools, simplest |
| **HTTP/SSE** | Server listens on a URL | Remote, multi-client |

The repo uses stdio. That means:

- The client launches `python server.py`.
- Requests and responses are newline-delimited JSON on stdin/stdout.
- **Nothing else may write to stdout.** A stray `print()` corrupts the protocol stream.

> **Rule of thumb**
> In a stdio MCP server, log to stderr (`print(..., file=sys.stderr)`) or to a file. Never to stdout.

## 20.4 The server

```python
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("RAG Server")

@mcp.tool()
def search_documents(query: str, k: int = 3) -> str:
    """Search data.txt and return the top k matching text chunks."""
    results = search(query, k)
    return "\n\n".join(results)

@mcp.tool()
def ask_question(question: str) -> str:
    """Answer a question using the documents in data.txt (RAG)."""
    context = "\n\n".join(search(question, k=3))
    prompt = f"""Answer using only the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}
"""
    return llm.invoke(prompt).content

if __name__ == "__main__":
    mcp.run()
```

`@mcp.tool()` derives the schema exactly like `@tool` does:

| Source | Schema element |
|---|---|
| Function name | Tool name |
| Docstring | Description shown to the client |
| Type hints | Argument types |
| Defaults | Optional arguments |

The docstring is the model's only guide to *when* to use the tool. Write it for the model, not for a human reader.

> **Version note**
> The README targets MCP 2.x, where the class is `MCPServer` in `mcp.server.mcpserver`. In 1.x the same role was played by `FastMCP`. This is a real breaking change the README documents.

## 20.5 The client

```python
import asyncio, os, sys
from mcp import Client
from mcp.client.stdio import StdioServerParameters

SERVER = os.path.abspath("server.py")

server = StdioServerParameters(
    command=sys.executable,
    args=[SERVER],
    env=dict(os.environ),        # pass HF_TOKEN and friends through
)

async def main():
    async with Client(server) as client:
        tools = await client.list_tools()
        for t in tools.tools:
            print(f"- {t.name}: {t.description}")

        result = await client.call_tool(
            "ask_question",
            {"question": "How is deep learning used in speech recognition?"},
        )
        print(result.content[0].text)

asyncio.run(main())
```

Why each piece:

| Code | Reason |
|---|---|
| `sys.executable` | Same interpreter, same installed packages |
| absolute `SERVER` path | Works from any working directory |
| `env=dict(os.environ)` | Without it, only a minimal environment is passed and `HF_TOKEN` disappears |
| `async with Client(...)` | Starts the server, connects, and shuts it down on exit |
| `result.content[0].text` | Tool results are a list of content blocks |

The environment bug is documented in the repo because it actually happened: the embedding model returned `401 Unauthorized` inside the server while working fine outside it. The server had no token. **MCP servers do not inherit your shell environment by default.**

## 20.6 The round trip

```text
You: "How is deep learning used in speech recognition?"
 1. client.call_tool("ask_question", {"question": ...})
 2. JSON-RPC request -> server.py over stdin
 3. server runs ask_question()
 4. search() normalizes, embeds, queries FAISS -> top 3 chunks
 5. prompt = context + question
 6. Ollama generates the answer
 7. JSON-RPC response -> stdout
 8. client prints result.content[0].text
```

Nine steps, one protocol, and the client never imports `rag.py`.

## 20.7 Registering with other clients

**Claude Code:**

```bash
claude mcp add rag -- python "C:\path\to\server.py"
```

**Claude Desktop** (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "rag": {
      "command": "python",
      "args": ["C:\\path\\to\\server.py"]
    }
  }
}
```

**OpenCode:**

```bash
opencode mcp add rag -- python "C:\path\to\server.py"
opencode mcp list
```

Once registered, the host can call `search_documents` and `ask_question` without any client-side code. That is the payoff: **write once, use everywhere**.

## 20.8 Security

An MCP server is code execution exposed to a model. Treat it accordingly:

- **Trust the server, not the model.** Authorise every destructive action inside the tool.
- **Validate arguments** — the model supplies them.
- **Scope credentials** to the minimum needed.
- **Do not expose filesystem-wide tools** unless the client is trusted.
- **Log calls** with arguments for audit.
- **Prompt injection**: a tool that returns web content can return instructions. The host must treat tool output as data.
- **stdio servers inherit the client's user.** There is no privilege boundary.

> **Rule of thumb**
> If you would not give the tool to a stranger with your laptop, do not expose it over MCP without an authorisation layer.

## 20.9 MCP vs a plugin vs a plain API

| Approach | Who can use it | Coupling |
|---|---|---|
| Plain function | Your code | Tight |
| HTTP API | Any client you write | Medium |
| MCP server | Any MCP host | Loose, standard |
| OpenCode plugin | OpenCode | Loose, in-process |

Use MCP when you want the same tool in multiple AI hosts. Use a plugin when you need deep integration with one host's hooks and state.

## 20.10 What happens without MCP

- Every AI app gets a bespoke integration for the same internal tool.
- Tool schemas drift between apps.
- You cannot try a new assistant without rewriting connectors.
- You expose credentials in every client instead of one server.
- You rebuild the same RAG wrapper five times.

## 20.11 Check yourself

1. What does the client learn from `list_tools()`, and what does it never need to know?
2. Why does `print()` in a stdio server break the protocol?
3. Why did the embedding model fail with 401 inside the server but not outside?
4. Name three authorisation checks a destructive MCP tool must perform itself.
