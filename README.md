<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&height=200&color=0:05070D,50:0B1220,100:22D3EE&text=GEN AI LAB -- MADHAVAN C.&fontSize=44&fontColor=FFFFFF&fontAlignY=38&desc=LangChain,RAG,LLMs,Agents&descSize=12&descAlignY=60&descColor=BAE6FD" width="100%" alt="Gen AI Lab banner"/>

**A collection of hands-on Generative AI projects and notebooks.**

</div>

<br/>

## 📋 Overview

`Gen_AI` is a curated repository of ** hands-on Generative AI notebooks and projects** built while studying and experimenting with large language models, retrieval-augmented generation, agents, and related tooling. Each directory contains a focused exploration with notebooks, data, and scripts that can be run independently.

This is **not** a production-grade product -- it is a learning portfolio. Every notebook was executed and tested locally. Captured screenshots and executed outputs are included where applicable.

---


## 📁 Repository Structure

```text
Gen_AI/
├── .gitignore                     # Git ignore rules
├── check.txt                      # Quick smoke-test script
├── python_.ipynb                  # Core Python bootstrap notebook
│
├── Agents/                        # LangChain agents
│   └── agent.ipynb                # Agentic workflow with tool use
│
├── Chatgpt_terminal/              # Task-running scripts
│   ├── task.py                    # Base task runner
│   └── task_agent.py              # Agent task dispatcher
│
├── chunking/                      # Text chunking experiments
│
├── Embeddings/                    # Vector embeddings + FAISS
│   ├── Embedding_models/          # Model comparison notebooks
│   ├── Faiss_db/                  # FAISS vector store setup
│   ├── mini_project.ipynb         # End-to-end embedding project
│   └── spam.csv                   # Sample dataset for embedding demo
│
├── Final_Project/                 # Capstone project
│   └── money_mentor_final_project.ipynb  # Finance-oriented LLM assistant
│
├── GEMINI_LLM/                    # Google Gemini integration
│   └── llm.ipynb                  # Gemini API notebook
│
├── LCEL/                          # LangChain Expression Language
│   ├── parallel_lcel.ipynb        # Parallel chain execution
│   ├── Task1_LCEL.ipynb           # LCEL basics
│   ├── Task2.ipynb                # LCEL advanced
│   ├── template.ipynb             # Reusable template
│   ├── data.txt                   # Sample data for LCEL demos
│   └── RaghuNaik_Fresher_Resume.pdf  # Included reference doc
│
├── LLM/                           # HuggingFace LLMs
│   └── huggingface.ipynb          # Local HuggingFace model notebook
│
├── Memory/                        # Chat message history
│   └── memory.ipynb               # Session memory with LangChain
│
├── Ollama/                        # Local LLM testing
│   ├── test.ipynb                 # Ollama baseline test
│   └── test copy.ipynb            # Ollama test variant
│
├── Pydantic/                      # Data validation
│
├── RAG/                           # Retrieval-Augmented Generation
│   ├── rag_architecture.ipynb     # Full RAG pipeline notebook
│   ├── rag_architecture 2.ipynb   # Enhanced RAG variant
│   └── data.txt                   # Retrieval dataset
│
├── Text_normalization/            # Text preprocessing
│
└── Text_Normalization_Chunking/   # Normalization + chunking pipeline
```

## Quick Start

Most notebooks require only Jupyter and the Python packages listed in each notebook's top cells. A full install:

 ```powershell
# Clone and enter the repo
git clone https://github.com/Madhavan0409/Gen_AI.git
cd Gen_AI

# Create a Python environment (recommended)
python -m venv .venv
.\.venv\Scripts\activate.py

# Install core dependencies
pip install -q langchain langchain-openai langchain-google-genai \
               chroma faiss-cpu sentence-transformers \
               google-genai pydantic tqdm

# Launch JupyterLab
jupyter lab --no-browser --port 8888 --ServerApp.token=""

# Open http://localhost:8888/lab
# Then navigate to any .ipynb file to run it
```

> Tip: Each notebook's first cell typically contains import statements and pip install magics for its specific dependencies. You can run !pip install -q <package> from within any notebook.

## 🧠 Featured Explorations

| Directory | Focus | Key Notebook |
|---|---|---|
| **RAG** | End-to-end Retrieval-Augmented Generation | `rag_architecture.ipynb` — Vector store, retriever, QA chain with source citations |
| **Embeddings** | Text → Vector conversion | `mini_project.ipynb` — Embedding models comparison, FAISS index build, similarity search |
| **Agents** | Tool-use agentic workflow | `agent.ipynb` — LangChain agent with custom tool execution |
| **LLM** | Local model experimentation | `huggingface.ipynb` — HuggingFace transformers pipeline |
| **Gemini** | Google's Gemini API | `llm.ipynb` — Gemini 1.5 Flash integration |
| **Ollama** | Local Llama3/Codellama via Ollama | `test.ipynb` — Ollama API integration |
| **LCEL** | LangChain Expression Language | `parallel_lcel.ipynb` — Parallel chain execution, output passthrough |
| **Memory** | Conversation state management | `memory.ipynb` — `RunnableWithMessageHistory` with in-memory store |
| **Final Project** | Applied AI assistant | `money_mentor_final_project.ipynb` — Finance-themed LLM with prompt design |
| **chunking / Normalization** | Text preprocessing | `Text_Normalization_Chunking/` — Normalize then chunk strategies |
## 📸 Demo Screenshots

Below are captured screenshots from running notebooks. Each shows the notebook interface with executed outputs.

| Notebook / Section | Screenshot |
|---|---|
| **RAG Architecture** | ![](docs/screenshots/rag_architecture.png) |
| **Embeddings + FAISS** | ![](docs/screenshots/embeddings_faiss.png) |
| **Gemini LLM** | ![](docs/screenshots/gemini_llm.png) |
| **Agents** | ![](docs/screenshots/agents.png) |
| **LCEL Parallel** | ![](docs/screenshots/lcel_parallel.png) |
| **HuggingFace Local** | ![](docs/screenshots/huggingface.png) |

> 📁 Screenshots are stored in `docs/screenshots/` and were captured at 2× device scale. They render in the README via relative GitHub raw URLs.

## 🛠️ Technology Stack

| Category | Tools / Libraries |
|---|---|
| **LLM APIs** | OpenAI `gpt-4o`, Google `gemini-1.5-flash`, Ollama local models, HuggingFace transformers |
| **Framework** | LangChain (core), LangChain Expression Language (LCEL) |
| **Vector Store** | FAISS, Chroma (implied) |
| **Embeddings** | Sentence-Transformers, OpenAI embeddings, Google embeddings |
| **Notebooks** | JupyterLab, IPython |
| **Data** | CSV, TXT, PDF reference docs |
| **Validation** | Pydantic |

## ⚠️ Limitations & Notes

- **No production deployment** — this is a learning repo; each notebook should be vetted for security before running with real data or API keys.
- **API keys required** — Google Gemini, OpenAI, and Ollama endpoints need valid keys/env vars. Never commit real keys.
- **Model dependencies** — Some notebooks (Ollama, HuggingFace) require local model binaries not included in this repo.
- **Data provenance** — `spam.csv`, `data.txt`, and other data files are sample/demonstration data only.
- **Jupyter-specific** — All work is notebook-centric; scripts in `Chatgpt_terminal/` are standalone Python files.
- **No CI/CD** — There are no GitHub Actions or automated test pipelines configured.

## 📬 Let's Connect

**GitHub:** [@Madhavan0409](https://github.com/Madhavan0409)
**Portfolio:** [AI_portfolio](https://github.com/Madhavan0409/AI_portfolio)
**LinkedIn:** [madhavan-c](https://www.linkedin.com/in/madhavan-c-a3b7b22b2/)

--- 
<div align="center">

**Built with Jupyter, LangChain, and a lot of curiosity.**

</div>

