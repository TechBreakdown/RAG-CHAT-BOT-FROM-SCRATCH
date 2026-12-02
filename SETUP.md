# Day 1 Setup Guide — Local AI PDF RAG Chatbot

This guide walks you through everything you need to install and verify on **Day 1** before running the RAG PDF Question Answering Chatbot on a **Windows laptop (16 GB RAM + NVIDIA MX-series GPU)**.

- **Repository:** [TechBreakdown/RAG-CHAT-BOT-FROM-SCRATCH](https://github.com/TechBreakdown/RAG-CHAT-BOT-FROM-SCRATCH)
- **Architecture & Requirements:** See [PRD.md](./PRD.md)

---

## 1. System Prerequisites & Official Download Links

Install these core tools first:

| Tool | Purpose | Recommended Version | Official Link |
| :--- | :--- | :--- | :--- |
| **Python** | Core programming language for the RAG app | Python **3.11** (3.10–3.12 supported) | [python.org/downloads](https://www.python.org/downloads/) |
| **Ollama** | Runs lightweight local LLMs offline (`localhost:11434`) | Latest Windows installer | [ollama.com/download](https://ollama.com/download) |
| **Git for Windows** | Version control & cloning the repo | Latest | [git-scm.com/download/win](https://git-scm.com/download/win) |
| **NVIDIA Graphics Driver** | Lets Ollama offload layers to your MX-series GPU | Latest Game Ready / Studio Driver | [nvidia.com/Download](https://www.nvidia.com/Download/index.aspx) |
| **Google Antigravity** | AI development environment / IDE | Installed | *(Active workspace)* |

> **Important Python Install Tip (Windows):**  
> During the Python installer wizard, **check "Add python.exe to PATH"** on the first screen before clicking **Install Now**.

---

## 2. Verify Tools in PowerShell

Open PowerShell (or your terminal in Google Antigravity) and verify Python, Git, and Ollama are installed:

```powershell
python --version
git --version
ollama --version
```

*(Optional)* Check your NVIDIA MX-series GPU driver status:

```powershell
nvidia-smi
```

---

## 3. Install & Pull the Lightweight Local LLM (Ollama)

Because NVIDIA MX-series laptop GPUs typically have **2–4 GB VRAM** and your laptop has **16 GB system RAM**, use a **3B 4-bit quantized model** rather than heavy 7B/8B models:

### Primary Recommended Model (`llama3.2:3b` — ~2.0 GB)
```powershell
ollama pull llama3.2:3b
```
- Model page: [ollama.com/library/llama3.2](https://ollama.com/library/llama3.2)

### Optional Alternatives
- **Best factual/structured Q&A alternative (`qwen2.5:3b` — ~1.9 GB):**
  ```powershell
  ollama pull qwen2.5:3b
  ```
  Model page: [ollama.com/library/qwen2.5](https://ollama.com/library/qwen2.5)
- **Ultra-light fallback (`llama3.2:1b` — ~1.3 GB)** if multitasking heavily on 16 GB RAM:
  ```powershell
  ollama pull llama3.2:1b
  ```

### Verify Ollama Is Running & Model Is Ready
```powershell
ollama list
```
You should see `llama3.2:3b` in the list. You can also test a quick prompt:
```powershell
ollama run llama3.2:3b "Say hello in one sentence."
```

---

## 4. Set Up Python Virtual Environment

Keeping project dependencies inside a `.venv` folder prevents conflicts with other Python projects on your machine.

1. Clone or navigate to your project folder:
   ```powershell
   git clone https://github.com/TechBreakdown/RAG-CHAT-BOT-FROM-SCRATCH.git
   cd RAG-CHAT-BOT-FROM-SCRATCH
   ```
2. Create a virtual environment:
   ```powershell
   python -m venv .venv
   ```
3. Activate the virtual environment (PowerShell):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once, then retry.)*
4. Upgrade `pip`:
   ```powershell
   python -m pip install --upgrade pip
   ```

---

## 5. Python Libraries to Install (with Official Links)

Once `requirements.txt` is created in Milestone 1, all Python packages will install via `pip install -r requirements.txt`. Below is the complete list of packages and what each one does:

| Package | Role in Project | Official Link |
| :--- | :--- | :--- |
| **`streamlit`** | Web chat UI & PDF uploader | [docs.streamlit.io](https://docs.streamlit.io/) |
| **`langchain`** | Core RAG orchestration & prompt templates | [python.langchain.com](https://python.langchain.com/) |
| **`langchain-community`** | Community integrations & document loaders | [pypi.org/project/langchain-community](https://pypi.org/project/langchain-community/) |
| **`langchain-text-splitters`** | `RecursiveCharacterTextSplitter` for chunking | [pypi.org/project/langchain-text-splitters](https://pypi.org/project/langchain-text-splitters/) |
| **`langchain-huggingface`** | Connects LangChain to HuggingFace embeddings | [pypi.org/project/langchain-huggingface](https://pypi.org/project/langchain-huggingface/) |
| **`langchain-ollama`** | Connects LangChain to local Ollama (`ChatOllama`) | [pypi.org/project/langchain-ollama](https://pypi.org/project/langchain-ollama/) |
| **`langchain-chroma`** | Connects LangChain to ChromaDB | [pypi.org/project/langchain-chroma](https://pypi.org/project/langchain-chroma/) |
| **`sentence-transformers`** | Runs `all-MiniLM-L6-v2` embeddings locally on CPU | [sbert.net](https://www.sbert.net/) |
| **`chromadb`** | Local embedded vector database | [docs.trychroma.com](https://docs.trychroma.com/) |
| **`pypdf`** | Pure-Python PDF text & page metadata extraction | [pypi.org/project/pypdf](https://pypi.org/project/pypdf/) |
| **`pytest`** | Unit & pipeline testing framework | [docs.pytest.org](https://docs.pytest.org/) |

### Direct Install Command (Inside Activated `.venv`)
```powershell
pip install streamlit langchain langchain-community langchain-text-splitters langchain-huggingface langchain-ollama langchain-chroma sentence-transformers chromadb pypdf pytest
```

---

## 6. Embedding Model (Downloaded Automatically on First Run)

- **Model:** `sentence-transformers/all-MiniLM-L6-v2` (~80–90 MB, 384-dimensional vectors)
- **Model Card:** [huggingface.co/sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- **How it works:** On the first run, `sentence-transformers` automatically downloads and caches this model locally on your machine. After that, the entire RAG pipeline works **100% offline**.
- **Hardware note:** Configured to run on **CPU** (`device="cpu"`) so it uses only ~300–400 MB RAM and leaves your NVIDIA MX-series GPU VRAM free for Ollama.

---

## 7. Day 1 Readiness Checklist

- [ ] Python 3.10–3.12 installed and `python --version` works
- [ ] Ollama installed and `ollama pull llama3.2:3b` completed
- [ ] Virtual environment `.venv` created and activated
- [ ] Python packages installed cleanly inside `.venv`
- [ ] Ready to run `streamlit run app.py` once implementation begins
