# AI-Powered PDF Question Answering Chatbot (RAG)

A **privacy-first Retrieval-Augmented Generation (RAG) chatbot** built with **FastAPI**, **ChromaDB**, **Sentence Transformers**, **PyPDF**, and a clean dark **HTML5 / CSS3 / Vanilla JavaScript** UI. Upload PDF documents and ask questions with grounded answers and verifiable page citations — using either **100% local Ollama** or a **locally encrypted API key** with automatic platform detection across 10+ AI providers (including free-tier **NVIDIA NIM**).

---

## Project Index

| Document | Description | Link |
| :--- | :--- | :--- |
| **App Setup & Usage** | Quick start, dual-mode provider setup, and NVIDIA NIM free API guide. | [rag-chatbot/README.md](./rag-chatbot/README.md) |
| **Product Requirements Document** | Architecture, requirements, hardware budget, UI wireframe, and milestones. | [PRD.md](./PRD.md) |
| **Day 1 Setup Guide** | Environment & tooling installation guide for Windows. | [SETUP.md](./SETUP.md) |

---

## Key Features (v2 — Dual Inference Mode)

- **Two Inference Modes in Settings**:
  1. **Local Ollama**: 100% offline inference using your local Ollama server (`llama3.2:3b` or any pulled model).
  2. **API Key (Auto-Detect)**: Paste any supported API key — the backend automatically detects the platform, fetches & records available chat models, and stores the key **encrypted locally** (`rag-chatbot/data/provider_config.json`, gitignored). Once saved, the raw key is never shown in the UI or returned by the API.
- **10+ Auto-Detected Platforms**: OpenAI, Anthropic, Google Gemini, Groq, OpenRouter, Hugging Face, xAI (Grok), Perplexity, Cerebras, NVIDIA NIM, Together AI, and DeepSeek.
- **Free Hosted Option (NVIDIA NIM)**: Get a free `nvapi-...` key and free-tier models from [build.nvidia.com/models](https://build.nvidia.com/models).
- **Local Embeddings & Vector Store**: PDFs are chunked and embedded locally on CPU (`sentence-transformers/all-MiniLM-L6-v2`) into persistent **ChromaDB** (`rag-chatbot/data/chroma_db`).

---

## Repository Structure

```text
RAG-CHAT-BOT-FROM-SCRATCH/
├── README.md                         # Project overview & quick start
├── PRD.md                            # Product Requirements Document
├── SETUP.md                          # Day 1 environment setup guide
└── rag-chatbot/
    ├── README.md                     # App-specific setup & API mode guide
    ├── backend/
    │   ├── config.py                 # Model, chunking, and path configuration
    │   ├── main.py                   # FastAPI REST API & static frontend serving
    │   ├── pdf_processor.py          # PyPDF validation & page text extraction
    │   ├── provider_service.py       # Platform auto-detection, local encryption & model recording
    │   ├── rag_service.py            # Chunking, ChromaDB retrieval, Ollama & API Q&A
    │   ├── test_provider_service.py  # Unit tests for provider detection & key security
    │   └── requirements.txt          # Backend Python dependencies
    ├── frontend/
    │   ├── index.html                # Chat UI & Settings modal
    │   ├── style.css                 # Dark theme & responsive layout
    │   ├── script.js                 # Frontend state, upload, chat & provider controls
    │   └── package.json              # marked & dompurify dependencies
    └── data/                         # Local runtime uploads, ChromaDB & encrypted key (gitignored)
```

---

## Quick Start

### 1. Install Frontend & Backend Dependencies

```cmd
cd rag-chatbot\frontend
npm install

cd ..\backend
pip install -r requirements.txt
```

### 2. Run the App

```cmd
cd rag-chatbot\backend
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Open **http://127.0.0.1:8000** in your browser.

### 3. Choose Local Ollama or Free NVIDIA NIM API

- **Local Ollama**: Run `ollama pull llama3.2:3b` and ensure Ollama is running at `http://localhost:11434`.
- **Free API (NVIDIA NIM)**:
  1. Visit [https://build.nvidia.com/models](https://build.nvidia.com/models), sign in, and click **Get API Key** (`nvapi-...`).
  2. In the app, open **Settings** → **API Key (Auto-Detect)** → paste your key → **Save & Detect Models**.
  3. Pick any auto-recorded free model (e.g. `meta/llama-3.3-70b-instruct` or `meta/llama-3.1-8b-instruct`).

---

## REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Backend, Ollama, active provider, and indexed PDF status |
| `POST` | `/api/upload` | Upload, chunk, embed, and index a PDF |
| `DELETE` | `/api/document` | Clear the currently indexed PDF from ChromaDB |
| `POST` | `/api/chat` | Ask a question against the indexed PDF |
| `GET` | `/api/provider` | Get active mode, masked key info, and recorded models |
| `POST` | `/api/provider/api-key` | Auto-detect platform, record models, and encrypt key locally |
| `POST` | `/api/provider/mode` | Switch between `ollama` and `api` or change active model |
| `POST` | `/api/provider/refresh-models` | Re-fetch models for the saved API key |
| `DELETE` | `/api/provider/api-key` | Delete the stored API key and revert to Ollama |

---

## Running Tests

```cmd
python -m pytest rag-chatbot/backend/test_provider_service.py -v
```
