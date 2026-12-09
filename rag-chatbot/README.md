# RAG Chatbot

A **100% local AI-powered PDF Question Answering chatbot** using **HTML5 / CSS3 / Vanilla JavaScript** on the frontend and **Python + FastAPI**, **Ollama (`llama3.2:3b`)**, **Sentence Transformers (`all-MiniLM-L6-v2`)**, **ChromaDB (persistent)**, and **PyPDF** on the backend.

## Project Structure

```text
rag-chatbot/
├── backend/
│   ├── config.py           # Model, chunking, and path configuration
│   ├── pdf_processor.py    # PyPDF validation & page text extraction
│   ├── rag_service.py      # Chunking, embeddings, ChromaDB & Ollama RAG logic
│   ├── main.py             # FastAPI endpoints & static frontend serving
│   └── requirements.txt    # Backend Python dependencies
├── data/
│   ├── uploads/            # Uploaded PDFs (auto-created)
│   └── chroma_db/          # Persistent ChromaDB vector store (auto-created)
├── frontend/
│   ├── index.html          # Semantic application layout
│   ├── style.css           # Dark theme, responsive grid, components
│   ├── script.js           # Frontend API integration & chat interactions
│   └── assets/
│       └── logo.svg        # Application brand mark
└── README.md
```

## Windows CMD Setup & Launch Instructions

### 1. Ensure Ollama and `llama3.2:3b` Are Installed
Open Windows Command Prompt (**CMD**) and run:

```cmd
ollama pull llama3.2:3b
ollama list
```

*(Make sure Ollama is running in the background at `http://localhost:11434`.)*

### 2. Install Frontend Packages (`marked` & `dompurify`)
From the `rag-chatbot\frontend` directory in **CMD**:

```cmd
cd rag-chatbot\frontend
npm install
```

### 3. Create Virtual Environment & Install Backend Dependencies
From the `rag-chatbot\backend` directory in **CMD**:

```cmd
cd rag-chatbot\backend
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

### 3. Run the Application
With `.venv` activated inside `rag-chatbot\backend`:

```cmd
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Open **http://127.0.0.1:8000** in your browser. FastAPI serves both the REST API (`/api/health`, `/api/upload`, `/api/document`, `/api/chat`, `/api/provider/*`) and the frontend UI.

*(Optional: If you prefer serving `frontend\` separately with `python -m http.server 5500`, the frontend automatically targets `http://127.0.0.1:8000` via CORS.)*

---

## Dual Inference Mode: Local Ollama or API Key

In **Settings** (gear icon), you can switch between:
- **Local Ollama** — 100% offline inference using your local Ollama service (`llama3.2:3b` or any pulled model).
- **API Key (Auto-Detect)** — Paste any supported API key. The backend automatically detects the platform, fetches and records available chat models, and stores the key **encrypted locally** (`rag-chatbot/data/provider_config.json`, gitignored). Once saved, the raw key is never shown in the UI or API responses.

### Free API Option: NVIDIA NIM (`build.nvidia.com`)

If your PC is slow with local models or you want a free hosted model:

1. Go to **https://build.nvidia.com/models** and sign in with a free NVIDIA account.
2. Pick a free model (e.g. `meta/llama-3.3-70b-instruct` or `meta/llama-3.1-8b-instruct`) and click **Get API Key** to generate an `nvapi-...` key.
3. In the RAG Chatbot UI, open **Settings** → **API Key (Auto-Detect)**.
4. Paste your `nvapi-...` key and click **Save & Detect Models**.
5. The app auto-detects **NVIDIA NIM**, records the available models, and lets you switch models anytime from the **Auto-Recorded Models** dropdown.

### Supported Auto-Detected Platforms (10+)

| Platform | Key Prefix |
| :--- | :--- |
| **OpenAI** | `sk-proj-`, `sk-svcacct-`, `sk-` |
| **Anthropic** | `sk-ant-` |
| **Google Gemini** | `AIza` |
| **Groq** | `gsk_` |
| **OpenRouter** | `sk-or-` |
| **Hugging Face** | `hf_` |
| **xAI (Grok)** | `xai-` |
| **Perplexity** | `pplx-` |
| **Cerebras** | `csk-` |
| **NVIDIA NIM** | `nvapi-` |
| **Together AI** | `tgp_v1_` |
| **DeepSeek** | `sk-` *(auto-fallback or manual)* |
