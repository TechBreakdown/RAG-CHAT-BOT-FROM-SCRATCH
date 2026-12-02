# AI-Powered PDF Question Answering Chatbot (RAG)

A **100% local, privacy-preserving Retrieval-Augmented Generation (RAG) chatbot** built with Python, LangChain, Ollama, HuggingFace Sentence Transformers, ChromaDB, and Streamlit. Upload PDF documents and ask natural-language questions to receive grounded answers with verifiable page citations—without paid API keys or cloud uploads.

---

## Project Index

| Document | Description | Link |
| :--- | :--- | :--- |
| **Product Requirements Document** | Complete architecture, FR-01 to FR-10, hardware budget (16 GB RAM + NVIDIA MX GPU), UI wireframe, testing strategy, and milestones. | [PRD.md](./PRD.md) |
| **Day 1 Setup Guide** | Step-by-step installation guide with official links for Python, Ollama (`llama3.2:3b`), virtual environment, and Python libraries. | [SETUP.md](./SETUP.md) |

---

## Current Project Status

- [x] **Planning & Architecture:** Complete PRD documented in [PRD.md](./PRD.md)
- [x] **Environment & Tooling Guide:** Day 1 setup documented in [SETUP.md](./SETUP.md)
- [ ] **Implementation (Milestones 1–6):** Pending PRD approval

---

## How It Works (RAG Pipeline)

```text
PDF Upload → Text Extraction → Chunking → Embeddings → ChromaDB
                                                          ↓
Final Answer ← Ollama LLM ← Context Retrieval ← Similarity Search ← User Query
```

1. **Ingestion:** Uploaded PDFs are parsed page-by-page (`pypdf`), split into overlapping chunks (`RecursiveCharacterTextSplitter`), embedded locally on CPU (`all-MiniLM-L6-v2`), and stored in **ChromaDB** with page metadata.
2. **Question Answering:** User queries are embedded and matched against ChromaDB via semantic similarity search; top relevant chunks are passed to a lightweight local **Ollama** model (`llama3.2:3b`) with strict context-only grounding rules and page citations.

---

## Technology Stack (Optimized for 16 GB RAM + NVIDIA MX-Series GPU)

| Layer | Technology | Choice / Role |
| :--- | :--- | :--- |
| **Language** | Python (3.10–3.12) | Core application runtime |
| **LLM Runtime** | Ollama | Local inference server (`localhost:11434`) |
| **LLM** | `llama3.2:3b` *(alt: `qwen2.5:3b`, `llama3.2:1b`)* | Lightweight 4-bit quantized model suited for 2–4 GB MX VRAM + 16 GB RAM |
| **Embeddings** | HuggingFace Sentence Transformers | `sentence-transformers/all-MiniLM-L6-v2` running on CPU |
| **Vector Database** | ChromaDB | Embedded local vector & metadata store |
| **RAG Framework** | LangChain | Loaders, text splitters, retrievers, and prompt orchestration |
| **Frontend UI** | Streamlit | Interactive PDF upload, status tracking, chat UI, and source citations |
| **PDF Parser** | `pypdf` | Lightweight page-level text and metadata extraction |

---

## Planned Repository Structure

```text
RAG-CHAT-BOT-FROM-SCRATCH/
├── README.md               # Main repository index & overview
├── PRD.md                  # Product Requirements Document
├── SETUP.md                # Day 1 installation & setup guide
├── app.py                  # Streamlit chat & upload interface
├── config.py               # Centralized model, chunking, and prompt config
├── pdf_processor.py        # PDF validation & page-by-page text extraction
├── text_splitter.py        # Overlapping semantic text chunking
├── embeddings.py           # Local Sentence Transformer embeddings (CPU)
├── vector_store.py         # ChromaDB indexing & reset management
├── retriever.py            # Top-K similarity search & source formatting
├── llm.py                  # Ollama client, health checks & grounded prompting
├── rag_pipeline.py         # End-to-end ingestion & Q&A orchestration
├── requirements.txt        # Python dependencies
└── tests/                  # Automated unit & pipeline tests (pytest)
```

---

## Quick Start (Day 1)

Follow [SETUP.md](./SETUP.md) for full installation steps with official links:

```powershell
git clone https://github.com/TechBreakdown/RAG-CHAT-BOT-FROM-SCRATCH.git
cd RAG-CHAT-BOT-FROM-SCRATCH
ollama pull llama3.2:3b
```
