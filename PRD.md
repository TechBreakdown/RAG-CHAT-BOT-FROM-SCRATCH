# Product Requirements Document (PRD)
## AI-Powered PDF Question Answering Chatbot using RAG

| Field | Details |
| :--- | :--- |
| **Project Name** | Local AI-Powered PDF Question Answering Chatbot (RAG) |
| **Repository** | `https://github.com/TechBreakdown/RAG-CHAT-BOT-FROM-SCRATCH.git` |
| **Document Status** | Draft — Awaiting User Approval |
| **Author** | Senior AI Engineer, Software Architect & Technical Product Manager |
| **Target Hardware** | Laptop with 16 GB System RAM and NVIDIA MX-Series GPU (typically 2–4 GB VRAM) |
| **Development Environment** | Google Antigravity |
| **Core Stack** | Python, Ollama, HuggingFace Sentence Transformers, ChromaDB, LangChain, Streamlit |

---

## 1. Project Overview

This project is a **100% local, privacy-preserving AI chatbot** that lets users upload PDF documents and ask natural-language questions about their contents through a simple web interface.

Instead of sending private files to paid cloud APIs, the application uses **Retrieval-Augmented Generation (RAG)** running entirely on the user's laptop:
1. It reads and splits uploaded PDFs into small, meaningful text chunks.
2. It converts those chunks into mathematical representations (**embeddings**) and stores them locally in **ChromaDB**.
3. When the user asks a question, it finds the most relevant chunks and sends *only those excerpts* plus the question to a lightweight local **Ollama** Large Language Model (LLM).
4. The LLM writes a clear, grounded answer and displays **source references (PDF filename and page numbers)** in a **Streamlit** chat interface.

The codebase is intentionally designed to be **modular, beginner-friendly, and lightweight**, so it runs smoothly within a **16 GB RAM** and **NVIDIA MX-series GPU** resource budget while teaching clean RAG software architecture.

---

## 2. Problem Statement

People frequently work with dense PDF documents—such as textbooks, lecture notes, research papers, technical manuals, policies, and reports—and face three everyday challenges:

1. **Keyword Search (`Ctrl+F`) Falls Short:** Traditional search only matches exact words. If a user asks *"What are the cancellation penalties?"* but the PDF uses the phrase *"early termination fee,"* keyword search misses the answer.
2. **Cloud AI Tools Have Cost & Privacy Trade-offs:** Uploading confidential or personal PDFs to external AI services introduces privacy risks, file-size limits, usage caps, or recurring API fees.
3. **Heavy Local AI Tutorials Crash Modest Hardware:** Many RAG examples assume cloud GPUs or 32–64 GB of RAM with large 7B–70B parameter models, which causes severe slowdowns or out-of-memory crashes on a standard 16 GB RAM laptop with an entry-level MX-series GPU.

**Solution:** A local RAG application tailored to lightweight open-weight models and CPU-friendly embeddings, giving users fast, accurate, cited answers directly from their own PDFs at zero ongoing cost.

---

## 3. Project Objectives

| Objective ID | Objective | Success Indicator |
| :--- | :--- | :--- |
| **OBJ-01** | Enable frictionless local PDF ingestion | Users can upload a valid PDF via the browser UI, extract text with page numbers, and index it into ChromaDB in seconds. |
| **OBJ-02** | Deliver accurate, semantic Q&A | The retriever surfaces relevant chunks even when question wording differs from the exact PDF wording. |
| **OBJ-03** | Prevent LLM hallucinations | Answers are strictly grounded in retrieved PDF chunks; unsupported questions receive a clear *"not found in the document"* response. |
| **OBJ-04** | Provide transparent source attribution | Every AI answer includes the source PDF name and exact page number(s) used to generate it. |
| **OBJ-05** | Operate reliably on modest laptop hardware | Peak memory usage fits comfortably inside 16 GB RAM without freezing Windows, the IDE, or the browser. |
| **OBJ-06** | Maintain beginner-friendly modularity | Each pipeline stage lives in its own cleanly separated Python module with clear configuration and readable code. |

---

## 4. Target Users

| Persona | Description | Primary Needs |
| :--- | :--- | :--- |
| **Students & Researchers** | Individuals studying lecture notes, textbooks, and academic PDFs. | Quick concept explanations, page citations for verification, and offline study without subscription fees. |
| **Beginner AI / Python Developers** | Learners building their first end-to-end RAG project inside Google Antigravity. | Clean, modular Python files (`pdf_processor.py`, `retriever.py`, etc.), minimal magic, and clear explanations of every component. |
| **Privacy-Conscious Professionals** | Users reviewing contracts, handbooks, resumes, or financial PDFs locally. | Guarantee that documents never leave their local machine and answers cite exact source pages. |

---

## 5. Scope Distinction: Mandatory (MVP) vs. Optional Enhancements

To keep the initial build focused, reliable, and beginner-friendly, features are explicitly separated into **Mandatory (MVP)** and **Optional (Post-MVP Enhancements)**:

| Category | Mandatory (MVP — Build First) | Optional (Enhancements — Phase 2+) |
| :--- | :--- | :--- |
| **Document Upload** | Upload and process PDF files via Streamlit; replace or reset current document index cleanly. | Upload & query multiple PDFs simultaneously with per-file delete/filter controls. |
| **PDF Extraction** | Extract digital text page-by-page (`pypdf`) with filename + page number metadata; detect empty/scanned/corrupt PDFs. | OCR pipeline (`Tesseract`) for scanned image-only PDFs; table/layout-aware parsing (`PyMuPDF`). |
| **Chunking** | `RecursiveCharacterTextSplitter` with defaults defined in `config.py` (e.g., `800` chars, `150` overlap). | Sidebar sliders allowing users to tune chunk size and overlap dynamically in the UI. |
| **Embeddings & Vector Store** | Local `all-MiniLM-L6-v2` embeddings on CPU + ChromaDB storage with duplicate-file guard. | Persistent multi-session library switcher; hybrid search (BM25 + dense vectors) or re-ranking. |
| **LLM & Prompting** | Local Ollama (`llama3.2:3b` default) with strict grounding system prompt and single-turn context retrieval. | Streaming token output (`st.write_stream`), conversational follow-up query rewriting, UI model selector. |
| **UI & Citations** | Clean chat UI, processing status feedback, source references (filename + page numbers + expandable snippet), Clear Chat button. | Export chat history to Markdown, clickable highlight previews, dark/light theme presets. |

---

## 6. Functional Requirements

### FR-01: PDF Upload *(Mandatory)*
- **Description:** The system shall allow users to upload `.pdf` files through the Streamlit interface.
- **Details & Acceptance Criteria:**
  - Accepts PDF files via `st.file_uploader(type=["pdf"])`.
  - Validates file extension and non-zero file size before processing.
  - Enforces a configurable maximum file size limit (default e.g., 50 MB in `config.py`) to protect 16 GB RAM systems from browser/memory overload.
  - Supports replacing the active document or clearing the uploaded document cleanly.
  - *(Optional Enhancement)* Support uploading multiple PDFs in a single batch (`accept_multiple_files=True`).

### FR-02: PDF Processing *(Mandatory)*
- **Description:** The system shall extract readable text and structural metadata from uploaded PDF documents.
- **Details & Acceptance Criteria:**
  - Reads the PDF page-by-page and retains `source` (original filename) and `page` (1-indexed human-readable page number) metadata for every page.
  - Strips excessive whitespace/null artifacts without altering meaning.
  - Skips blank pages gracefully while warning the user if **no** extractable text exists across the entire PDF (e.g., scanned image-only PDF).
  - Catches corrupted or password-protected PDF errors without crashing the app.

### FR-03: Text Chunking *(Mandatory)*
- **Description:** The system shall split extracted page text into overlapping chunks optimized for semantic retrieval and small-LLM context windows.
- **Details & Acceptance Criteria:**
  - Uses LangChain's `RecursiveCharacterTextSplitter` splitting cleanly along paragraphs, lines, and sentences before breaking words.
  - Reads `CHUNK_SIZE` (recommended default: `800` characters) and `CHUNK_OVERLAP` (recommended default: `150` characters) from `config.py`.
  - Preserves original `source` and `page` metadata on every resulting chunk, plus adds a `chunk_index` identifier.
  - *(Optional Enhancement)* Expose `chunk_size` and `chunk_overlap` sliders in an "Advanced Settings" sidebar section.

### FR-04: Embeddings Generation *(Mandatory)*
- **Description:** The system shall convert text chunks and user queries into dense numerical vectors locally.
- **Details & Acceptance Criteria:**
  - Uses HuggingFace Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2` by default) wrapped with LangChain's `HuggingFaceEmbeddings`.
  - Runs embedding inference on **CPU** by default (`device="cpu"`) so it never competes with Ollama for the MX-series GPU's limited 2–4 GB VRAM.
  - Caches the loaded embedding model across Streamlit reruns (`@st.cache_resource`) so it is loaded into RAM only once per app launch.

### FR-05: Vector Storage *(Mandatory)*
- **Description:** The system shall store text chunks, vector embeddings, and metadata in ChromaDB.
- **Details & Acceptance Criteria:**
  - Stores chunks in a local ChromaDB collection (`./chroma_db` or configurable path in `config.py`).
  - Prevents duplicate indexing if the same PDF is processed repeatedly (via document hash check or resetting the active collection before indexing).
  - Provides a method to clear/reset the vector store when the user wants to upload a new document or reset their session.

### FR-06: Question Processing *(Mandatory)*
- **Description:** The system shall accept natural-language questions from the user and prepare them for retrieval.
- **Details & Acceptance Criteria:**
  - Provides a chat input field (`st.chat_input`) where users type natural-language questions.
  - Rejects empty or whitespace-only questions gracefully without invoking the vector DB or LLM.
  - Prevents querying until at least one PDF has been successfully processed and indexed, showing a friendly prompt if the user tries early.

### FR-07: Semantic Retrieval *(Mandatory)*
- **Description:** The system shall retrieve the most relevant document chunks for a given user question using semantic similarity search.
- **Details & Acceptance Criteria:**
  - Embeds the user question using the exact same Sentence Transformer model used during ingestion (FR-04).
  - Queries ChromaDB for the top `K` most semantically similar chunks (`TOP_K = 4` default in `config.py`).
  - Returns both the chunk text and its metadata (`source`, `page`) plus similarity score (when available) to the RAG pipeline.
  - *(Optional Enhancement)* Support Maximum Marginal Relevance (MMR) retrieval to improve diversity across chunks.

### FR-08: Answer Generation *(Mandatory)*
- **Description:** The system shall generate grounded, context-aware answers by sending retrieved chunks and the user's question to the local Ollama LLM.
- **Details & Acceptance Criteria:**
  - Uses LangChain's Ollama integration (`ChatOllama`) pointing to `http://localhost:11434`.
  - Uses a strict system prompt instructing the LLM to:
    1. Answer **only** using the provided document context.
    2. Never fabricate facts, numbers, or external knowledge not present in the context.
    3. Explicitly state *"I could not find the answer to this question in the uploaded document."* when the retrieved chunks do not contain sufficient information.
  - Uses a low temperature (`0.1` default) to maximize factual consistency.
  - *(Optional Enhancement)* Stream tokens incrementally to the UI and rewrite follow-up questions using short recent chat history.

### FR-09: Chat Interface *(Mandatory)*
- **Description:** The system shall display the conversation interactively in Streamlit.
- **Details & Acceptance Criteria:**
  - Maintains conversation history in `st.session_state` across user turns.
  - Renders user questions and AI answers in distinct chat message bubbles (`user` vs. `assistant`).
  - Displays a visual loading/thinking indicator while retrieval and LLM generation are running.
  - Provides a **Clear Chat** button that wipes the chat history without forcing the user to re-upload or re-index the PDF.

### FR-10: Source References *(Mandatory)*
- **Description:** The system shall display verifiable PDF source references alongside every AI-generated answer.
- **Details & Acceptance Criteria:**
  - Lists the referenced PDF filename(s) and deduplicated, sorted page numbers (e.g., `📄 document.pdf — Pages 3, 7`) below each assistant message.
  - Includes a collapsible **"View Retrieved Sources"** expander showing the exact text excerpts passed to the LLM so users can double-check the answer.
  - If the LLM determines no relevant answer exists in the document, source display clearly indicates the searched pages or omits misleading citations.

---

## 7. User Stories (For Implementation Clarity)

| Story ID | User Story | Acceptance Criteria |
| :--- | :--- | :--- |
| **US-01** | As a user, I want to upload a PDF and see processing progress so I know when my document is ready for questions. | - Selecting a `.pdf` shows file info.<br>- Clicking "Process PDF" shows step-by-step status.<br>- Completion displays total pages and chunks indexed. |
| **US-02** | As a user, I want to ask questions in plain English and get answers strictly from my PDF so I can trust the output. | - Typing a question returns an answer grounded in the PDF.<br>- Asking an unrelated question triggers the "not found in document" fallback. |
| **US-03** | As a user, I want to see which PDF page(s) an answer came from so I can verify critical details quickly. | - Assistant reply includes formatted page citations.<br>- Expanding "View Sources" shows the exact retrieved chunk text. |
| **US-04** | As a user, I want to clear chat history or reset the uploaded PDF so I can start fresh on a new topic. | - "Clear Chat" clears message bubbles while keeping the indexed PDF ready.<br>- "Reset Knowledge Base" clears stored vectors for a new document. |
| **US-05** | As a laptop user with 16 GB RAM, I want clear setup errors if Ollama isn't running or a PDF is scanned so I don't get stuck on cryptic tracebacks. | - Stopped Ollama shows actionable startup + `ollama pull` command.<br>- Scanned/corrupt PDF shows a readable warning message. |

---

## 8. Non-Functional Requirements

| Category | Requirement | Target / Constraint |
| :--- | :--- | :--- |
| **NFR-01: Zero Paid APIs** | 100% local execution after initial model downloads. | No OpenAI, Anthropic, Gemini API keys, or cloud vector DB accounts required. |
| **NFR-02: Hardware Footprint (16 GB RAM + MX GPU)** | Stay responsive alongside Windows OS, browser, and Google Antigravity IDE. | Target ≤ 5–6 GB peak application footprint (Python + Streamlit + Embeddings + Chroma + Ollama 3B Q4 model), leaving ≥ 10 GB for OS and apps. |
| **NFR-03: Latency** | Reasonable response speed on laptop hardware. | Small PDF (10–30 pages) ingestion ≤ 10–15 seconds; answer generation typically 3–15 seconds depending on CPU/MX GPU layer offload. |
| **NFR-04: Maintainability** | Beginner-friendly modular Python codebase. | Single-responsibility modules, PEP 8 formatting, type hints, clear docstrings, centralized settings in `config.py`. |
| **NFR-05: Reliability & Fault Tolerance** | Never crash with raw Python stack traces in the UI. | Catch PDF parse errors, empty text, oversized files, missing Ollama server, and missing models with friendly guidance. |
| **NFR-06: Groundedness / Safety** | Minimize hallucinations. | Strict context-only prompt template, low LLM temperature (`0.1`), explicit refusal instruction when evidence is absent. |
| **NFR-07: Privacy & Hygiene** | Keep user documents strictly local. | No outbound analytics/telemetry; temporary uploaded file streams cleaned up cleanly; sanitize filenames before display/storage. |

---

## 9. Technology Stack with Justification (Beginner-Friendly & Hardware-Aware)

### 9.1 Understanding Your Hardware: 16 GB RAM + NVIDIA MX-Series GPU

Before choosing models, it helps to understand how your laptop handles AI workloads:
- **NVIDIA MX-Series GPUs** (e.g., MX150, MX250, MX330, MX350, MX450, MX550, MX570) are entry-level laptop GPUs that usually come with **2 GB or 4 GB of VRAM** and a narrow memory bus (often 64-bit).
- **Why 7B/8B LLMs are NOT ideal here:** Popular models like `llama3.1:8b` or `mistral:7b` require ~4.7–5.5 GB just for weights (plus extra memory for context). Because they exceed 2–4 GB VRAM, Ollama must spill most layers back into system RAM and run heavily on CPU, leaving less headroom inside 16 GB RAM and causing slower responses.
- **How Ollama solves this with Lightweight 3B Models:** Ollama automatically detects available VRAM, places as many model layers as fit onto the MX GPU, and runs the remaining layers seamlessly in your 16 GB system RAM (or runs purely on CPU if needed). Picking a **3B (or 1B–1.5B) 4-bit quantized model** keeps total memory usage small and speeds up responses dramatically.

### 9.2 Stack Selection & Rationale

| Component | Chosen Technology | Recommended Model / Library | Beginner-Friendly Justification |
| :--- | :--- | :--- | :--- |
| **Programming Language** | **Python (3.10 – 3.12)** | Python 3.11 recommended | Industry standard for AI/RAG; avoids compatibility edge cases some brand-new Python releases have with PyTorch/ChromaDB wheels on Windows. |
| **AI Development Environment** | **Google Antigravity** | Workspace IDE & Agentic Flow | Provides structured project planning, code authoring, and terminal verification in one environment. |
| **LLM Runtime** | **Ollama** | Local daemon (`localhost:11434`) | Zero-hassle local model manager. Handles quantization, memory management, and partial MX-GPU/CPU offloading automatically with one `ollama pull` command. |
| **LLM (Primary Recommendation)** | **Llama 3.2 3B (Q4_K_M)** | `llama3.2:3b` (~2.0 GB disk, ~3–4 GB RAM/VRAM) | **Best overall balance for 16 GB RAM + MX GPU.** Strong instruction following (crucial for obeying *"answer only from context"*), crisp summaries, and fits comfortably alongside Windows and your browser. |
| **LLM (Alternative)** | **Qwen 2.5 3B (Q4_K_M)** | `qwen2.5:3b` (~1.9 GB disk) | Excellent factual precision and structured Q&A accuracy on technical or tabular text; equally lightweight. |
| **LLM (Ultra-Light Fallback)** | **Llama 3.2 1B / Qwen 2.5 1.5B** | `llama3.2:1b` (~1.3 GB) or `qwen2.5:1.5b` (~1.0 GB) | Recommended fallback if running on a 2 GB MX GPU with heavy multitasking or older CPU where 3B feels slow. |
| **Embeddings Model** | **HuggingFace Sentence Transformers** | `sentence-transformers/all-MiniLM-L6-v2` (~80–90 MB, 384-dim) | Extremely fast and accurate lightweight embedding model. Configured to run on **CPU** (`device="cpu"`) so it uses only ~250–400 MB RAM and leaves 100% of MX GPU VRAM free for Ollama. *(Optional alt: `BAAI/bge-small-en-v1.5`, ~130 MB).* |
| **PDF Parser** | **pypdf** | `pypdf` | Lightweight, 100% pure Python (no C++ compiler setup issues on Windows), easy page-by-page extraction with clean metadata. *(Optional upgrade: `pymupdf` for complex layouts).* |
| **Vector Database** | **ChromaDB** | Local embedded Chroma (`chromadb`) | Runs right inside Python without Docker or separate database servers; stores vectors, text chunks, and page metadata together on disk or in memory. |
| **RAG Framework** | **LangChain** | `langchain`, `langchain-text-splitters`, `langchain-huggingface`, `langchain-ollama`, `langchain-chroma`, `langchain-community` | Gives battle-tested building blocks for text splitting, vector store wrappers, retrievers, and prompt templates—eliminating fragile glue code. |
| **Frontend UI** | **Streamlit** | `streamlit` | Builds a polished, reactive chat + file-upload web app purely in Python—no HTML, CSS, or JavaScript boilerplate needed. |

### 9.3 Estimated Memory Budget on 16 GB RAM Laptop

| Process / Component | Estimated RAM + VRAM Usage | Notes |
| :--- | :--- | :--- |
| Windows OS + Background Services | ~3.5 – 4.5 GB | Baseline OS consumption |
| Browser + Google Antigravity IDE | ~1.5 – 2.5 GB | Active dev & UI tab |
| Python + Streamlit + ChromaDB | ~0.4 – 0.7 GB | App runtime & local index |
| `all-MiniLM-L6-v2` Embeddings (CPU) | ~0.3 – 0.4 GB | Cached once in RAM |
| Ollama + `llama3.2:3b` (`num_ctx=2048` or `4096`) | ~2.5 – 3.5 GB | Split across MX VRAM (if supported) + System RAM |
| **Total Estimated Footprint** | **~8.2 – 11.6 GB** | **Leaves ~4.4 – 7.8 GB safety headroom inside 16 GB RAM** |

### 9.4 Technologies Intentionally Excluded (Anti-Bloat Policy)
To obey *"do not introduce unnecessary technologies,"* the MVP deliberately avoids:
- Docker / Kubernetes containers
- Separate FastAPI + React/Next.js client-server split
- External vector servers (Pinecone, Weaviate, Qdrant Cloud, Milvus)
- Paid LLM/embedding APIs
- Complex authentication databases or Redis caches

---

## 10. System Architecture

The application follows a **clean 4-layer modular architecture** where Streamlit handles only UI state, `rag_pipeline.py` orchestrates workflows, and each specialized module owns a single responsibility.

```mermaid
flowchart TD
    UI["Presentation Layer<br/>app.py (Streamlit Chat & Upload UI)"]
    CFG["Configuration<br/>config.py (Models, Chunking, Paths, Prompts)"]
    ORCH["Orchestration Layer<br/>rag_pipeline.py (Ingest & Answer Pipeline)"]

    subgraph Ingestion ["Ingestion & Indexing Modules"]
        PDF["pdf_processor.py<br/>(PDF Text & Page Extraction)"]
        SPLIT["text_splitter.py<br/>(Recursive Chunking)"]
        EMB["embeddings.py<br/>(Sentence Transformers on CPU)"]
        VDB["vector_store.py<br/>(ChromaDB Storage & Reset)"]
    end

    subgraph Query ["Retrieval & Generation Modules"]
        RET["retriever.py<br/>(Top-K Similarity Search)"]
        LLM["llm.py<br/>(Ollama Chat Model & Grounded Prompt)"]
    end

    STORAGE[("Local Disk<br/>./chroma_db")]
    OLLAMA[("Ollama Runtime<br/>localhost:11434")]

    UI --> ORCH
    CFG -.-> ORCH
    CFG -.-> PDF
    CFG -.-> SPLIT
    CFG -.-> EMB
    CFG -.-> VDB
    CFG -.-> RET
    CFG -.-> LLM

    ORCH --> PDF
    PDF --> SPLIT
    SPLIT --> VDB
    EMB --> VDB
    VDB <--> STORAGE

    ORCH --> RET
    RET --> VDB
    ORCH --> LLM
    LLM <--> OLLAMA
```

### Layer Breakdown (Beginner Summary)
1. **Presentation Layer (`app.py`):** Renders the sidebar, PDF uploader, processing progress bar, chat history, and expandable source citations. It never touches PDF bytes parsing or raw SQL/vector queries directly.
2. **Orchestration Layer (`rag_pipeline.py`):** Exposes two high-level workflows to the UI:
   - `ingest_pdf(uploaded_file)` → validates, extracts, chunks, embeds, and indexes.
   - `answer_question(question)` → retrieves top-K chunks, builds prompt, invokes Ollama, returns structured `{answer, sources}`.
3. **Domain Modules (`pdf_processor.py`, `text_splitter.py`, `embeddings.py`, `vector_store.py`, `retriever.py`, `llm.py`):** Small, single-purpose Python files that can be understood, swapped, or unit-tested independently.
4. **Centralized Config (`config.py`):** Single source of truth for model names, chunk sizes, `TOP_K`, context window size (`num_ctx`), temperature, and system prompt text.

---

## 11. RAG Architecture & Data Flow Diagram

The complete RAG pipeline operates in two distinct phases, matching the target workflow:

> **PDF Upload → Text Extraction → Chunking → Embeddings → ChromaDB → User Query → Similarity Search → Context Retrieval → Ollama LLM → Final Answer**

### 11.1 End-to-End Data Flow Diagram

```mermaid
flowchart LR
    subgraph P1 ["Phase A: Document Ingestion (Indexing)"]
        A1["1. PDF Upload<br/>(Uploaded Bytes)"] --> A2["2. Text Extraction<br/>(Page Text + Page # Metadata)"]
        A2 --> A3["3. Chunking<br/>(800-char Chunks, 150 Overlap)"]
        A3 --> A4["4. Embeddings<br/>(all-MiniLM-L6-v2 -> 384-d Vectors)"]
        A4 --> A5["5. ChromaDB<br/>(Persist Vectors + Text + Metadata)"]
    end

    subgraph P2 ["Phase B: Question Answering (Querying)"]
        B1["6. User Query<br/>(Natural Language Question)"] --> B2["7. Query Embedding &<br/>Similarity Search"]
        A5 -.->|"Cosine / L2 Top-K Lookup"| B2
        B2 --> B3["8. Context Retrieval<br/>(Top-K Relevant Chunks + Sources)"]
        B3 --> B4["9. Ollama LLM<br/>(Grounded Prompt + Context + Question)"]
        B4 --> B5["10. Final Answer<br/>(Reply + Page Citations in UI)"]
    end
```

### 11.2 Interaction Sequence Diagram

```mermaid
sequenceDiagram
    actor User
    participant UI as "Streamlit (app.py)"
    participant Pipe as "RAG Pipeline (rag_pipeline.py)"
    participant PDF as "PDF Processor & Splitter"
    participant VDB as "Embeddings & ChromaDB"
    participant LLM as "Ollama LLM (llm.py)"

    User->>UI: Uploads PDF & clicks "Process PDF"
    UI->>Pipe: ingest_pdf(file)
    Pipe->>PDF: Extract pages + split into chunks
    PDF-->>Pipe: List of Chunks (text + source + page #)
    Pipe->>VDB: Generate 384-d vectors & store in ChromaDB
    VDB-->>Pipe: Indexed chunk count & page count
    Pipe-->>UI: Success status summary
    UI-->>User: "Ready! 18 pages, 74 chunks indexed."

    User->>UI: Submits question
    UI->>Pipe: answer_question(query)
    Pipe->>VDB: Similarity search (top_k = 4)
    VDB-->>Pipe: Top 4 relevant chunks + page metadata
    Pipe->>LLM: Grounded system prompt + retrieved context + query
    LLM-->>Pipe: Context-only answer
    Pipe-->>UI: Answer + formatted source citations
    UI-->>User: Displays answer & expandable source pages
```

### 11.3 Step-by-Step Explanation
1. **PDF Upload:** User uploads a `.pdf` in Streamlit. The app validates file type/size and computes a lightweight file hash to avoid duplicate work.
2. **Text Extraction:** `pypdf` reads each page sequentially, creating a document object with `page_content` and metadata `{"source": filename, "page": 1}`.
3. **Chunking:** Long pages are broken into ~800-character pieces with 150 characters of overlap so ideas split across boundaries aren't lost.
4. **Embeddings:** Each chunk is passed through `all-MiniLM-L6-v2` to produce a 384-number vector capturing its semantic meaning.
5. **ChromaDB Storage:** ChromaDB saves the vector, original chunk text, and metadata locally for fast nearest-neighbor lookup.
6. **User Query:** User types a question in natural language (e.g., *"What are the safety precautions?"*).
7. **Similarity Search:** The question is converted into a 384-number vector using the same embedding model, and ChromaDB finds the `K=4` closest chunk vectors.
8. **Context Retrieval:** Those 4 chunks (along with their page numbers and filenames) are assembled into a structured context block.
9. **Ollama LLM:** The context block, strict grounding prompt, and user question are sent to `llama3.2:3b` via Ollama.
10. **Final Answer:** The LLM synthesizes a clear answer strictly from the retrieved excerpts, and Streamlit displays the answer with clickable/expandable source page references.

---

## 12. Folder Structure & Module Responsibilities

### 12.1 Recommended Project Layout

The structure below preserves **every requested file** cleanly in the project root (eliminating Python import-path headaches for beginners running `streamlit run app.py`) and adds only the minimal supporting structure needed for testing and clean repository hygiene:

```text
RAG CHAT BOT FROM SCRATCH/
│
├── app.py                  # Streamlit frontend UI (upload, status, chat, citations, clear chat)
├── config.py               # Centralized configuration (models, chunk params, top-K, paths, prompts)
├── pdf_processor.py        # PDF validation and page-by-page text + metadata extraction
├── text_splitter.py        # Splits extracted page documents into overlapping chunks
├── embeddings.py           # Initializes local HuggingFace SentenceTransformer embeddings (CPU)
├── vector_store.py         # Manages ChromaDB initialization, document insertion, and reset/clear
├── retriever.py            # Performs semantic similarity search and formats retrieved contexts
├── llm.py                  # Configures Ollama LLM client, health checks, and grounded RAG prompt
├── rag_pipeline.py         # Orchestrates End-to-End Ingestion and Q&A pipelines for the UI
│
├── requirements.txt        # Pinned Python dependencies for reproducible installation
├── README.md               # Beginner-friendly setup guide, Ollama model pull steps, and usage docs
├── .gitignore              # Excludes venv/, __pycache__/, chroma_db/, and temp files
│
├── chroma_db/              # Auto-created local directory for ChromaDB vector persistence
└── tests/                  # Automated unit & pipeline tests (pytest)
    ├── __init__.py
    ├── test_pdf_processor.py
    ├── test_text_splitter.py
    └── test_rag_pipeline.py
```

> **Why keep core modules in the root instead of nesting under `src/`?**
> In beginner Python + Streamlit projects, running `streamlit run app.py` from the root with flat module imports (`from config import ...`, `from rag_pipeline import ...`) avoids common `ModuleNotFoundError` issues while maintaining 100% clean separation of concerns across files.

### 12.2 Detailed Module Specifications

| File | Responsibility | Key Functions / Classes |
| :--- | :--- | :--- |
| **`config.py`** | Central configuration constants & prompt template. | `OLLAMA_MODEL = "llama3.2:3b"`, `OLLAMA_BASE_URL`, `OLLAMA_NUM_CTX = 4096`, `LLM_TEMPERATURE = 0.1`, `EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"`, `EMBEDDING_DEVICE = "cpu"`, `CHUNK_SIZE = 800`, `CHUNK_OVERLAP = 150`, `TOP_K = 4`, `MAX_PDF_SIZE_MB = 50`, `CHROMA_PERSIST_DIR = "./chroma_db"`, `RAG_SYSTEM_PROMPT`. |
| **`pdf_processor.py`** | Validates uploaded PDFs and extracts page-level text & metadata. | `extract_pdf_documents(file_bytes_or_stream, filename: str) -> list[Document]` (returns non-empty pages with `source` & 1-based `page` metadata; raises custom typed errors for empty/scanned/corrupt/encrypted PDFs). |
| **`text_splitter.py`** | Splits extracted documents into overlapping semantic chunks. | `split_documents(documents: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]` (preserves `source`, `page`, adds `chunk_index`). |
| **`embeddings.py`** | Loads and returns the HuggingFace SentenceTransformer embedding wrapper. | `get_embedding_model() -> HuggingFaceEmbeddings` (configured for CPU execution and normalized embeddings). |
| **`vector_store.py`** | Creates, updates, queries, and resets the ChromaDB vector store. | `get_vector_store(embeddings)`, `index_documents(chunks, reset_existing: bool)`, `clear_vector_store()`. |
| **`retriever.py`** | Retrieves top-K relevant chunks and extracts deduplicated source metadata. | `retrieve_relevant_chunks(vector_store, query: str, top_k: int) -> list[Document]`, `format_sources(documents) -> list[dict]`. |
| **`llm.py`** | Checks Ollama availability/model readiness, builds grounded prompt, invokes Ollama. | `check_ollama_status(base_url, model_name)`, `get_llm()`, `generate_answer(context: str, question: str) -> str`. |
| **`rag_pipeline.py`** | High-level coordinator exposing clean APIs to `app.py`. | `RAGPipeline` class or functions: `process_pdf(file, filename) -> IngestionResult` and `ask(question: str) -> QAResult(answer, sources)`. |
| **`app.py`** | Streamlit UI: sidebar controls, status banners, chat history, source expanders. | Manages `st.session_state` (`messages`, `indexed_doc_info`, `doc_hash`), `@st.cache_resource` for embedding model/pipeline. |
| **`requirements.txt`** | Lists explicit compatible packages (`streamlit`, `langchain`, `langchain-community`, `langchain-huggingface`, `langchain-ollama`, `langchain-chroma`, `langchain-text-splitters`, `chromadb`, `sentence-transformers`, `pypdf`, `pytest`). | Reproducible environment installation via `pip install -r requirements.txt`. |
| **`README.md`** | Step-by-step setup (cloning `TechBreakdown/RAG-CHAT-BOT-FROM-SCRATCH`, Python venv, Ollama install, `ollama pull llama3.2:3b`, running Streamlit, troubleshooting). | Onboarding documentation for running locally. |

---

## 13. User Interface (UI) Requirements

### 13.1 Design Principles
- **Clean & Uncluttered:** Familiar two-region Streamlit layout (Sidebar for setup & uploads; Main area for chat).
- **Clear System Feedback:** Users always know what the app is doing (checking Ollama, extracting pages, generating embeddings, thinking on response).
- **Verifiable Trust:** Every answer keeps citations collapsed cleanly under an expander so the chat remains readable while evidence is one click away.

### 13.2 Layout Wireframe

```text
+----------------------------------+------------------------------------------------------+
| SIDEBAR (Controls & Document)    | MAIN AREA (PDF Q&A Chat Workspace)                   |
|                                  |                                                      |
| [PDF RAG Chatbot]                |  AI-Powered PDF Question Answering                   |
| Status: Ollama Connected         |  Ask questions about your uploaded PDF locally.      |
| Model:  llama3.2:3b              | ---------------------------------------------------- |
|                                  |                                                      |
| 1. Upload PDF Document           |  [Empty State if no PDF indexed yet:]                |
| +------------------------------+ |  "Upload and process a PDF in the sidebar to begin." |
| | Drag & drop PDF file here    | |                                                      |
| | [Browse files]               | |  [Active Chat State:]                                |
| +------------------------------+ |  (User) What are the warranty terms?                |
| [ Process Document ]             |                                                      |
|                                  |  (AI)   The standard warranty covers 12 months from  |
| Processing Status:               |         the purchase date for hardware defects...    |
| [Ready] report.pdf               |         📄 Sources: report.pdf (Page 4, Page 5)      |
| Pages: 24 | Chunks: 89           |         > [v] View Retrieved Excerpts                |
|                                  |           - Page 4: "Warranty coverage begins..."    |
| -------------------------------- |           - Page 5: "Exclusions include..."          |
| Actions:                         |                                                      |
| [ Clear Chat ]                   |                                                      |
| [ Reset Knowledge Base ]         | ---------------------------------------------------- |
|                                  | [ Ask a question about your PDF...            ] [>]  |
+----------------------------------+------------------------------------------------------+
```

### 13.3 Required UI Elements Checklist
1. **PDF Upload Section:** `st.file_uploader` restricted to `.pdf`, showing selected filename and size.
2. **Document Processing Status:** Explicit **"Process Document"** button with `st.status` / `st.spinner` showing active stage (*Extracting text → Chunking → Generating embeddings → Saving to ChromaDB*) plus success badge with page count and chunk count.
3. **Chat Interface:** Standard `st.chat_message` history preserved during the session.
4. **Question Input:** Persistent bottom `st.chat_input` bar; displays informative reminder if submitted before any PDF is processed.
5. **Answer Display:** Markdown-rendered response inside assistant bubble with a spinner (`"Searching document & generating answer..."`) while waiting.
6. **Source References:** Compact citation line showing `filename` + `Page(s)` plus an expandable `st.expander("View Retrieved Sources")` showing chunk snippets.
7. **Clear Chat Option:** **"Clear Chat"** sidebar button wiping conversation history without losing the indexed PDF, plus **"Reset Knowledge Base"** to clear ChromaDB when switching documents.

---

## 14. Error Handling & Edge Cases

| Scenario / Edge Case | How System Detects It | User-Facing Message & Recovery Action |
| :--- | :--- | :--- |
| **Non-PDF or fake `.pdf` file** | File extension check + `pypdf` header validation fails (`PdfReadError`). | *"Invalid PDF file. Please upload a valid, uncorrupted `.pdf` document."* |
| **Corrupted PDF** | Exception caught inside `pdf_processor.py`. | *"Could not read this PDF—it appears damaged or malformed. Try re-exporting it and uploading again."* |
| **Password-protected / Encrypted PDF** | `reader.is_encrypted` check in `pypdf`. | *"This PDF is password-protected. Please unlock/remove the password before uploading."* |
| **Empty or Scanned Image-Only PDF** | Total extracted text across all pages is empty or whitespace-only. | *"No selectable text was found in this PDF (it may contain scanned images only). This MVP supports text-based PDFs; OCR support is planned as a future enhancement."* |
| **Oversized PDF (> 50 MB default)** | File size check before parsing. | *"File exceeds the 50 MB safety limit for smooth 16 GB RAM operation. Try splitting the PDF into smaller sections."* |
| **Ollama Service Not Running** | Connection test to `http://localhost:11434` fails (`ConnectError`). | *"Cannot connect to Ollama at `localhost:11434`. Please start the Ollama app/service and refresh."* |
| **Ollama Model Not Pulled Locally** | Model lookup against Ollama `/api/tags` does not contain configured model. | *"Model `llama3.2:3b` is not installed yet. Run `ollama pull llama3.2:3b` in your terminal, then refresh."* |
| **First-Run Embedding Model Download Offline** | HuggingFace download fails when local cache doesn't exist yet. | *"Could not download embedding model `all-MiniLM-L6-v2`. Connect to the internet once to cache it locally, then offline mode will work."* |
| **Question Asked Before Uploading PDF** | `vector_store` empty / no active indexed document in session state. | *"Please upload and process a PDF document in the sidebar before asking a question."* |
| **Empty / Whitespace Question** | `not question.strip()`. | Ignored cleanly or displays *"Please enter a non-empty question."* |
| **Unrelated Question (Hallucination Risk)** | Context chunks do not answer the question. | Prompt forces LLM to respond: *"I could not find the answer to this question in the uploaded document."* |
| **Re-uploading the Same PDF** | SHA-256 hash matches `st.session_state.doc_hash`. | Skips redundant re-embedding and informs user: *"This PDF is already indexed and ready for questions."* |

---

## 15. Testing Strategy

Testing follows a three-tier pyramid so logic is verified reliably even without running the full LLM on every test run:

### 15.1 Automated Unit Tests (`pytest`)
Run fast offline tests mocking external runtimes (`Ollama`) where appropriate:
1. **`tests/test_pdf_processor.py`:**
   - Extracts text and 1-based page numbers accurately from a sample multi-page PDF.
   - Skips blank pages while retaining correct page numbers for remaining pages.
   - Raises descriptive errors on empty/image-only PDFs, encrypted PDFs, and corrupt byte streams.
2. **`tests/test_text_splitter.py`:**
   - Verifies chunks respect configured `chunk_size` and `chunk_overlap`.
   - Verifies every chunk preserves `source`, `page`, and adds `chunk_index` metadata.
3. **`tests/test_rag_pipeline.py`:**
   - Tests chunk indexing and top-K retrieval against an isolated temporary ChromaDB directory (`tmp_path`).
   - Tests `answer_question()` with a mocked Ollama LLM to verify:
     - Retrieved context is properly injected into the prompt.
     - Returned result includes accurate deduplicated page citations.
     - Empty/unindexed vector store returns a clear error instead of crashing.

### 15.2 Integration Verification (Local Stack)
- Verify `embeddings.py` generates 384-dimensional vectors on CPU using `all-MiniLM-L6-v2`.
- Verify `llm.py` connects to local Ollama (`llama3.2:3b`) and follows the context-only grounding prompt.

### 15.3 Manual End-to-End & Hardware Verification Checklist
- [ ] Start Ollama and launch `streamlit run app.py`.
- [ ] Upload a real 10–30 page PDF and confirm processing completes smoothly with accurate page/chunk counts.
- [ ] Ask 3 factual questions directly answered on known pages → verify answer accuracy and matching page citations.
- [ ] Ask 1 question requiring paraphrasing (not exact keyword match) → verify semantic retrieval succeeds.
- [ ] Ask 1 completely unrelated question (e.g., *"What is the recipe for chocolate cake?"*) → verify zero hallucination and proper refusal.
- [ ] Click **Clear Chat** → verify messages reset while the document remains searchable.
- [ ] Test stopped Ollama + invalid file upload → verify friendly recovery banners appear without tracebacks.
- [ ] Monitor Windows Task Manager / GPU memory during ingestion & Q&A to confirm laptop stays responsive within 16 GB RAM.

---

## 16. Development Milestones

Implementation will begin **only after this PRD is approved**, proceeding across six clean milestones:

| Milestone | Scope | Key Deliverables |
| :--- | :--- | :--- |
| **Milestone 1: Setup & Configuration** | Environment verification, dependency specification, centralized config. | `requirements.txt`, `.gitignore`, `config.py`, Ollama `llama3.2:3b` connectivity verification. |
| **Milestone 2: Document Ingestion Pipeline** | PDF reading, chunking, CPU embeddings, and ChromaDB indexing. | `pdf_processor.py`, `text_splitter.py`, `embeddings.py`, `vector_store.py`. |
| **Milestone 3: Retrieval & LLM Orchestration** | Similarity retrieval, anti-hallucination prompt, Ollama integration, unified pipeline. | `retriever.py`, `llm.py`, `rag_pipeline.py`. |
| **Milestone 4: Streamlit Chat Interface** | Full beginner-friendly UI with upload, progress status, chat, citations, and clear controls. | `app.py`. |
| **Milestone 5: Error Handling & Automated Tests** | Edge-case hardening + unit & mocked pipeline tests. | `tests/test_pdf_processor.py`, `tests/test_text_splitter.py`, `tests/test_rag_pipeline.py`. |
| **Milestone 6: Documentation & Verification** | Setup instructions, architecture overview, and end-to-end hardware validation. | `README.md` + verified test results on 16 GB RAM laptop. |

---

## 17. Future Enhancements (Post-MVP Roadmap)

Once the core MVP is stable and verified, the following enhancements can be layered cleanly onto the modular architecture:

1. **Multi-PDF Knowledge Base Management:** Index multiple PDFs concurrently, view a list of loaded files, filter retrieval by specific file, and delete individual files from ChromaDB.
2. **OCR Support for Scanned PDFs:** Add `pytesseract` + `pdf2image` fallback when `pdf_processor.py` detects image-only pages.
3. **Streaming LLM Responses:** Use `st.write_stream` with `llm.stream()` so answers appear word-by-word immediately rather than waiting for full generation.
4. **Conversational Follow-Up Memory:** Reformulate follow-up questions (e.g., *"Tell me more about point 2"*) using recent chat history before running vector search.
5. **Hybrid Search & Re-Ranking:** Combine keyword matching (BM25) with vector similarity (or a tiny cross-encoder reranker) to boost accuracy on exact codes, acronyms, and part numbers.
6. **UI Configuration Controls:** Expose model switcher (`llama3.2:3b` / `qwen2.5:3b` / `llama3.2:1b`), `chunk_size`, `chunk_overlap`, and `top_k` controls in a collapsible sidebar panel.
7. **Additional Document Formats & Export:** Support `.txt`, `.md`, and `.docx` uploads, plus an **"Export Chat as Markdown"** download button.

---

## 18. Open Questions for Final Confirmation Before Coding

Defaults are already selected above so implementation can start right away. Please confirm if you prefer any adjustments before approving:

1. **Document Scope at MVP:** Should the MVP support **one active PDF at a time** (automatically replacing the previous index when a new PDF is processed — simplest for beginners) or **accumulating multiple PDFs** into one shared knowledge base? *(Default in PRD: Single active PDF with Reset option; multi-PDF listed as optional/Phase 2).*
2. **Default Lightweight Ollama Model:** Are you happy with **`llama3.2:3b`** as the primary default (with **`qwen2.5:3b`** and **`llama3.2:1b`** documented as easy one-line swaps in `config.py`)?
3. **Persistence Across Restarts:** Should ChromaDB keep the last indexed PDF saved in `./chroma_db` across browser refreshes/restarts, or start fresh every time the app launches? *(Default in PRD: Local `./chroma_db` persistence with a "Reset Knowledge Base" button in the sidebar).*
