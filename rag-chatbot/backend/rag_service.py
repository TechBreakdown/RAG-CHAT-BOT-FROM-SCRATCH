"""Core RAG service: chunking, local embeddings, persistent ChromaDB, and Ollama Q&A."""

import json
import time
import urllib.error
import urllib.request
from typing import Any

import chromadb
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

import config
from pdf_processor import PDFProcessingError, extract_pdf_pages


class RAGServiceError(Exception):
    """Base error for RAG pipeline failures."""


class OllamaUnavailableError(RAGServiceError):
    """Raised when Ollama is unreachable or the configured model is missing."""


class NoDocumentIndexedError(RAGServiceError):
    """Raised when chat is attempted before any PDF is indexed."""


class RAGService:
    """Manages PDF ingestion, persistent vector storage, retrieval, and Ollama QA."""

    def __init__(self) -> None:
        self._embedder: SentenceTransformer | None = None
        self._chroma_client = chromadb.PersistentClient(
            path=str(config.CHROMA_PERSIST_DIR)
        )
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def _get_embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(
                config.EMBEDDING_MODEL_NAME,
                device=config.EMBEDDING_DEVICE,
            )
        return self._embedder

    def _get_collection(self):
        return self._chroma_client.get_or_create_collection(
            name=config.CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def _save_index_metadata(self, doc_info: dict[str, Any] | None) -> None:
        if doc_info is None:
            if config.INDEX_STATE_FILE.exists():
                config.INDEX_STATE_FILE.unlink()
            return
        config.INDEX_STATE_FILE.write_text(
            json.dumps(doc_info, indent=2),
            encoding="utf-8",
        )

    def get_indexed_document(self) -> dict[str, Any] | None:
        """Return currently persisted document metadata if chunks exist in ChromaDB."""
        collection = self._get_collection()
        if collection.count() == 0:
            return None
        if config.INDEX_STATE_FILE.exists():
            try:
                return json.loads(config.INDEX_STATE_FILE.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        return {
            "filename": "Persisted PDF Document",
            "chunks": collection.count(),
        }

    def check_ollama(self) -> dict[str, Any]:
        """Check whether Ollama is reachable and the configured model is pulled."""
        tags_url = f"{config.OLLAMA_BASE_URL.rstrip('/')}/api/tags"
        try:
            with urllib.request.urlopen(tags_url, timeout=3) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return {
                "connected": False,
                "model_available": False,
                "error": (
                    f"Cannot reach Ollama at {config.OLLAMA_BASE_URL}. "
                    "Please make sure the Ollama service is running."
                ),
                "detail": str(exc),
            }

        models = [m.get("name", "") for m in payload.get("models", [])]
        model_available = any(
            name == config.OLLAMA_MODEL or name.startswith(f"{config.OLLAMA_MODEL}:")
            for name in models
        )
        return {
            "connected": True,
            "model_available": model_available,
            "available_models": models,
            "error": None
            if model_available
            else (
                f"Model '{config.OLLAMA_MODEL}' is not installed in Ollama. "
                f"Run: ollama pull {config.OLLAMA_MODEL}"
            ),
        }

    def check_health(self) -> dict[str, Any]:
        """Return full health and configuration status for the backend."""
        ollama_status = self.check_ollama()
        indexed_doc = self.get_indexed_document()
        return {
            "status": "ok",
            "ollama": ollama_status,
            "config": {
                "model": config.OLLAMA_MODEL,
                "runtime": "Ollama",
                "embedding_model": config.EMBEDDING_MODEL_NAME,
                "vector_db": "ChromaDB (Persistent)",
            },
            "indexed_document": indexed_doc,
        }

    def ingest_pdf(self, file_bytes: bytes, filename: str) -> dict[str, Any]:
        """Extract text, chunk, embed, and persist PDF vectors in ChromaDB."""
        ingest_start = time.perf_counter()

        if len(file_bytes) > config.MAX_PDF_SIZE_BYTES:
            raise PDFProcessingError(
                f"File exceeds the {config.MAX_PDF_SIZE_MB} MB size limit."
            )

        pages, total_pages = extract_pdf_pages(file_bytes, filename)

        # Save uploaded PDF locally in data/uploads
        safe_name = filename.replace("\\", "_").replace("/", "_")
        upload_path = config.UPLOAD_DIR / safe_name
        upload_path.write_bytes(file_bytes)

        # Split pages into overlapping chunks while preserving page metadata
        chunk_texts: list[str] = []
        chunk_metadatas: list[dict[str, Any]] = []
        chunk_ids: list[str] = []

        chunk_counter = 0
        for page_item in pages:
            splits = self._text_splitter.split_text(page_item["text"])
            for split_text in splits:
                chunk_texts.append(split_text)
                chunk_metadatas.append(
                    {
                        "source": safe_name,
                        "page": page_item["metadata"]["page"],
                        "chunk_index": chunk_counter,
                    }
                )
                chunk_ids.append(f"chunk_{chunk_counter}")
                chunk_counter += 1

        if not chunk_texts:
            raise PDFProcessingError("No text chunks could be created from this PDF.")

        # Generate normalized embeddings locally on CPU
        embedder = self._get_embedder()
        embeddings = embedder.encode(
            chunk_texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        # Replace existing collection so each uploaded PDF is cleanly active
        try:
            self._chroma_client.delete_collection(name=config.CHROMA_COLLECTION_NAME)
        except Exception:
            pass

        collection = self._get_collection()
        collection.add(
            ids=chunk_ids,
            documents=chunk_texts,
            embeddings=embeddings,
            metadatas=chunk_metadatas,
        )

        total_ms = round((time.perf_counter() - ingest_start) * 1000, 1)
        doc_info = {
            "filename": safe_name,
            "size_bytes": len(file_bytes),
            "total_pages": total_pages,
            "extracted_pages": len(pages),
            "chunks": len(chunk_texts),
            "processing_ms": total_ms,
            "processing_sec": round(total_ms / 1000, 2),
        }
        self._save_index_metadata(doc_info)
        return doc_info

    def clear_document(self) -> None:
        """Clear all stored vectors from ChromaDB and reset active document state."""
        try:
            self._chroma_client.delete_collection(name=config.CHROMA_COLLECTION_NAME)
        except Exception:
            pass
        self._get_collection()
        self._save_index_metadata(None)

    def ask(self, question: str) -> dict[str, Any]:
        """Retrieve relevant PDF chunks and generate a grounded answer via Ollama."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise RAGServiceError("Please enter a non-empty question.")

        collection = self._get_collection()
        doc_count = collection.count()
        if doc_count == 0:
            raise NoDocumentIndexedError(
                "No PDF document is indexed yet. Please upload a PDF first."
            )

        ollama_status = self.check_ollama()
        if not ollama_status["connected"] or not ollama_status["model_available"]:
            raise OllamaUnavailableError(ollama_status["error"])

        total_start = time.perf_counter()

        # Embed query and search ChromaDB
        retrieval_start = time.perf_counter()
        embedder = self._get_embedder()
        query_embedding = embedder.encode(
            [cleaned_question],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        n_results = min(config.TOP_K, doc_count)
        results = collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        retrieval_ms = round((time.perf_counter() - retrieval_start) * 1000, 1)

        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]

        if not documents:
            total_ms = round((time.perf_counter() - total_start) * 1000, 1)
            return {
                "answer": "I could not find the answer to this question in the uploaded document.",
                "sources": [],
                "metrics": {
                    "total_ms": total_ms,
                    "total_sec": round(total_ms / 1000, 2),
                    "retrieval_ms": retrieval_ms,
                    "llm_ms": 0.0,
                    "chunks_retrieved": 0,
                    "tokens": None,
                    "tokens_per_sec": None,
                },
            }

        context_blocks: list[str] = []
        sources: list[dict[str, Any]] = []
        seen_pages: set[tuple[str, int]] = set()

        for text, meta in zip(documents, metadatas):
            source_name = str(meta.get("source", "document.pdf"))
            page_num = int(meta.get("page", 0))
            context_blocks.append(f"[Source: {source_name} | Page {page_num}]\n{text}")

            if (source_name, page_num) not in seen_pages:
                seen_pages.add((source_name, page_num))
                snippet = text[:220].strip() + ("..." if len(text) > 220 else "")
                sources.append(
                    {
                        "source": source_name,
                        "page": page_num,
                        "snippet": snippet,
                    }
                )

        context_text = "\n\n---\n\n".join(context_blocks)
        user_prompt = (
            f"Context from uploaded PDF:\n\n{context_text}\n\n"
            f"Question: {cleaned_question}\n\n"
            "Answer based strictly on the context above:"
        )

        llm = ChatOllama(
            model=config.OLLAMA_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            temperature=config.LLM_TEMPERATURE,
            num_ctx=config.OLLAMA_NUM_CTX,
        )

        llm_start = time.perf_counter()
        try:
            ai_message = llm.invoke(
                [
                    SystemMessage(content=config.RAG_SYSTEM_PROMPT),
                    HumanMessage(content=user_prompt),
                ]
            )
            answer_text = str(ai_message.content).strip()
        except Exception as exc:
            raise OllamaUnavailableError(
                f"Failed to generate answer with Ollama ({config.OLLAMA_MODEL}): {exc}"
            ) from exc

        llm_ms = round((time.perf_counter() - llm_start) * 1000, 1)
        total_ms = round((time.perf_counter() - total_start) * 1000, 1)

        meta = getattr(ai_message, "response_metadata", {}) or {}
        eval_count = meta.get("eval_count")
        eval_duration_ns = meta.get("eval_duration")
        tokens_per_sec = None
        if isinstance(eval_count, int) and isinstance(eval_duration_ns, int) and eval_duration_ns > 0:
            tokens_per_sec = round(eval_count / (eval_duration_ns / 1e9), 1)

        sources.sort(key=lambda item: item["page"])
        return {
            "answer": answer_text,
            "sources": sources,
            "metrics": {
                "total_ms": total_ms,
                "total_sec": round(total_ms / 1000, 2),
                "retrieval_ms": retrieval_ms,
                "llm_ms": llm_ms,
                "chunks_retrieved": len(documents),
                "tokens": eval_count,
                "tokens_per_sec": tokens_per_sec,
            },
        }
