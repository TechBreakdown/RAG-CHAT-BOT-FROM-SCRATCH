"""FastAPI application entry point for the RAG Chatbot backend."""

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
from pdf_processor import PDFProcessingError
from rag_service import (
    NoDocumentIndexedError,
    OllamaUnavailableError,
    RAGService,
    RAGServiceError,
)

app = FastAPI(
    title="RAG Chatbot API",
    description="Local PDF Question Answering backend using Ollama, Sentence Transformers, and ChromaDB.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_service = RAGService()


class ChatRequest(BaseModel):
    question: str


@app.get("/api/health")
def health_check():
    """Return backend, Ollama, and indexed document status."""
    return rag_service.check_health()


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload, extract, chunk, embed, and store a PDF in ChromaDB."""
    filename = file.filename or "uploaded.pdf"
    try:
        file_bytes = await file.read()
        doc_info = rag_service.ingest_pdf(file_bytes, filename)
        return {
            "status": "ready",
            "message": f"Indexed {doc_info['total_pages']} pages ({doc_info['chunks']} chunks).",
            "document": doc_info,
        }
    except PDFProcessingError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected error while processing PDF: {exc}",
        ) from exc


@app.delete("/api/document")
def clear_document():
    """Clear the currently indexed PDF from ChromaDB."""
    rag_service.clear_document()
    return {"status": "no_document", "message": "Document index cleared."}


@app.post("/api/chat")
def chat(request: ChatRequest):
    """Answer a question using retrieved PDF chunks and Ollama."""
    try:
        return rag_service.ask(request.question)
    except NoDocumentIndexedError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OllamaUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RAGServiceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected error generating response: {exc}",
        ) from exc


if config.FRONTEND_DIR.exists():
    app.mount(
        "/",
        StaticFiles(directory=str(config.FRONTEND_DIR), html=True),
        name="frontend",
    )
