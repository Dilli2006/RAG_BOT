"""
RAG Chatbot API — FastAPI server with document ingestion and chat endpoints.
"""

import os
import uuid
import shutil
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from rag_pipeline import RAGPipeline, SUPPORTED_EXTENSIONS


# ── App setup ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="RAG Chatbot API",
    description="Retrieval-Augmented Generation chatbot with document upload",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("./uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

pipeline = RAGPipeline()


# ── Schemas ────────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    session_id: str
    message: str

class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[dict]

class SessionCreate(BaseModel):
    session_id: Optional[str] = None


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    return FileResponse("../frontend/index.html")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "documents_indexed": pipeline.get_document_count()
    }


@app.post("/session/new")
async def create_session(body: SessionCreate):
    """Create a new chat session."""
    session_id = body.session_id or str(uuid.uuid4())
    return {"session_id": session_id}


@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    """Clear chat history for a session."""
    pipeline.clear_session(session_id)
    return {"message": "Session cleared", "session_id": session_id}


@app.post("/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """Upload and ingest a document into the vector store."""
    suffix = Path(file.filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    dest = UPLOAD_DIR / f"{uuid.uuid4()}_{file.filename}"
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = pipeline.ingest_document(str(dest))
    except Exception as e:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

    return {
        "message": "Document ingested successfully",
        **result
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Send a message and get a RAG-powered response."""
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    try:
        result = pipeline.chat(request.session_id, request.message)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat error: {str(e)}")

    return ChatResponse(
        session_id=request.session_id,
        answer=result["answer"],
        sources=result["sources"]
    )


@app.get("/documents/count")
async def document_count():
    return {"count": pipeline.get_document_count()}


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
