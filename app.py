"""
FastAPI backend wrapper for the existing AI Meeting Assistant pipeline.

IMPORTANT: This file does NOT modify any AI logic. It only imports and
calls the existing functions from main.py and core/rag_engine.py:
    - run_pipeline()   (main.py)     -> transcription, summary, extraction, RAG chain build
    - ask_question()   (core/rag_engine.py) -> query an existing RAG chain

Place this file in the ROOT of your project (same level as main.py),
so that `from main import run_pipeline` resolves correctly.
"""

import os
import shutil
import uuid

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# --- Reuse existing AI pipeline, unchanged ---
from main import run_pipeline
from core.rag_engine import ask_question


app = FastAPI(title="AI Meeting Assistant API", version="1.0.0")

# CORS - open for local dev, restrict allow_origins in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store: meeting_id -> full result dict (includes rag_chain)
meeting_sessions: dict = {}

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

VALID_LANGUAGES = {"english", "hinglish"}


# ---------------- Pydantic models ----------------

class ProcessResponse(BaseModel):
    meeting_id: str
    title: str
    summary: str
    action_items: str
    key_decisions: str
    open_questions: str
    transcript: str


class ChatRequest(BaseModel):
    meeting_id: str
    question: str


class ChatResponse(BaseModel):
    answer: str


# ---------------- Routes ----------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/process", response_model=ProcessResponse)
async def process_meeting(
    source: str = Form(None),
    language: str = Form("english"),
    file: UploadFile = File(None),
):
    """
    Accepts EITHER:
      - a YouTube URL in the 'source' form field, OR
      - an uploaded audio/video file in 'file'
    plus a 'language' field ('english' or 'hinglish').

    Runs the existing run_pipeline() unchanged and returns the results.
    """
    language = (language or "english").lower().strip()
    if language not in VALID_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid language '{language}'. Must be one of {sorted(VALID_LANGUAGES)}.",
        )

    if not source and not file:
        raise HTTPException(
            status_code=400,
            detail="Provide either a YouTube URL ('source') or an uploaded file ('file').",
        )

    # Resolve the input source for run_pipeline (it already handles both
    # YouTube URLs and local file paths via utils/audio_processor.process_input)
    if file is not None:
        safe_name = f"{uuid.uuid4()}_{file.filename}"
        saved_path = os.path.join(UPLOAD_DIR, safe_name)
        try:
            with open(saved_path, "wb") as out_file:
                shutil.copyfileobj(file.file, out_file)
        finally:
            file.file.close()
        pipeline_source = saved_path
    else:
        pipeline_source = source.strip()

    try:
        result = run_pipeline(pipeline_source, language)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {str(e)}")

    meeting_id = str(uuid.uuid4())
    # Store the full result (includes the rag_chain object) keyed by meeting_id
    meeting_sessions[meeting_id] = result

    return ProcessResponse(
        meeting_id=meeting_id,
        title=result["title"],
        summary=result["summary"],
        action_items=result["action_items"],
        key_decisions=result["key_decisions"],
        open_questions=result["open_questions"],
        transcript=result["transcript"],
    )


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    """
    Chat with a previously processed meeting's RAG chain, looked up by meeting_id.
    """
    session = meeting_sessions.get(payload.meeting_id)
    if session is None:
        raise HTTPException(
            status_code=404,
            detail="meeting_id not found. Process a meeting via /process first.",
        )

    rag_chain = session["rag_chain"]

    if not payload.question or not payload.question.strip():
        raise HTTPException(status_code=400, detail="'question' cannot be empty.")

    try:
        answer = ask_question(rag_chain, payload.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG query failed: {str(e)}")

    return ChatResponse(answer=answer)