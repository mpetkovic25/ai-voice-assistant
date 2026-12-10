import asyncio
import os

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status

from app.config import settings
from app.schemas import (
    AskRequest,
    AskResponse,
    DocumentTextRequest,
    DocumentUploadResponse,
    HealthResponse,
    SourceChunk,
    TranscriptionResponse,
    VoiceAskResponse,
)
from app.services.llm_service import LLMServiceError, llm_service
from app.services.rag_service import rag_service
from app.services.stt_service import stt_service

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}
ALLOWED_TEXT_EXTENSIONS = {".txt", ".md"}
MAX_AUDIO_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Asynchronous REST API for Speech-to-Text (Whisper) and Document Q&A (RAG + LLMs).",
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        llm_configured=bool(settings.llm_api_key),
        indexed_chunks=rag_service.total_chunks,
    )


@app.post("/api/v1/transcribe", response_model=TranscriptionResponse, tags=["Speech-to-Text"])
async def transcribe_audio(file: UploadFile = File(...)) -> TranscriptionResponse:
    
    filename = file.filename or "audio.wav"
    _, ext = os.path.splitext(filename.lower())

    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported audio format '{ext}'. Allowed: {sorted(ALLOWED_AUDIO_EXTENSIONS)}",
        )

    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty.",
        )

    if len(audio_bytes) > MAX_AUDIO_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Audio file exceeds the 25 MB limit.",
        )

    result = await asyncio.to_thread(stt_service.transcribe_bytes, audio_bytes, ext)

    return TranscriptionResponse(
        filename=filename,
        language=result.language,
        language_probability=result.language_probability,
        duration_seconds=result.duration_seconds,
        processing_time_seconds=result.processing_time_seconds,
        text=result.text,
    )

@app.post("/api/v1/documents", response_model=DocumentUploadResponse, tags=["RAG Knowledge Base"])
async def ingest_document_text(payload: DocumentTextRequest) -> DocumentUploadResponse:
    
    chunks_added = await asyncio.to_thread(
        rag_service.add_document, payload.doc_name, payload.content
    )
    if chunks_added == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Document content did not produce any valid text chunks.",
        )

    return DocumentUploadResponse(
        doc_name=payload.doc_name,
        chunks_added=chunks_added,
        total_chunks_in_store=rag_service.total_chunks,
    )


@app.post("/api/v1/documents/upload", response_model=DocumentUploadResponse, tags=["RAG Knowledge Base"])
async def upload_document_file(file: UploadFile = File(...)) -> DocumentUploadResponse:
    
    filename = file.filename or "document.txt"
    _, ext = os.path.splitext(filename.lower())

    if ext not in ALLOWED_TEXT_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{ext}'. Allowed: {sorted(ALLOWED_TEXT_EXTENSIONS)}",
        )

    raw_bytes = await file.read()
    try:
        text_content = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File must be valid UTF-8 encoded text.",
        ) from exc

    chunks_added = await asyncio.to_thread(rag_service.add_document, filename, text_content)
    if chunks_added == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    return DocumentUploadResponse(
        doc_name=filename,
        chunks_added=chunks_added,
        total_chunks_in_store=rag_service.total_chunks,
    )


@app.post("/api/v1/ask", response_model=AskResponse, tags=["RAG Q&A"])
async def ask_question(payload: AskRequest) -> AskResponse:
    
    if rag_service.total_chunks == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Knowledge base is empty. Please ingest at least one document first.",
        )

    
    results = await asyncio.to_thread(rag_service.search, payload.question, payload.top_k)

    
    try:
        answer = await llm_service.generate_rag_answer(payload.question, results)
    except LLMServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    return AskResponse(
        question=payload.question,
        answer=answer,
        sources=[
            SourceChunk(doc_name=r.doc_name, chunk_id=r.chunk_id, score=r.score, text=r.text)
            for r in results
        ],
    )


@app.post("/api/v1/ask-voice", response_model=VoiceAskResponse, tags=["RAG Q&A"])
async def ask_with_voice(
    file: UploadFile = File(...),
    top_k: int = Query(default=3, ge=1, le=10),
) -> VoiceAskResponse:
   
    if rag_service.total_chunks == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Knowledge base is empty. Please ingest at least one document first.",
        )

    filename = file.filename or "question.wav"
    _, ext = os.path.splitext(filename.lower())
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported audio format '{ext}'. Allowed: {sorted(ALLOWED_AUDIO_EXTENSIONS)}",
        )

    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty.",
        )

    
    transcription = await asyncio.to_thread(stt_service.transcribe_bytes, audio_bytes, ext)
    if not transcription.text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not recognize any speech in the audio file.",
        )

    
    results = await asyncio.to_thread(rag_service.search, transcription.text, top_k)

    
    try:
        answer = await llm_service.generate_rag_answer(transcription.text, results)
    except LLMServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    return VoiceAskResponse(
        transcribed_question=transcription.text,
        detected_language=transcription.language,
        answer=answer,
        sources=[
            SourceChunk(doc_name=r.doc_name, chunk_id=r.chunk_id, score=r.score, text=r.text)
            for r in results
        ],
    )