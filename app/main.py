import asyncio
import os

from fastapi import FastAPI, File, HTTPException, UploadFile, status

from app.config import settings
from app.schemas import HealthResponse, TranscriptionResponse
from app.services.stt_service import stt_service

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}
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