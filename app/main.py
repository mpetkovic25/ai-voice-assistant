from fastapi import FastAPI

from app.config import settings
from app.schemas import HealthResponse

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