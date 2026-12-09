from pydantic import BaseModel, Field


class HealthResponse(BaseModel):

    status: str = Field(..., examples=["ok"])
    app_name: str
    version: str
    llm_configured: bool



class TranscriptionResponse(BaseModel):
    """Oblik JSON odgovora za /api/v1/transcribe endpoint."""

    filename: str
    language: str = Field(..., examples=["en"])
    language_probability: float = Field(..., examples=[0.98])
    duration_seconds: float = Field(..., examples=[3.45])
    processing_time_seconds: float = Field(..., examples=[0.85])
    text: str