from pydantic import BaseModel, Field


class HealthResponse(BaseModel):

    status: str = Field(..., examples=["ok"])
    app_name: str
    version: str
    llm_configured: bool
    indexed_chunks: int



class TranscriptionResponse(BaseModel):
    

    filename: str
    language: str = Field(..., examples=["en"])
    language_probability: float = Field(..., examples=[0.98])
    duration_seconds: float = Field(..., examples=[3.45])
    processing_time_seconds: float = Field(..., examples=[0.85])
    text: str


class DocumentTextRequest(BaseModel):
    

    doc_name: str = Field(..., min_length=1, examples=["company_policy.txt"])
    content: str = Field(..., min_length=10, examples=["Infobip internship starts in February..."])


class DocumentUploadResponse(BaseModel):
    

    doc_name: str
    chunks_added: int
    total_chunks_in_store: int


class SourceChunk(BaseModel):
    

    doc_name: str
    chunk_id: int
    score: float
    text: str


class AskRequest(BaseModel):
    

    question: str = Field(..., min_length=2, examples=["When does the internship start?"])
    top_k: int = Field(default=3, ge=1, le=10)


class AskResponse(BaseModel):
    

    question: str
    answer: str
    sources: list[SourceChunk]


class VoiceAskResponse(BaseModel):
    

    transcribed_question: str
    detected_language: str
    answer: str
    sources: list[SourceChunk]