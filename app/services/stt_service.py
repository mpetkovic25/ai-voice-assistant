import os
import tempfile
import time
from dataclasses import dataclass

from faster_whisper import WhisperModel

from app.config import settings


@dataclass
class TranscriptionResult:
    

    text: str
    language: str
    language_probability: float
    duration_seconds: float
    processing_time_seconds: float


class STTService:
    """Speech-to-Text"""

    def __init__(self, model_size: str) -> None:
        self.model_size = model_size
        self._model: WhisperModel | None = None

    def _get_model(self) -> WhisperModel:
    
        if self._model is None:
            
            self._model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type="int8",
            )
        return self._model

    def transcribe_bytes(self, audio_bytes: bytes, suffix: str = ".wav") -> TranscriptionResult:
        
        start_time = time.perf_counter()
        model = self._get_model()

        tmp_path = ""
        try:
        
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                tmp_file.write(audio_bytes)
                tmp_path = tmp_file.name

           
            segments, info = model.transcribe(tmp_path, beam_size=5)

            full_text = " ".join(segment.text.strip() for segment in segments).strip()

            elapsed = time.perf_counter() - start_time
            return TranscriptionResult(
                text=full_text,
                language=info.language,
                language_probability=round(float(info.language_probability), 4),
                duration_seconds=round(float(info.duration), 2),
                processing_time_seconds=round(elapsed, 2),
            )
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)


stt_service = STTService(model_size=settings.whisper_model_size)