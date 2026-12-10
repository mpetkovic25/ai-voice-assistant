from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings


@dataclass
class DocumentChunk:
    

    doc_name: str
    chunk_id: int
    text: str
    embedding: np.ndarray


@dataclass
class SearchResult:


    doc_name: str
    chunk_id: int
    text: str
    score: float


class RAGService:

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None
        self._chunks: list[DocumentChunk] = []

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 450, overlap: int = 80) -> list[str]:
        cleaned = " ".join(text.split())
        if not cleaned:
            return []

        if len(cleaned) <= chunk_size:
            return [cleaned]

        chunks: list[str] = []
        start = 0
        step = max(chunk_size - overlap, 1)

        while start < len(cleaned):
            end = start + chunk_size
            chunk = cleaned[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= len(cleaned):
                break
            start += step

        return chunks

    def add_document(self, doc_name: str, text: str) -> int:
        text_chunks = self.chunk_text(text)
        if not text_chunks:
            return 0

        model = self._get_model()
        embeddings = model.encode(
            text_chunks,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        start_idx = len(self._chunks)
        for i, (chunk_str, emb) in enumerate(zip(text_chunks, embeddings)):
            self._chunks.append(
                DocumentChunk(
                    doc_name=doc_name,
                    chunk_id=start_idx + i,
                    text=chunk_str,
                    embedding=emb.astype(np.float32),
                )
            )
        return len(text_chunks)

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        if not self._chunks or not query.strip():
            return []

        model = self._get_model()
        query_embedding = model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0].astype(np.float32)

        matrix = np.vstack([chunk.embedding for chunk in self._chunks])

        scores = matrix @ query_embedding


        k = min(top_k, len(self._chunks))
        top_indices = np.argsort(scores)[::-1][:k]

        results: list[SearchResult] = []
        for idx in top_indices:
            chunk = self._chunks[int(idx)]
            results.append(
                SearchResult(
                    doc_name=chunk.doc_name,
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    score=round(float(scores[int(idx)]), 4),
                )
            )
        return results

    def clear(self) -> None:
        self._chunks.clear()

    @property
    def total_chunks(self) -> int:
        return len(self._chunks)


rag_service = RAGService(model_name=settings.embedding_model_name)