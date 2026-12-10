import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.services.llm_service import llm_service
from app.services.rag_service import DocumentChunk, RAGService, SearchResult, rag_service

client = TestClient(app)


def test_health_check() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "indexed_chunks" in data


def test_chunking_logic() -> None:
    assert RAGService.chunk_text("   ") == []
    long_text = "Infobip AI engineering internship. " * 25
    chunks = RAGService.chunk_text(long_text, chunk_size=200, overlap=40)
    assert len(chunks) >= 3


def test_transcribe_rejects_invalid_file_extension() -> None:
    response = client.post(
        "/api/v1/transcribe",
        files={"file": ("notes.txt", b"not an audio file", "text/plain")},
    )
    assert response.status_code == 400
    assert "Unsupported audio format" in response.json()["detail"]


def test_ask_rejects_empty_knowledge_base() -> None:
    rag_service.clear()
    response = client.post(
        "/api/v1/ask",
        json={"question": "When does the internship start?", "top_k": 3},
    )
    assert response.status_code == 400


def test_ask_endpoint_with_mocked_services(monkeypatch) -> None:
    rag_service._chunks = [
        DocumentChunk(
            doc_name="test.txt",
            chunk_id=0,
            text="The internship starts in February 2027.",
            embedding=np.zeros(384, dtype=np.float32),
        )
    ]

    def fake_search(query: str, top_k: int = 3) -> list[SearchResult]:
        return [
            SearchResult(
                doc_name="test.txt",
                chunk_id=0,
                text="The internship starts in February 2027.",
                score=0.95,
            )
        ]

    async def fake_llm(question: str, contexts: list[SearchResult]) -> str:
        return "The internship starts in February 2027."
    
    monkeypatch.setattr(rag_service, "search", fake_search)
    monkeypatch.setattr(llm_service, "generate_rag_answer", fake_llm)

    try:
        response = client.post(
            "/api/v1/ask",
            json={"question": "When does it start?", "top_k": 1},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["answer"] == "The internship starts in February 2027."
        assert len(body["sources"]) == 1
        assert body["sources"][0]["doc_name"] == "test.txt"
    finally:
        rag_service.clear()