# AI Voice & Document Assistant API

An asynchronous REST API built with **FastAPI** that combines **Speech-to-Text (Whisper)**, **Retrieval-Augmented Generation (RAG)**, and **LLMs** into a single modular service. Designed as a lightweight, containerized AI backend supporting both text and voice-based document Q&A.

---

## Features

- **Speech-to-Text (`POST /api/v1/transcribe`):** Transcribes `.wav`, `.mp3`, `.m4a`, `.ogg`, and `.flac` audio files using `faster-whisper` (CTranslate2 + INT8 quantization for fast CPU inference) with automatic language detection.
- **Document Indexing (`POST /api/v1/documents`, `POST /api/v1/documents/upload`):** Splits text into overlapping chunks, generates dense vector embeddings using Hugging Face (`all-MiniLM-L6-v2` / PyTorch), and indexes them in a custom NumPy-based vector store.
- **Grounded RAG Q&A (`POST /api/v1/ask`):** Retrieves the most relevant document chunks via cosine similarity and asynchronously queries an OpenAI-compatible LLM API (`httpx.AsyncClient`) with strict grounding instructions to prevent hallucinations.
- **Voice-to-RAG Pipeline (`POST /api/v1/ask-voice`):** End-to-end voice assistant endpoint — transcribes an audio question with Whisper, retrieves relevant context, and returns the LLM answer along with source citations.
- **Interactive API Docs & Containerization:** Auto-generated OpenAPI/Swagger UI (`/docs`) and production-ready `Dockerfile`.

---

## Architecture & Data Flow

```text
  [Audio File] ──▶ Whisper (faster-whisper, worker thread) ──▶ Transcribed Text
                                                                      │
  [Documents]  ──▶ Chunking (overlap) ──▶ Embeddings (PyTorch/HF)     │
                                                 │                    ▼
                                          NumPy Vector Store ◀── Query Embedding
                                          (Cosine Similarity)
                                                 │
                                          Top-K Chunks + Prompt
                                                 │
                                                 ▼
                                  Async LLM Client (httpx + Groq/OpenAI)
                                                 │
                                                 ▼
                                     JSON Answer + Source Citations
```

---

## Tech Stack & Design Decisions

- **Backend & Async:** Python, **FastAPI**, **Pydantic**, **Uvicorn**, **`asyncio`**, **`httpx`**
  - *Why `asyncio.to_thread` + `httpx.AsyncClient`?* Whisper transcription and embedding generation are CPU-bound tasks, so they are offloaded to worker threads via `asyncio.to_thread` to avoid blocking FastAPI's event loop. External LLM API calls are I/O-bound and handled natively with `await httpx.AsyncClient`.
- **Speech-to-Text:** **`faster-whisper`** (`tiny`, CPU INT8)
  - Chosen for significantly faster CPU execution and lower memory footprint compared to standard PyTorch Whisper, while bundling PyAV for multi-format audio decoding.
- **RAG & Vector Search:** **Hugging Face `sentence-transformers`**, **PyTorch**, **NumPy**
  - Embeddings are L2-normalized (`normalize_embeddings=True`), reducing cosine similarity to a fast matrix-vector dot product (`matrix @ query_embedding`).
- **Testing & DevOps:** **`pytest`**, **Docker**, **Git**

---

## Engineering Challenges & Solutions

During development on Windows 11 (Python 3.14), several real-world issues were encountered and resolved:

1. **Dependency Breaking Change (`faster-whisper` vs `PyAV 19`):**
   - *Issue:* `faster-whisper` specifies `av>=11` without an upper bound, causing `pip` to pull PyAV 19, which removed the `metadata_errors` keyword argument from `av.open()` and triggered a `TypeError` at runtime.
   - *Fix:* Diagnosed from the ASGI traceback and pinned `av<19` in `requirements.txt` to ensure a compatible PyAV `18.x` release.
2. **Windows Temp File Locking (`NamedTemporaryFile`):**
   - *Issue:* On Windows, keeping a `NamedTemporaryFile(delete=True)` open prevents external C++ audio decoders from reading the file (`PermissionError`).
   - *Fix:* Used `delete=False`, closed the file handle before passing the path to Whisper, and guaranteed cleanup in a `try ... finally` block.
3. **LLM Grounding & Model Lifecycle:**
   - Configured strict system prompts and low temperature (`0.2`) to restrict answers to retrieved document context, and externalized model selection (`LLM_MODEL`) to `.env` so deprecated models can be swapped without code changes.

---

## Project Structure

```text
ai-voice-assistant/
├── app/
│   ├── __init__.py
│   ├── main.py                # FastAPI app, routes, input validation & error handling
│   ├── config.py              # Environment configuration via Pydantic BaseSettings
│   ├── schemas.py             # Request/Response Pydantic DTOs
│   └── services/
│       ├── __init__.py
│       ├── stt_service.py     # Whisper Speech-to-Text service (lazy-loaded)
│       ├── rag_service.py     # Text chunking, embeddings & NumPy cosine similarity search
│       └── llm_service.py     # Asynchronous OpenAI-compatible LLM client
├── tests/
│   ├── __init__.py
│   └── test_api.py            # FastAPI TestClient & mocked service unit/integration tests
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Getting Started

### 1. Local Setup

```bash
git clone https://github.com/mpetkovic25/ai-voice-assistant.git
cd ai-voice-assistant

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file based on `.env.example` and add your free Groq (or OpenAI-compatible) API key:
```bash
cp .env.example .env
```

Run the API server:
```bash
uvicorn app.main:app --reload
```
Open **`http://127.0.0.1:8000/docs`** in your browser to test all endpoints interactively via Swagger UI.

### 2. Running with Docker

```bash
docker build -t ai-voice-assistant .
docker run -p 8000:8000 --env-file .env ai-voice-assistant
```

---

## Running Tests

Unit and endpoint tests use `FastAPI TestClient` and `pytest` `monkeypatch` to mock external LLM calls and heavy model downloads:

```bash
pytest -v
```

---

## API Endpoints Overview

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check and indexed chunk count |
| `POST` | `/api/v1/transcribe` | Transcribe an uploaded audio file to text |
| `POST` | `/api/v1/documents` | Index raw JSON text into the RAG store |
| `POST` | `/api/v1/documents/upload` | Upload and index a `.txt` or `.md` file |
| `POST` | `/api/v1/ask` | Ask a text question over indexed documents |
| `POST` | `/api/v1/ask-voice` | Ask a spoken audio question (Whisper + RAG + LLM) |

