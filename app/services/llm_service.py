import httpx

from app.config import settings
from app.services.rag_service import SearchResult


class LLMServiceError(Exception):
  """Prilagođeni izuzetak za greške u komunikaciji s LLM API-jem."""

class LLMService:

    def __init__(self) -> None:
        self.base_url = settings.llm_base_url.rstrip("/")
        self.api_key = settings.llm_api_key
        self.model = settings.llm_model

    async def generate_rag_answer(self, question: str, contexts: list[SearchResult]) -> str:
        if not self.api_key:
            raise LLMServiceError(
                "LLM_API_KEY is not configured. Please add your API key to the .env file."
            )

        if not contexts:
            context_block = "No relevant documents found in the knowledge base."
        else:
            context_block = "\n\n".join(
                f"[Source: {c.doc_name} | Chunk #{c.chunk_id} | Score: {c.score}]\n{c.text}"
                for c in contexts
            )

        
        system_prompt = (
            "You are a precise AI assistant. Answer the user's question using ONLY "
            "the provided context snippets. If the answer cannot be found in the context, "
            "clearly state that the provided documents do not contain enough information. "
            "Keep your answer concise and accurate."
        )

        user_prompt = (
            f"Context:\n{context_block}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2, 
            "max_tokens": 512,
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        
        async with httpx.AsyncClient(timeout=30.0) as client:
            try:
                response = await client.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise LLMServiceError(
                    f"LLM API returned HTTP {exc.response.status_code}: {exc.response.text}"
                ) from exc
            except httpx.RequestError as exc:
                raise LLMServiceError(f"Failed to connect to LLM API: {exc}") from exc

        data = response.json()
        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMServiceError("Unexpected response format from LLM API.") from exc


llm_service = LLMService()