from __future__ import annotations

import asyncio
import base64
import inspect
import logging
from typing import Any, Protocol

import httpx
from google import genai

from app.config import settings

logger = logging.getLogger(__name__)


class AsyncLLMClient(Protocol):
    """Unified async LLM interface supporting Gemini and OpenAI-compatible providers."""

    provider_name: str
    model_name: str

    async def generate(self, system_prompt: str, user_prompt: str) -> str: ...

    def ocr_pdf(self, raw_bytes: bytes) -> str: ...

    async def aclose(self) -> None: ...


class GeminiLLMClient:
    """Async Google Gemini client using the official google-genai Interactions API."""

    provider_name = "gemini"

    def __init__(self, api_key: str | None = None, model_name: str | None = None) -> None:
        self.api_key = (api_key if api_key is not None else settings.gemini_api_key).strip()
        self.model_name = model_name or settings.gemini_model
        self._client: genai.Client | None = None

    def _has_real_key(self) -> bool:
        return bool(self.api_key) and not self.api_key.startswith("your_")

    @property
    def client(self) -> genai.Client:
        if self._client is None:
            if not self._has_real_key():
                raise RuntimeError(
                    "GEMINI_API_KEY is not configured. Set a real Gemini API key in .env "
                    "or switch LLM_PROVIDER=openai."
                )
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        interaction = await self.client.aio.interactions.create(
            model=self.model_name,
            system_instruction=system_prompt,
            input=user_prompt,
            store=False,
        )
        return (interaction.output_text or "").strip()

    def ocr_pdf(self, raw_bytes: bytes) -> str:
        """Extract text from a scanned PDF via Gemini multimodal understanding."""
        if not self._has_real_key():
            return ""
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        interaction = self.client.interactions.create(
            model=self.model_name,
            input=[
                {"type": "document", "mime_type": "application/pdf", "data": b64},
                {
                    "type": "text",
                    "text": (
                        "Transcribe all visible text from this scanned PDF verbatim. "
                        "Output only the extracted text without commentary."
                    ),
                },
            ],
            store=False,
        )
        return (interaction.output_text or "").strip()

    async def aclose(self) -> None:
        if self._client is not None and hasattr(self._client, "aio"):
            try:
                await self._client.aio.aclose()
            except Exception:
                pass


class OpenAICompatibleLLMClient:
    """Async OpenAI-compatible chat completions client (OpenAI, OpenRouter, vLLM, Ollama)."""

    provider_name = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model_name: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.api_key = (api_key if api_key is not None else settings.openai_api_key).strip()
        self.base_url = (base_url or settings.openai_base_url).rstrip("/")
        self.model_name = model_name or settings.openai_model
        self._http = httpx.AsyncClient(timeout=timeout)

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        if not self.api_key or self.api_key.startswith("your_"):
            raise RuntimeError(
                "OPENAI_API_KEY is not configured. Set OPENAI_API_KEY in .env "
                "or switch LLM_PROVIDER=gemini."
            )
        resp = await self._http.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model_name,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return ""
        content = choices[0].get("message", {}).get("content") or ""
        return str(content).strip()

    def ocr_pdf(self, raw_bytes: bytes) -> str:
        return ""

    async def aclose(self) -> None:
        await self._http.aclose()


class LegacyGenAIAdapter:
    """Adapter allowing raw google.genai.Client or mock objects to satisfy AsyncLLMClient."""

    provider_name = "gemini"

    def __init__(self, raw_client: Any, model_name: str | None = None) -> None:
        self.raw_client = raw_client
        self.model_name = model_name or settings.gemini_model

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        if hasattr(self.raw_client, "aio") and hasattr(self.raw_client.aio, "interactions"):
            interaction = await self.raw_client.aio.interactions.create(
                model=self.model_name,
                system_instruction=system_prompt,
                input=user_prompt,
                store=False,
            )
            return (interaction.output_text or "").strip()

        create_fn = self.raw_client.interactions.create
        if inspect.iscoroutinefunction(create_fn):
            interaction = await create_fn(
                model=self.model_name,
                system_instruction=system_prompt,
                input=user_prompt,
                store=False,
            )
        else:
            interaction = await asyncio.to_thread(
                create_fn,
                model=self.model_name,
                system_instruction=system_prompt,
                input=user_prompt,
                store=False,
            )
        return (interaction.output_text or "").strip()

    def ocr_pdf(self, raw_bytes: bytes) -> str:
        return ""

    async def aclose(self) -> None:
        pass


def create_llm_client() -> AsyncLLMClient:
    """Instantiate the configured async LLM client."""
    provider = settings.llm_provider.strip().lower()
    if provider == "openai":
        return OpenAICompatibleLLMClient()
    if provider == "gemini":
        return GeminiLLMClient()
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider!r} (expected 'gemini' or 'openai')")
