"""LLM access: a swappable chat backend plus a wrapper that enforces structured output."""

from collections.abc import Callable
from typing import Any, Protocol, TypeVar

import httpx
from pydantic import BaseModel

from .errors import RetryableError
from .http import request_json

T = TypeVar("T", bound=BaseModel)


class ChatBackend(Protocol):
    async def chat(self, system: str, user: str, schema: dict[str, Any] | None = None) -> str:
        """Return the model's reply; when `schema` is given the reply must be JSON matching it."""
        ...


class OllamaBackend:
    def __init__(self, http: httpx.AsyncClient, base_url: str, model: str) -> None:
        self._http = http
        self._url = f"{base_url.rstrip('/')}/api/chat"
        self._model = model

    async def chat(self, system: str, user: str, schema: dict[str, Any] | None = None) -> str:
        payload: dict[str, Any] = {
            "model": self._model,
            "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": 0},
        }
        if schema is not None:
            payload["format"] = schema
        data = await request_json(self._http, "POST", self._url, json=payload)
        content = data.get("message", {}).get("content")
        if not content:
            raise RetryableError("Ollama returned an empty response.")
        return content


class GeminiBackend:
    """
    Google Gemini backend — calls the REST API directly with httpx.
    No generate_content, no AFC warning. Uses the standard chat/messages endpoint.
    Falls back through model list automatically if one is overloaded.
    """

    # Ordered from newest stable → older reliable fallbacks
    _FALLBACK_MODELS = [
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-1.5-flash",
        "gemini-1.5-flash-8b",
    ]
    _BASE = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash") -> None:
        self._api_key = api_key
        self._model = model

    async def chat(self, system: str, user: str, schema: dict[str, Any] | None = None) -> str:
        import json as _json

        text = user
        if schema is not None:
            text = (
                f"{user}\n\nReturn ONLY a valid JSON object with these exact field names "
                f"(no markdown, no extra keys):\n{_json.dumps(schema)}"
            )

        payload = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": text}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 4096},
        }

        models_to_try = [self._model] + [m for m in self._FALLBACK_MODELS if m != self._model]

        async with httpx.AsyncClient(timeout=60) as http:
            for model in models_to_try:
                url = f"{self._BASE}/{model}:generateContent?key={self._api_key}"
                try:
                    resp = await http.post(url, json=payload)
                    if resp.status_code == 503:
                        # overloaded — try next model
                        continue
                    if resp.status_code == 404:
                        # model not available for this key — try next
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    text_out = (
                        data.get("candidates", [{}])[0]
                        .get("content", {})
                        .get("parts", [{}])[0]
                        .get("text", "")
                        .strip()
                    )
                    # strip markdown fences
                    if text_out.startswith("```"):
                        text_out = "\n".join(
                            l for l in text_out.splitlines()
                            if not l.startswith("```")
                        ).strip()
                    if text_out:
                        return text_out
                except httpx.HTTPStatusError as e:
                    if e.response.status_code in (503, 429):
                        continue
                    raise RetryableError(f"Gemini {model} HTTP error: {e}") from e
                except Exception as e:
                    raise RetryableError(f"Gemini {model} failed: {e}") from e

        raise RetryableError("All Gemini models are currently unavailable. Try again in a moment.")


class LLM:
    """Agents talk to this class, never to a concrete backend (dependency inversion)."""

    def __init__(self, backend: ChatBackend, max_attempts: int = 2) -> None:
        self._backend = backend
        self._max_attempts = max_attempts

    async def text(self, system: str, user: str) -> str:
        return (await self._backend.chat(system, user)).strip()

    async def structured(
        self,
        system: str,
        user: str,
        model: type[T],
        check: Callable[[T], None] | None = None,
    ) -> T:
        """Parse the reply into `model`. Invalid output is fed back to the model for one self-repair."""
        schema = model.model_json_schema()
        prompt = user
        last_error = ""
        for _ in range(self._max_attempts):
            raw = await self._backend.chat(system, prompt, schema)
            try:
                parsed = model.model_validate_json(raw)
                if check is not None:
                    check(parsed)
                return parsed
            except ValueError as exc:  # pydantic.ValidationError is a ValueError
                last_error = str(exc)
                prompt = (
                    f"{user}\n\nYour previous answer was rejected.\nReason: {last_error}\n"
                    f"Previous answer: {raw}\nReturn corrected JSON only."
                )
        raise RetryableError(f"Model output stayed invalid after {self._max_attempts} attempts: {last_error}")
