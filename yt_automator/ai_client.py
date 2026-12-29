"""Groq-first AI client with Gemini fallback and Pydantic-validated JSON output."""
from __future__ import annotations

import json
import logging
import secrets
import time
from typing import TypeVar

from openai import OpenAI
from pydantic import BaseModel

from yt_automator.errors import AIError

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class AIClient:
    """Uses Groq first and automatically falls back to Gemini when Groq fails."""

    def __init__(self, groq_api_key: str, groq_model: str = "llama-3.3-70b-versatile", *,
                 gemini_api_key: str = "", gemini_model: str = "gemini-2.5-flash",
                 attempts: int = 2, clients: dict[str, OpenAI] | None = None):
        self.attempts = max(1, attempts)
        self.unavailable: dict[str, str] = {}
        self.models = {"Groq": groq_model, "Gemini": gemini_model}
        self._clients: dict[str, OpenAI] = {}
        if clients is not None:
            self._clients.update(clients)
        else:
            if groq_api_key:
                self._clients["Groq"] = OpenAI(
                    api_key=groq_api_key, base_url="https://api.groq.com/openai/v1",
                    timeout=120.0, max_retries=0)
            if gemini_api_key:
                self._clients["Gemini"] = OpenAI(
                    api_key=gemini_api_key,
                    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                    timeout=120.0, max_retries=0)

    def generate(self, prompt: str, schema: type[T], *, temperature: float = 1.0, writer: bool = False) -> T:
        del writer
        if not self._clients:
            raise AIError("No AI API key is configured. Add GROQ_API_KEY and/or GEMINI_API_KEY to GitHub Secrets.")
        schema_text = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        request_prompt = (f"{prompt}\n\nReturn ONLY one valid JSON object matching this JSON Schema. "
                          f"Do not use Markdown fences or add commentary.\nJSON Schema:\n{schema_text}")
        errors: list[str] = []
        for provider, client in self._clients.items():
            model = self.models.get(provider, "")
            for attempt in range(1, self.attempts + 1):
                try:
                    response = client.chat.completions.create(
                        model=model, messages=[{"role": "user", "content": request_prompt}],
                        response_format={"type": "json_object"}, temperature=temperature)
                    content = response.choices[0].message.content
                    if not content:
                        raise ValueError("provider returned an empty response")
                    return schema.model_validate_json(content)
                except Exception as exc:
                    status = getattr(exc, "status_code", None)
                    reason = f"HTTP {status}" if status else f"{type(exc).__name__}: {exc}"
                    errors.append(f"{provider} ({model}): {reason}")
                    logger.warning("%s attempt %d/%d failed: %s", provider, attempt, self.attempts, reason)
                    if attempt < self.attempts:
                        time.sleep(min(2 ** attempt, 4) + secrets.randbelow(500) / 1000)
                    if status in (400, 401, 403, 404, 429):
                        break
            self.unavailable[model] = errors[-1]
        raise AIError("All configured AI providers failed. " + " | ".join(errors[-4:]))

    def missing_models(self) -> list[str]:
        return [self.models.get(name, name) for name in ("Groq", "Gemini") if name not in self._clients]
