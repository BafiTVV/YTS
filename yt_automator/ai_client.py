"""Gemini-only AI client with Pydantic-validated JSON output."""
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
    """Uses Google Gemini as the only AI provider."""

    def __init__(self, gemini_api_key: str, gemini_model: str = "gemini-helium", *,
                 attempts: int = 3, clients: dict[str, OpenAI] | None = None):
        self.attempts = max(1, attempts)
        self.unavailable: dict[str, str] = {}
        self.models = {"Gemini": gemini_model}
        self._clients: dict[str, OpenAI] = {}
        if clients is not None:
            self._clients.update(clients)
        elif gemini_api_key:
            self._clients["Gemini"] = OpenAI(
                api_key=gemini_api_key,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                timeout=120.0, max_retries=0)

    def generate(self, prompt: str, schema: type[T], *, temperature: float = 1.0, writer: bool = False) -> T:
        del writer
        if not self._clients:
            raise AIError("No Gemini API key is configured. Add GEMINI_API_KEY to GitHub Secrets.")
        schema_text = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        request_prompt = (f"{prompt}\n\nReturn ONLY one valid JSON object matching this JSON Schema. "
                          f"Do not use Markdown fences or add commentary.\nJSON Schema:\n{schema_text}")
        errors: list[str] = []
        client = self._clients["Gemini"]
        model = self.models["Gemini"]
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
                errors.append(f"Gemini ({model}): {reason}")
                logger.warning("Gemini attempt %d/%d failed: %s", attempt, self.attempts, reason)
                if status in (400, 401, 403, 404):
                    break
                if attempt < self.attempts:
                    time.sleep(min(2 ** attempt, 8) + secrets.randbelow(1000) / 1000)
        self.unavailable[model] = errors[-1]
        raise AIError("Gemini failed. " + " | ".join(errors[-3:]))

    def missing_models(self) -> list[str]:
        return [] if "Gemini" in self._clients else [self.models["Gemini"]]
