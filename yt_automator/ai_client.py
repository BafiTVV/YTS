"""Gemini-only AI client with bounded retries for transient API failures."""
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

    def __init__(
        self,
        gemini_api_key: str,
        gemini_model: str = "gemini-3.5-flash-lite",
        *,
        attempts: int = 4,
        clients: dict[str, OpenAI] | None = None,
    ):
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
                timeout=120.0,
                max_retries=0,
            )

    @staticmethod
    def _error_details(exc: Exception) -> tuple[int | None, str, str | None, str | None]:
        status = getattr(exc, "status_code", None)
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", {}) or {}
        request_id = headers.get("x-goog-request-id") or headers.get("x-request-id")
        retry_after = headers.get("retry-after")
        body = getattr(exc, "body", None)
        message = None
        if isinstance(body, dict):
            error = body.get("error", body)
            if isinstance(error, dict):
                message = error.get("message") or error.get("status")
        if not message:
            message = str(exc)
        message = " ".join(str(message).split())[:300]
        return status, message, str(request_id) if request_id else None, str(retry_after) if retry_after else None

    def generate(
        self,
        prompt: str,
        schema: type[T],
        *,
        temperature: float = 1.0,
        writer: bool = False,
    ) -> T:
        del writer
        if not self._clients:
            raise AIError("No Gemini API key is configured. Add GEMINI_API_KEY to GitHub Secrets.")
        schema_text = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        request_prompt = (
            f"{prompt}\n\nReturn ONLY one valid JSON object matching this JSON Schema. "
            f"Do not use Markdown fences or add commentary.\nJSON Schema:\n{schema_text}"
        )
        errors: list[str] = []
        client = self._clients["Gemini"]
        model = self.models["Gemini"]
        for attempt in range(1, self.attempts + 1):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": request_prompt}],
                    response_format={"type": "json_object"},
                    temperature=temperature,
                )
                content = response.choices[0].message.content
                if not content:
                    raise ValueError("provider returned an empty response")
                return schema.model_validate_json(content)
            except Exception as exc:
                status, message, request_id, retry_after = self._error_details(exc)
                reason = f"HTTP {status}: {message}" if status else f"{type(exc).__name__}: {message}"
                errors.append(f"Gemini ({model}): {reason}")
                logger.warning(
                    "Gemini attempt %d/%d failed: %s; request_id=%s",
                    attempt,
                    self.attempts,
                    reason,
                    request_id or "unavailable",
                )
                if status in (400, 401, 403, 404):
                    break
                if attempt < self.attempts and (status is None or status == 408 or status == 429 or status >= 500):
                    delay = min(15 * (2 ** (attempt - 1)), 60)
                    if retry_after:
                        try:
                            delay = min(max(float(retry_after), 1.0), 120.0)
                        except ValueError:
                            pass
                    delay += secrets.randbelow(3000) / 1000
                    logger.info("Retrying Gemini in %.1f seconds.", delay)
                    time.sleep(delay)
                elif attempt < self.attempts:
                    break
        self.unavailable[model] = errors[-1]
        raise AIError("Gemini failed. " + " | ".join(errors[-3:]))

    def missing_models(self) -> list[str]:
        return [] if "Gemini" in self._clients else [self.models["Gemini"]]
