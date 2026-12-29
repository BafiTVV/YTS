"""OpenAI client with schema-validated structured output and retries."""
from __future__ import annotations

import logging
import secrets
import time
from typing import TypeVar

import httpx
from openai import APIConnectionError, APIStatusError, AuthenticationError, OpenAI, RateLimitError
from pydantic import BaseModel, ValidationError

from yt_automator.errors import AIError

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)
_TRANSIENT_CODES = {408, 409, 429, 500, 502, 503, 504}
class AIClient:
    def __init__(self, api_key: str, model: str = "gpt-4.1-mini", *, attempts: int = 3, client: OpenAI | None = None):
        self.model, self.attempts = model, attempts
        self.unavailable: dict[str, str] = {}
        self._client = client or OpenAI(api_key=api_key, timeout=120.0, max_retries=0)
    def generate(self, prompt: str, schema: type[T], *, temperature: float = 1.0, writer: bool = False) -> T:
        del writer
        last_error: Exception | None = None
        for attempt in range(1, self.attempts + 1):
            try:
                response = self._client.chat.completions.parse(
                    model=self.model, messages=[{"role": "user", "content": prompt}],
                    response_format=schema, temperature=temperature)
                message = response.choices[0].message
                if message.refusal:
                    raise AIError(f"OpenAI refused the request: {message.refusal}")
                if message.parsed is None:
                    raise AIError("OpenAI returned no structured response")
                return message.parsed
            except AuthenticationError as exc:
                raise AIError("OpenAI rejected OPENAI_API_KEY. Check the GitHub Secret.") from exc
            except RateLimitError as exc:
                raise AIError("OpenAI rate limit or spending limit reached. Check API billing and limits.") from exc
            except APIStatusError as exc:
                last_error = exc
                if exc.status_code not in _TRANSIENT_CODES:
                    raise AIError(f"OpenAI API error HTTP {exc.status_code}: {exc}") from exc
                reason = f"HTTP {exc.status_code}"
            except (APIConnectionError, httpx.TimeoutException, ValidationError) as exc:
                last_error, reason = exc, type(exc).__name__
            logger.warning("OpenAI attempt %d/%d failed: %s", attempt, self.attempts, reason)
            if attempt < self.attempts:
                time.sleep(min(2 ** attempt, 8) + secrets.randbelow(1000) / 1000)
        raise AIError(f"OpenAI failed after {self.attempts} attempts. Last error: {last_error}") from last_error
    def missing_models(self) -> list[str]:
        return []
