from types import SimpleNamespace
from typing import ClassVar

import pytest
from pydantic import BaseModel

from yt_automator.ai_client import AIClient
from yt_automator.errors import AIError


class Out(BaseModel):
    value: int


def fake_client(content=None, error=None):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if error:
            raise error
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def test_structured_json_output():
    fake, calls = fake_client('{"value": 5}')
    ai = AIClient("gemini-key", clients={"Gemini": fake})
    assert ai.generate("prompt", Out).value == 5
    assert calls[0]["model"] == "gemini-3.5-flash-lite"
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in calls[0]["messages"][0]["content"]


def test_gemini_failure_is_reported_without_other_provider():
    gemini, _ = fake_client(error=RuntimeError("Gemini down"))
    ai = AIClient("gemini-key", clients={"Gemini": gemini}, attempts=1)
    with pytest.raises(AIError, match="Gemini failed"):
        ai.generate("prompt", Out)


def test_invalid_json_is_rejected():
    fake, _ = fake_client('{"value": "not-an-int"}')
    ai = AIClient("gemini-key", clients={"Gemini": fake}, attempts=1)
    with pytest.raises(AIError, match="Gemini failed"):
        ai.generate("prompt", Out)



def test_transient_503_retries_with_backoff(monkeypatch):
    class ServiceUnavailable(Exception):
        status_code: ClassVar[int] = 503
        body: ClassVar[dict[str, dict[str, str]]] = {
            "error": {"message": "Temporarily overloaded"}
        }
        response: ClassVar[SimpleNamespace] = SimpleNamespace(
            headers={"x-goog-request-id": "req-test"}
        )

    calls = []
    waits = []

    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) < 3:
            raise ServiceUnavailable("service unavailable")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"value": 7}'))]
        )

    monkeypatch.setattr("yt_automator.ai_client.time.sleep", waits.append)
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    ai = AIClient("gemini-key", clients={"Gemini": fake})
    assert ai.generate("prompt", Out).value == 7
    assert len(calls) == 3
    assert len(waits) == 2
    assert waits[0] >= 15
    assert waits[1] >= 30
