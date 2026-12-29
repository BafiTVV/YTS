from types import SimpleNamespace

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
    assert calls[0]["model"] == "gemini-helium"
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
