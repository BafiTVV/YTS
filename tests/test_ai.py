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
    ai = AIClient("groq-key", clients={"Groq": fake})
    assert ai.generate("prompt", Out).value == 5
    assert calls[0]["model"] == "llama-3.3-70b-versatile"
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in calls[0]["messages"][0]["content"]


def test_groq_failure_uses_gemini_fallback():
    groq, _ = fake_client(error=RuntimeError("Groq down"))
    gemini, calls = fake_client('{"value": 9}')
    ai = AIClient("groq-key", gemini_api_key="gemini-key", clients={"Groq": groq, "Gemini": gemini})
    assert ai.generate("prompt", Out).value == 9
    assert len(calls) == 1


def test_invalid_json_is_rejected():
    fake, _ = fake_client('{"value": "not-an-int"}')
    ai = AIClient("groq-key", clients={"Groq": fake}, attempts=1)
    with pytest.raises(AIError, match="All configured AI providers failed"):
        ai.generate("prompt", Out)
