from types import SimpleNamespace

import pytest
from openai import AuthenticationError
from pydantic import BaseModel

from yt_automator.ai_client import AIClient
from yt_automator.errors import AIError


class Out(BaseModel):
    value: int


def fake_client(parsed=None, error=None):
    calls = []

    def parse(**kwargs):
        calls.append(kwargs)
        if error:
            raise error
        message = SimpleNamespace(parsed=parsed, refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    completions = SimpleNamespace(parse=parse)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions)), calls


def test_structured_output():
    fake, calls = fake_client(Out(value=5))
    ai = AIClient("k", "gpt-4.1-mini", client=fake)

    assert ai.generate("prompt", Out).value == 5
    assert calls[0]["model"] == "gpt-4.1-mini"
    assert calls[0]["response_format"] is Out


def test_missing_structured_response_is_reported():
    fake, _ = fake_client()
    ai = AIClient("k", "gpt-4.1-mini", client=fake)

    with pytest.raises(AIError, match="no structured response"):
        ai.generate("prompt", Out)


def test_invalid_api_key_is_reported():
    httpx = __import__("httpx")
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx.Response(401, request=request)
    error = AuthenticationError("bad key", response=response, body=None)
    fake, calls = fake_client(error=error)
    ai = AIClient("k", "gpt-4.1-mini", client=fake)

    with pytest.raises(AIError, match="OPENAI_API_KEY"):
        ai.generate("prompt", Out)

    assert len(calls) == 1
