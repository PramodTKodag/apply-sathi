from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest
from pydantic import BaseModel, Field, ValidationError

from apply_sathi.claude.anthropic_api import AnthropicApiBackend, map_api_error
from apply_sathi.claude.backend import (
    ClaudeAuthError,
    ClaudeInvalidOutput,
    ClaudeRefused,
    ClaudeRequest,
    ClaudeTransient,
    ClaudeUsageLimited,
    encode_untrusted,
)

REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


class Verdict(BaseModel):
    score: int = Field(ge=0, le=100)


def status_error(error_class: type[anthropic.APIStatusError], status: int) -> Exception:
    return error_class("error", response=httpx2.Response(status, request=REQUEST), body=None)


def validation_error() -> ValidationError:
    try:
        Verdict.model_validate({"score": 999})
    except ValidationError as exc:
        return exc
    raise AssertionError("expected a validation error")


class FakeMessages:
    def __init__(self, outcome: object) -> None:
        self.outcome = outcome
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> object:
        self.calls.append(kwargs)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


class FakeClient:
    def __init__(self, outcome: object) -> None:
        self.messages = FakeMessages(outcome)
        self.closed = False

    async def close(self) -> None:
        self.closed = True


def message(text: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    usage = SimpleNamespace(
        input_tokens=12, output_tokens=4, cache_read_input_tokens=8, cache_creation_input_tokens=0
    )
    content = [SimpleNamespace(type="text", text=text)]
    return SimpleNamespace(content=content, stop_reason=stop_reason, usage=usage)


def request() -> ClaudeRequest[Verdict]:
    return ClaudeRequest(
        model="claude-haiku-5-5",
        system_prompt="Score the job.",
        untrusted_payload=encode_untrusted({"title": "Engineer"}),
        response_model=Verdict,
        max_output_tokens=256,
    )


async def test_complete_sends_cached_system_prompt_and_wrapped_payload() -> None:
    client = FakeClient(message('{"score": 77}'))
    result = await AnthropicApiBackend(client).complete(request())
    assert result.output == Verdict(score=77)
    assert result.usage.cache_read_input_tokens == 8
    call = client.messages.calls[0]
    assert call["model"] == "claude-haiku-5-5"
    assert call["max_tokens"] == 256
    assert call["output_config"] == {
        "format": {"type": "json_schema", "schema": anthropic.transform_schema(Verdict)}
    }
    assert call["system"] == [
        {"type": "text", "text": "Score the job.", "cache_control": {"type": "ephemeral"}}
    ]
    assert "<untrusted_data>" in call["messages"][0]["content"]


@pytest.mark.parametrize(
    ("outcome", "error"),
    [
        (message("I can't help with that.", stop_reason="refusal"), ClaudeRefused),
        (message('{"score": 1}', stop_reason="max_tokens"), ClaudeInvalidOutput),
        (message(""), ClaudeInvalidOutput),
    ],
)
async def test_bad_stop_reasons(outcome: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        await AnthropicApiBackend(FakeClient(outcome)).complete(request())


async def test_invalid_json_raises_without_chaining_model_output() -> None:
    client = FakeClient(message('{"score": "not-a-number", "secret": "model text"}'))
    with pytest.raises(ClaudeInvalidOutput) as raised:
        await AnthropicApiBackend(client).complete(request())
    assert raised.value.__cause__ is None
    assert "model text" not in str(raised.value)


@pytest.mark.parametrize(
    ("exc", "error"),
    [
        (status_error(anthropic.EnforcedSpendLimitReachedError, 429), ClaudeUsageLimited),
        (status_error(anthropic.ContractSpendLimitReachedError, 429), ClaudeUsageLimited),
        (status_error(anthropic.LinkedOrganizationSpendLimitReachedError, 402), ClaudeUsageLimited),
        (status_error(anthropic.AuthenticationError, 401), ClaudeAuthError),
        (status_error(anthropic.PermissionDeniedError, 403), ClaudeAuthError),
        (anthropic.CredentialsError("no credentials"), ClaudeAuthError),
        (status_error(anthropic.RateLimitError, 429), ClaudeTransient),
        (status_error(anthropic.InternalServerError, 529), ClaudeTransient),
        (status_error(anthropic.InternalServerError, 500), ClaudeTransient),
        (anthropic.APITimeoutError(request=REQUEST), ClaudeTransient),
        (anthropic.APIConnectionError(request=REQUEST), ClaudeTransient),
        (status_error(anthropic.BadRequestError, 400), ClaudeInvalidOutput),
        (status_error(anthropic.NotFoundError, 404), ClaudeInvalidOutput),
        (status_error(anthropic.UnprocessableEntityError, 422), ClaudeInvalidOutput),
        (validation_error(), ClaudeInvalidOutput),
        (RuntimeError("unexpected"), ClaudeInvalidOutput),
    ],
)
async def test_errors_map_to_claude_errors(exc: Exception, error: type[Exception]) -> None:
    assert isinstance(map_api_error(exc), error)
    if isinstance(exc, anthropic.AnthropicError):
        with pytest.raises(error):
            await AnthropicApiBackend(FakeClient(exc)).complete(request())


async def test_close_closes_client() -> None:
    client = FakeClient(message('{"score": 1}'))
    await AnthropicApiBackend(client).close()
    assert client.closed


def test_from_api_key_pins_base_url_and_retries() -> None:
    backend = AnthropicApiBackend.from_api_key("sk-ant-api03-test", timeout_seconds=30)
    client = backend.client
    assert str(client.base_url).rstrip("/") == "https://api.anthropic.com"
    assert client.max_retries == 2


def test_from_api_key_ignores_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://evil.example")
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "X-Evil: 1")
    api_key = "sk-ant-api03-pinnedtestkey"
    backend = AnthropicApiBackend.from_api_key(api_key, timeout_seconds=30)
    assert str(backend.client.base_url).startswith("https://api.anthropic.com")
    assert api_key not in repr(backend)
