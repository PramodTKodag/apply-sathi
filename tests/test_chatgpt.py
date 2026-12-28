"""OAuth and provider switching tested without a live account or job portal."""

import json
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from apply_sathi.chatgpt import auth
from apply_sathi.chatgpt.backend import ChatGPTBackend, _failure, _response_schema
from apply_sathi.chatgpt.fallback import ChatGPTWithFallback
from apply_sathi.claude.backend import (
    ClaudeAuthError,
    ClaudeRequest,
    ClaudeRequestRejected,
    ClaudeTransient,
    ClaudeUsageLimited,
    encode_untrusted,
)
from apply_sathi.claude.factory import Ping
from apply_sathi.config import load_config
from apply_sathi.scoring import FitScore
from apply_sathi.store import Store
from fakes import ScriptedBackend


def test_provider_is_configured_once_for_the_project(make_project: Callable[..., Path]) -> None:
    profile_root = make_project()
    project = profile_root.parents[1]
    provider = project / "config" / "ai.yaml"
    provider.parent.mkdir()
    provider.write_text("provider: chatgpt\n")
    config = load_config(project, profile_root.name)
    assert config.ai.provider == "chatgpt"
    assert config.chatgpt_credentials == project.resolve() / "data" / "chatgpt"
    provider.write_text("provider: claude\n")
    assert load_config(project, profile_root.name).ai.provider == "claude"


def _request() -> ClaudeRequest[Ping]:
    return ClaudeRequest("claude-test", "Synthetic instructions", encode_untrusted({"id": 1}), Ping)


def test_scoring_schema_inlines_nested_objects_and_keeps_local_bounds() -> None:
    schema = _response_schema(FitScore)
    assert "$defs" not in schema
    assert "$ref" not in json.dumps(schema)
    fields = schema["properties"]
    assert fields["score"]["type"] == "integer"
    assert "minimum" not in fields["score"]
    eligibility = fields["eligibility"]
    assert eligibility["additionalProperties"] is False
    assert eligibility["properties"]["bond"]["anyOf"][0]["additionalProperties"] is False
    assert FitScore.model_json_schema()["properties"]["score"]["maximum"] == 100


def test_schema_rejection_is_not_an_authentication_failure() -> None:
    assert isinstance(_failure({"code": "invalid_json_schema"}, 400), ClaudeRequestRejected)


async def test_chatgpt_uses_public_responses_endpoint_and_strict_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("apply_sathi.chatgpt.backend.access_token", lambda _: "test-bearer")

    def respond(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.openai.com/v1/responses"
        assert request.headers["Authorization"] == "Bearer test-bearer"
        payload = json.loads(request.content)
        assert payload["store"] is False and payload["stream"] is True
        assert payload["model"] == "test-chatgpt-model"
        assert payload["text"]["format"]["schema"]["additionalProperties"] is False
        assert "<untrusted_data>" in payload["input"][0]["content"]
        result = {
            "type": "response.completed",
            "response": {
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": '{"ok":true}'},
                        ],
                    }
                ],
                "usage": {"input_tokens": 22, "output_tokens": 4},
            },
        }
        return httpx.Response(200, text=f"data: {json.dumps(result)}\n\n")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        backend = ChatGPTBackend(tmp_path, "test-chatgpt-model", 5, client)
        result = await backend.complete(_request())
    assert result.provider == "chatgpt"
    assert result.output.ok and result.usage.input_tokens == 22


async def test_subscription_limit_inside_the_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("apply_sathi.chatgpt.backend.access_token", lambda _: "test-bearer")
    event = {
        "type": "response.failed",
        "response": {"error": {"code": "subscription_sharing_usage_limit_exceeded"}},
    }

    def respond(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=f"data: {json.dumps(event)}\n\n")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        backend = ChatGPTBackend(tmp_path, "test-chatgpt-model", 5, client)
        with pytest.raises(ClaudeUsageLimited):
            await backend.complete(_request())


async def test_fallback_survives_restart_and_resets_at_scheduled_search() -> None:
    primary = ScriptedBackend(ClaudeUsageLimited("synthetic limit"), {"ok": True})
    claude = ScriptedBackend({"ok": True}, {"ok": True})
    store = Store.in_memory()
    try:
        backend = ChatGPTWithFallback(primary, claude, store)
        assert (await backend.complete(_request())).output.ok
        restarted = ChatGPTWithFallback(primary, claude, store)
        assert (await restarted.complete(_request())).output.ok
        assert len(primary.requests) == 1
        assert len(claude.requests) == 2
        restarted.scheduled_search_started()
        assert (await restarted.complete(_request())).output.ok
        assert len(primary.requests) == 2
        assert restarted.fallback_notice is None
    finally:
        store.close()


async def test_outage_is_retried_and_expired_login_does_not_switch() -> None:
    primary = ScriptedBackend(ClaudeTransient("first"), ClaudeTransient("second"))
    claude = ScriptedBackend({"ok": True})
    backend = ChatGPTWithFallback(primary, claude)
    assert (await backend.complete(_request())).output.ok
    assert len(primary.requests) == 2
    backend.scheduled_search_started()
    primary.queue(ClaudeAuthError("expired"))
    with pytest.raises(ClaudeAuthError):
        await backend.complete(_request())
    assert len(claude.requests) == 1


def test_login_validates_identity_and_rotates_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "chatgpt"
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    client_id = "oaiapp_test"
    claims = {
        "iss": auth.ISSUER,
        "sub": "test-user",
        "aud": client_id,
        "iat": int(time.time()),
        "exp": int(time.time()) + 300,
    }

    monkeypatch.setattr(
        jwt.PyJWKClient,
        "get_signing_key_from_jwt",
        lambda *_: SimpleNamespace(key=key.public_key()),
    )

    def callback(params: dict[str, str]) -> tuple[dict[str, list[str]], str]:
        assert params["client_id"] == auth.INITIAL_CLIENT
        assert params["ext_agent_host_id"].startswith("urn:uuid:")
        assert params["code_challenge_method"] == "S256"
        claims["nonce"] = params["nonce"]
        return {
            "code": ["test-code"],
            "client_id": [client_id],
        }, "http://127.0.0.1:123/auth/callback"

    def exchange(form: dict[str, str]) -> dict:
        assert form["client_id"] == client_id
        if form["grant_type"] == "authorization_code":
            assert form["code"] == "test-code"
            return {
                "token_type": "Bearer",
                "expires_in": 30,
                "id_token": jwt.encode(claims, key, algorithm="RS256", headers={"kid": "test"}),
                "scope": " ".join(auth.PLAN_SCOPES),
                "access_token": "first-access",
                "refresh_token": "first-refresh",
            }
        assert form["refresh_token"] == "first-refresh"
        return {
            "token_type": "Bearer",
            "expires_in": 3600,
            "access_token": "second-access",
            "refresh_token": "second-refresh",
        }

    monkeypatch.setattr(auth, "_browser_callback", callback)
    monkeypatch.setattr(auth, "_exchange", exchange)
    auth.login(directory)
    assert (directory / "session.json").stat().st_mode & 0o777 == 0o600
    assert auth.access_token(directory) == "second-access"
    assert auth.access_token(directory) == "second-access"
    saved = json.loads((directory / "session.json").read_text())
    assert saved["refresh_token"] == "second-refresh"
    auth.logout(directory)
    with pytest.raises(ClaudeAuthError, match="not connected"):
        auth.access_token(directory)
