from datetime import date
from pathlib import Path

import pytest

from apply_sathi.claude.anthropic_api import AnthropicApiBackend
from apply_sathi.claude.backend import ClaudeInvalidOutput, ClaudeUsageLimited
from apply_sathi.claude.claude_code import ClaudeCodeBackend
from apply_sathi.claude.factory import CallCappedBackend, Ping, build_backend, verify_backend
from apply_sathi.config import AppConfig
from apply_sathi.keychain import SecretName, SecretStore, SecretUnavailable
from apply_sathi.store import Store
from conftest import TEST_PROFILE_ID
from fakes import ScriptedBackend
from test_keychain import MemoryKeyring

DAY = date(2026, 12, 8)


def secrets_with(**values: str) -> SecretStore:
    store = SecretStore(TEST_PROFILE_ID, MemoryKeyring())
    for name, value in values.items():
        store.set(SecretName(name), value)
    return store


def with_backend(config: AppConfig, backend: str) -> AppConfig:
    claude = config.search.claude.model_copy(update={"backend": backend})
    search = config.search.model_copy(update={"claude": claude})
    return config.model_copy(update={"search": search})


def test_builds_claude_code_backend_with_an_empty_keychain(app_config: AppConfig) -> None:
    backend = build_backend(app_config, secrets_with(), {"PATH": "/usr/bin"})
    assert isinstance(backend, ClaudeCodeBackend)
    work_dir: Path = app_config.data_dir / "claude-work"
    assert work_dir.is_dir()
    assert (work_dir.stat().st_mode & 0o777) == 0o700
    assert not (app_config.data_dir / "claude-config").exists()


def test_builds_api_backend(app_config: AppConfig) -> None:
    secrets = secrets_with(anthropic_api_key="sk-ant-api03-x")
    backend = build_backend(with_backend(app_config, "anthropic_api"), secrets, {})
    assert isinstance(backend, AnthropicApiBackend)


def test_missing_api_key_is_reported(app_config: AppConfig) -> None:
    with pytest.raises(SecretUnavailable, match="secrets set anthropic"):
        build_backend(with_backend(app_config, "anthropic_api"), secrets_with(), {})


async def test_verify_backend_runs_preflight_and_ping() -> None:
    backend = ScriptedBackend(Ping(ok=True))
    await verify_backend(backend, "claude-haiku-5-5")
    assert backend.preflights == 1
    assert backend.requests[0].model == "claude-haiku-5-5"


async def test_verify_backend_rejects_false_ping() -> None:
    with pytest.raises(ClaudeInvalidOutput):
        await verify_backend(ScriptedBackend(Ping(ok=False)), "claude-haiku-5-5")


async def test_call_cap_stops_after_limit() -> None:
    inner = ScriptedBackend(Ping(ok=True), Ping(ok=True), Ping(ok=True))
    capped = CallCappedBackend(inner, Store.in_memory(), max_calls_per_day=2, today=lambda: DAY)
    await verify_backend(capped, "m")
    await verify_backend(capped, "m")
    with pytest.raises(ClaudeUsageLimited, match="daily Claude call cap"):
        await verify_backend(capped, "m")
    assert len(inner.requests) == 2
