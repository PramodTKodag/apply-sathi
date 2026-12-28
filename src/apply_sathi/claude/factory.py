"""Build the backend the user chose, prove it works, and cap daily calls."""

from collections.abc import Callable, Mapping
from datetime import date

from pydantic import BaseModel

from apply_sathi.claude.anthropic_api import AnthropicApiBackend
from apply_sathi.claude.backend import (
    ClaudeBackend,
    ClaudeInvalidOutput,
    ClaudeRequest,
    ClaudeResult,
    ClaudeUsageLimited,
    encode_untrusted,
)
from apply_sathi.claude.claude_code import ClaudeCodeBackend
from apply_sathi.config import AppConfig
from apply_sathi.keychain import SecretName, SecretStore
from apply_sathi.store import Store

CLAUDE_CALLS_COUNTER = "claude_calls"
_PING_SYSTEM_PROMPT = "This is a connectivity check. Return ok set to true."


class Ping(BaseModel):
    ok: bool


def build_backend(
    config: AppConfig, secrets: SecretStore, base_env: Mapping[str, str]
) -> ClaudeBackend:
    settings = config.search.claude
    if settings.backend == "anthropic_api":
        api_key = secrets.get(SecretName.ANTHROPIC_API_KEY)
        return AnthropicApiBackend.from_api_key(api_key, timeout_seconds=settings.timeout_seconds)
    return build_claude_code(config, base_env)


def build_claude_code(config: AppConfig, base_env: Mapping[str, str]) -> ClaudeCodeBackend:
    settings = config.search.claude
    work_dir = config.data_dir / "claude-work"
    work_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    work_dir.chmod(0o700)
    return ClaudeCodeBackend(
        cli_path=settings.claude_code.cli_path,
        work_dir=work_dir,
        timeout_seconds=settings.timeout_seconds,
        base_env=base_env,
    )


async def verify_backend(backend: ClaudeBackend, model: str) -> None:
    await backend.preflight()
    result = await backend.complete(
        ClaudeRequest(
            model=model,
            system_prompt=_PING_SYSTEM_PROMPT,
            untrusted_payload=encode_untrusted({"check": "ping"}),
            response_model=Ping,
            max_output_tokens=64,
        )
    )
    if not result.output.ok:
        raise ClaudeInvalidOutput("the connectivity check returned ok=false")


class CallCappedBackend:
    """Counts every call against claude.max_calls_per_day, whichever backend is underneath."""

    def __init__(
        self,
        inner: ClaudeBackend,
        store: Store,
        max_calls_per_day: int,
        today: Callable[[], date],
        counter: str = CLAUDE_CALLS_COUNTER,
    ) -> None:
        self.name = inner.name
        self._inner = inner
        self._store = store
        self._limit = max_calls_per_day
        self._today = today
        self._counter = counter

    async def preflight(self) -> None:
        await self._inner.preflight()

    async def complete[R: BaseModel](self, request: ClaudeRequest[R]) -> ClaudeResult[R]:
        if not self._store.try_consume_daily(self._today(), self._counter, self._limit):
            provider = "Claude" if self._counter == CLAUDE_CALLS_COUNTER else "ChatGPT"
            raise ClaudeUsageLimited(f"daily {provider} call cap of {self._limit} reached")
        return await self._inner.complete(request)

    async def close(self) -> None:
        await self._inner.close()
