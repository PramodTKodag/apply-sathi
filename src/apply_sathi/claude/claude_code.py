"""Claude through the official Claude Code CLI, using the login already on this Mac."""

import asyncio
import contextlib
import json
import logging
import os
import shutil
import signal
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from anthropic import transform_schema
from pydantic import BaseModel, ValidationError

from apply_sathi.claude.backend import (
    ClaudeAuthError,
    ClaudeError,
    ClaudeInvalidOutput,
    ClaudeRefused,
    ClaudeRequest,
    ClaudeResult,
    ClaudeTransient,
    ClaudeUsage,
    ClaudeUsageLimited,
    build_user_message,
)
from apply_sathi.redaction import redact

logger = logging.getLogger(__name__)

# USER and LOGNAME let Claude Code find the user's login in the macOS Keychain.
ENV_ALLOWLIST = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR")
SUBSCRIPTION_AUTH_METHODS = frozenset({"oauth_token", "claude.ai"})
_LIMIT_MARKERS = (
    "usage limit",
    "hit your limit",
    "limit reached",
    "rate limit",
    "weekly limit",
    "out of extra usage",
    "429",
)
_AUTH_MARKERS = (
    "not logged in",
    "/login",
    "invalid api key",
    "authentication",
    "unauthorized",
    "oauth token",
    "expired",
    "401",
    "403",
)
_DETAIL_LIMIT = 300


def _safe(text: str) -> str:
    """Redact secret-shaped text and bound the length before it reaches an exception or log."""
    return redact(text)[:_DETAIL_LIMIT]


def classify_failure(detail: str) -> ClaudeError:
    cleaned = _safe(detail).strip()
    lowered = cleaned.lower()
    if any(marker in lowered for marker in _LIMIT_MARKERS):
        return ClaudeUsageLimited(f"Claude Code usage limit: {cleaned}")
    if any(marker in lowered for marker in _AUTH_MARKERS):
        return ClaudeAuthError(f"Claude Code login problem: {cleaned}")
    return ClaudeTransient(f"Claude Code call failed: {cleaned or 'no output'}")


def _usage(raw: object) -> ClaudeUsage:
    values = raw if isinstance(raw, dict) else {}
    return ClaudeUsage(
        input_tokens=int(values.get("input_tokens", 0)),
        output_tokens=int(values.get("output_tokens", 0)),
        cache_read_input_tokens=int(values.get("cache_read_input_tokens", 0)),
        cache_creation_input_tokens=int(values.get("cache_creation_input_tokens", 0)),
    )


def _envelope_subtype(stdout: str) -> str:
    """Subtype of the CLI result envelope for logging; never the model's answer text."""
    try:
        envelope = json.loads(stdout)
    except json.JSONDecodeError:
        return "unparseable"
    if not isinstance(envelope, dict):
        return "unparseable"
    return _safe(str(envelope.get("subtype", ""))) or "none"


def parse_cli_result[R: BaseModel](
    stdout: str,
    stderr: str,
    response_model: type[R],
) -> ClaudeResult[R]:
    try:
        envelope = json.loads(stdout)
    except json.JSONDecodeError:
        raise classify_failure(stderr or stdout) from None
    if not isinstance(envelope, dict):
        raise ClaudeInvalidOutput("Claude Code output is not a JSON object")
    subtype = str(envelope.get("subtype", ""))
    if envelope.get("is_error") or subtype != "success":
        if "structured_output" in subtype:
            raise ClaudeInvalidOutput(
                f"Claude Code could not produce valid output ({_safe(subtype)})"
            )
        raise classify_failure(f"{subtype} {envelope.get('result', '')} {stderr}")
    if envelope.get("stop_reason") == "refusal":
        raise ClaudeRefused("Claude declined this request")
    structured = envelope.get("structured_output")
    if structured is None:
        raise ClaudeInvalidOutput("Claude Code returned no structured_output")
    try:
        output = response_model.model_validate(structured)
    except ValidationError as exc:
        raise ClaudeInvalidOutput(
            f"structured output failed validation ({exc.error_count()} error(s))"
        ) from None
    return ClaudeResult(output=output, usage=_usage(envelope.get("usage")))


async def _kill_process_group(process: asyncio.subprocess.Process) -> None:
    """SIGKILL the CLI's whole process group, even when the CLI itself has already exited.

    A grandchild can outlive its leader and keep the pipes open, so this runs on every
    call that did not complete. ProcessLookupError means the group is already empty.
    The leader is reaped only if asyncio has not collected its exit status yet.
    """
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    if process.returncode is None:
        await process.wait()


class ClaudeCodeBackend:
    name = "claude_code"

    def __init__(
        self,
        *,
        cli_path: str,
        work_dir: Path,
        timeout_seconds: float,
        base_env: Mapping[str, str],
    ) -> None:
        self._cli_path = cli_path
        self._work_dir = work_dir
        self._timeout = timeout_seconds
        self._base_env = dict(base_env)

    def child_env(self) -> dict[str, str]:
        return {name: self._base_env[name] for name in ENV_ALLOWLIST if self._base_env.get(name)}

    def completion_args(self, request: ClaudeRequest[Any], system_prompt_path: Path) -> list[str]:
        schema = json.dumps(transform_schema(request.response_model))
        return [
            "-p",
            "--output-format",
            "json",
            "--json-schema",
            schema,
            "--model",
            request.model,
            "--system-prompt-file",
            str(system_prompt_path),
            "--tools",
            "",
            "--safe-mode",
            "--strict-mcp-config",
            "--setting-sources",
            "local",
            "--no-session-persistence",
            "--disable-slash-commands",
        ]

    async def preflight(self) -> None:
        _, stdout, stderr = await self._run(["auth", "status"], "")
        try:
            status = json.loads(stdout)
        except json.JSONDecodeError:
            detail = _safe(stderr or stdout)
            raise ClaudeAuthError(f"`claude auth status` failed: {detail}") from None
        if not status.get("loggedIn"):
            raise ClaudeAuthError(
                "Claude Code is not logged in on this Mac. Run `claude` in a terminal and log in "
                "with your Claude subscription (/login)."
            )
        method = status.get("authMethod")
        if method not in SUBSCRIPTION_AUTH_METHODS:
            safe_method = _safe(str(method))
            raise ClaudeAuthError(
                f"Claude Code reports auth method {safe_method!r}; a subscription login is required"
            )

    async def complete[R: BaseModel](self, request: ClaudeRequest[R]) -> ClaudeResult[R]:
        descriptor, raw_path = tempfile.mkstemp(dir=self._work_dir, prefix="system-", suffix=".txt")
        prompt_path = Path(raw_path)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(request.system_prompt)
            code, stdout, stderr = await self._run(
                self.completion_args(request, prompt_path),
                build_user_message(request.untrusted_payload),
            )
        finally:
            await asyncio.to_thread(prompt_path.unlink, missing_ok=True)
        try:
            return parse_cli_result(stdout, stderr, request.response_model)
        except ClaudeError as exc:
            logger.warning(
                "Claude Code call failed: %s (subtype=%s, exit=%s)",
                type(exc).__name__,
                _envelope_subtype(stdout),
                code,
            )
            raise

    async def close(self) -> None:
        return None

    async def _run(self, args: list[str], stdin_text: str) -> tuple[int, str, str]:
        executable = shutil.which(self._cli_path, path=self._base_env.get("PATH"))
        if executable is None:
            raise ClaudeAuthError(f"Claude Code CLI {self._cli_path!r} was not found on PATH")
        process = await asyncio.create_subprocess_exec(
            executable,
            *args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self._work_dir,
            env=self.child_env(),
            start_new_session=True,
        )
        completed = False
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(stdin_text.encode("utf-8")), timeout=self._timeout
            )
            completed = True
        except TimeoutError:
            raise ClaudeTransient(f"Claude Code did not answer within {self._timeout:g}s") from None
        finally:
            if not completed:
                await _kill_process_group(process)
        return (
            process.returncode or 0,
            stdout.decode("utf-8", errors="replace"),
            stderr.decode("utf-8", errors="replace"),
        )
