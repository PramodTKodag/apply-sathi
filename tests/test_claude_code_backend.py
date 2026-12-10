import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

import pytest
from pydantic import BaseModel, Field

from apply_sathi.claude.backend import (
    ClaudeAuthError,
    ClaudeError,
    ClaudeInvalidOutput,
    ClaudeRefused,
    ClaudeRequest,
    ClaudeTransient,
    ClaudeUsageLimited,
    encode_untrusted,
)
from apply_sathi.claude.claude_code import ClaudeCodeBackend, classify_failure

FAKE_CLI = """#!{python}
import json, os, pathlib, subprocess, sys, time
here = pathlib.Path(__file__).parent
behaviour = json.loads((here / "behaviour.json").read_text())
args = sys.argv[1:]
record = {{"argv": args, "env": dict(os.environ), "cwd": os.getcwd(), "stdin": sys.stdin.read()}}
if "--system-prompt-file" in args:
    prompt_path = pathlib.Path(args[args.index("--system-prompt-file") + 1])
    record["system_prompt"] = prompt_path.read_text()
    record["system_prompt_path"] = str(prompt_path)
(here / "record.json").write_text(json.dumps(record))
(here / "pid").write_text(str(os.getpid()))
if behaviour.get("grandchild"):
    grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    (here / "grandchild_pid").write_text(str(grandchild.pid))
time.sleep(behaviour.get("sleep", 0))
if args[:2] == ["auth", "status"]:
    print(json.dumps(behaviour["auth_status"]))
    sys.exit(0)
sys.stderr.write(behaviour.get("stderr", ""))
sys.stdout.write(behaviour.get("stdout", ""))
sys.exit(behaviour.get("exit", 0))
"""

LOOKALIKE_TOKEN = "sk-ant-oat01-leaked-value"


class Verdict(BaseModel):
    score: int = Field(ge=0, le=100)


class FakeCli:
    def __init__(self, bin_dir: Path) -> None:
        self.bin_dir = bin_dir

    def behave(self, **behaviour: object) -> None:
        (self.bin_dir / "behaviour.json").write_text(json.dumps(behaviour))

    def record(self) -> dict:
        return json.loads((self.bin_dir / "record.json").read_text())

    def pid(self) -> int:
        return int((self.bin_dir / "pid").read_text())

    def grandchild_pid(self) -> int:
        return int((self.bin_dir / "grandchild_pid").read_text())

    def wait_for_pid(self, timeout: float) -> int:
        deadline = time.monotonic() + timeout
        while not (self.bin_dir / "pid").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("fake CLI never wrote its pid")
            time.sleep(0.05)
        return self.pid()


@pytest.fixture
def fake_cli(tmp_path: Path) -> FakeCli:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "claude"
    script.write_text(FAKE_CLI.format(python=sys.executable))
    script.chmod(0o755)
    return FakeCli(bin_dir)


def make_backend(
    tmp_path: Path,
    fake_cli: FakeCli,
    timeout: float = 10.0,
    extra_env: dict[str, str] | None = None,
) -> ClaudeCodeBackend:
    work_dir = tmp_path / "claude-work"
    work_dir.mkdir(exist_ok=True)
    return ClaudeCodeBackend(
        cli_path="claude",
        work_dir=work_dir,
        timeout_seconds=timeout,
        base_env={
            "PATH": str(fake_cli.bin_dir),
            "HOME": str(tmp_path),
            "ANTHROPIC_API_KEY": "sk-ant-api03-must-not-leak",
            "ANTHROPIC_AUTH_TOKEN": "must-not-leak",
            "CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat01-must-not-leak",
            "CLAUDE_CONFIG_DIR": "/somewhere/else",
            "UNRELATED_SECRET": "must-not-leak",
            **(extra_env or {}),
        },
    )


def assert_process_gone(pid: int, timeout: float = 5.0) -> None:
    """Poll until the pid is gone; a killed child may briefly linger until its parent reaps it."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        if time.monotonic() > deadline:
            pytest.fail(f"process {pid} is still alive")
        time.sleep(0.05)


def envelope(structured: object, **overrides: object) -> str:
    body = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "stop_reason": "tool_use",
        "result": "",
        "structured_output": structured,
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_input_tokens": 3,
            "cache_creation_input_tokens": 0,
        },
    }
    body.update(overrides)
    return json.dumps(body)


def request() -> ClaudeRequest[Verdict]:
    return ClaudeRequest(
        model="claude-haiku-5-5",
        system_prompt="Score the job.",
        untrusted_payload=encode_untrusted({"title": "Engineer"}),
        response_model=Verdict,
    )


def test_child_env_is_allow_listed(tmp_path: Path, fake_cli: FakeCli) -> None:
    env = make_backend(tmp_path, fake_cli).child_env()
    assert env == {"PATH": str(fake_cli.bin_dir), "HOME": str(tmp_path)}


def test_child_env_passes_the_user_identity_for_the_keychain_login(
    tmp_path: Path, fake_cli: FakeCli
) -> None:
    backend = make_backend(
        tmp_path, fake_cli, extra_env={"USER": "tester", "LOGNAME": "tester", "LANG": "en_US.UTF-8"}
    )
    env = backend.child_env()
    assert env["USER"] == "tester"
    assert env["LOGNAME"] == "tester"
    assert env["LANG"] == "en_US.UTF-8"


def test_child_env_never_carries_credentials_or_config_overrides(
    tmp_path: Path, fake_cli: FakeCli
) -> None:
    env = make_backend(tmp_path, fake_cli).child_env()
    for name in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CLAUDE_CONFIG_DIR",
        "UNRELATED_SECRET",
    ):
        assert name not in env


async def test_complete_success(tmp_path: Path, fake_cli: FakeCli) -> None:
    fake_cli.behave(stdout=envelope({"score": 81}))
    result = await make_backend(tmp_path, fake_cli).complete(request())
    assert result.output == Verdict(score=81)
    assert result.usage.cache_read_input_tokens == 3
    record = fake_cli.record()
    argv = record["argv"]
    for flag in (
        "-p",
        "--safe-mode",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--disable-slash-commands",
    ):
        assert flag in argv
    assert argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--model") + 1] == "claude-haiku-5-5"
    assert argv[argv.index("--setting-sources") + 1] == "local"
    assert "--bare" not in argv
    assert argv[argv.index("--output-format") + 1] == "json"
    assert json.loads(argv[argv.index("--json-schema") + 1])["additionalProperties"] is False
    assert "Score the job." not in argv
    assert record["system_prompt"] == "Score the job."
    assert not await asyncio.to_thread(os.path.exists, record["system_prompt_path"])
    assert record["cwd"] == str((tmp_path / "claude-work").resolve())
    assert "<untrusted_data>" in record["stdin"]
    assert "ANTHROPIC_API_KEY" not in record["env"]
    assert "ANTHROPIC_AUTH_TOKEN" not in record["env"]
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in record["env"]
    assert "CLAUDE_CONFIG_DIR" not in record["env"]
    assert "UNRELATED_SECRET" not in record["env"]


@pytest.mark.parametrize(
    ("stdout", "stderr", "error"),
    [
        (
            envelope(
                None, is_error=True, subtype="error", result="Not logged in · Please run /login"
            ),
            "",
            ClaudeAuthError,
        ),
        (
            envelope(
                None,
                is_error=True,
                subtype="error",
                result="Claude usage limit reached. Resets 5pm",
            ),
            "",
            ClaudeUsageLimited,
        ),
        (
            envelope(None, is_error=True, subtype="error", result="API Error: 529 overloaded"),
            "",
            ClaudeTransient,
        ),
        (envelope({"score": 1}, stop_reason="refusal"), "", ClaudeRefused),
        (envelope(None), "", ClaudeInvalidOutput),
        (envelope({"score": 500}), "", ClaudeInvalidOutput),
        (
            envelope(None, is_error=True, subtype="error_max_structured_output_retries"),
            "",
            ClaudeInvalidOutput,
        ),
        ("not json", "Invalid API key", ClaudeAuthError),
    ],
)
async def test_failures_map_to_claude_errors(
    tmp_path: Path, fake_cli: FakeCli, stdout: str, stderr: str, error: type[Exception]
) -> None:
    fake_cli.behave(stdout=stdout, stderr=stderr, exit=1 if stdout == "not json" else 0)
    with pytest.raises(error):
        await make_backend(tmp_path, fake_cli).complete(request())


async def test_invalid_structured_output_is_not_chained_to_the_validation_error(
    tmp_path: Path, fake_cli: FakeCli
) -> None:
    fake_cli.behave(stdout=envelope({"score": 500}), stderr="", exit=0)
    with pytest.raises(ClaudeInvalidOutput) as raised:
        await make_backend(tmp_path, fake_cli).complete(request())
    assert raised.value.__cause__ is None
    assert raised.value.__suppress_context__


async def test_failure_never_leaks_token_shaped_text(
    tmp_path: Path, fake_cli: FakeCli, caplog: pytest.LogCaptureFixture
) -> None:
    fake_cli.behave(stdout="not json", stderr=f"token={LOOKALIKE_TOKEN}", exit=1)
    with caplog.at_level(logging.WARNING), pytest.raises(ClaudeError) as info:
        await make_backend(tmp_path, fake_cli).complete(request())
    assert LOOKALIKE_TOKEN not in str(info.value)
    assert "Claude Code call failed" in caplog.text
    assert LOOKALIKE_TOKEN not in caplog.text


async def test_failed_run_removes_prompt_file(tmp_path: Path, fake_cli: FakeCli) -> None:
    fake_cli.behave(stdout="not json", stderr="boom", exit=1)
    with pytest.raises(ClaudeTransient):
        await make_backend(tmp_path, fake_cli).complete(request())
    assert not await asyncio.to_thread(os.path.exists, fake_cli.record()["system_prompt_path"])


async def test_timeout_kills_process_and_is_transient(tmp_path: Path, fake_cli: FakeCli) -> None:
    fake_cli.behave(stdout=envelope({"score": 1}), sleep=5)
    with pytest.raises(ClaudeTransient, match="did not answer"):
        await make_backend(tmp_path, fake_cli, timeout=0.5).complete(request())
    await asyncio.to_thread(assert_process_gone, fake_cli.pid())
    assert not await asyncio.to_thread(os.path.exists, fake_cli.record()["system_prompt_path"])


async def test_timeout_kills_grandchild_after_leader_exits(
    tmp_path: Path, fake_cli: FakeCli
) -> None:
    # The leader exits at once, but its grandchild inherits the stdout pipe and keeps it open,
    # so the call only ends by timeout. The group kill must still reach the grandchild.
    fake_cli.behave(stdout=envelope({"score": 1}), grandchild=True)
    with pytest.raises(ClaudeTransient, match="did not answer"):
        await make_backend(tmp_path, fake_cli, timeout=1.0).complete(request())
    await asyncio.to_thread(assert_process_gone, fake_cli.pid())
    await asyncio.to_thread(assert_process_gone, fake_cli.grandchild_pid())


async def test_cancelled_call_kills_process(tmp_path: Path, fake_cli: FakeCli) -> None:
    fake_cli.behave(stdout=envelope({"score": 1}), sleep=30)
    task = asyncio.create_task(make_backend(tmp_path, fake_cli).complete(request()))
    pid = await asyncio.to_thread(fake_cli.wait_for_pid, 10.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.to_thread(assert_process_gone, pid)


async def test_missing_cli_is_auth_error(tmp_path: Path, fake_cli: FakeCli) -> None:
    (fake_cli.bin_dir / "claude").unlink()
    with pytest.raises(ClaudeAuthError, match="not found"):
        await make_backend(tmp_path, fake_cli).complete(request())


@pytest.mark.parametrize(
    ("status", "ok"),
    [
        ({"loggedIn": True, "authMethod": "oauth_token"}, True),
        ({"loggedIn": True, "authMethod": "claude.ai"}, True),
        ({"loggedIn": True, "authMethod": "api_key"}, False),
        ({"loggedIn": False, "authMethod": "none"}, False),
    ],
)
async def test_preflight_requires_subscription_login(
    tmp_path: Path, fake_cli: FakeCli, status: dict, ok: bool
) -> None:
    fake_cli.behave(auth_status=status)
    backend = make_backend(tmp_path, fake_cli)
    if ok:
        await backend.preflight()
        assert fake_cli.record()["argv"] == ["auth", "status"]
    else:
        with pytest.raises(ClaudeAuthError):
            await backend.preflight()


async def test_preflight_tells_the_user_to_log_in_when_logged_out(
    tmp_path: Path, fake_cli: FakeCli
) -> None:
    fake_cli.behave(auth_status={"loggedIn": False, "authMethod": "none"})
    with pytest.raises(ClaudeAuthError) as info:
        await make_backend(tmp_path, fake_cli).preflight()
    assert str(info.value) == (
        "Claude Code is not logged in on this Mac. Run `claude` in a terminal and log in "
        "with your Claude subscription (/login)."
    )


def test_classify_failure_prefers_limit_markers() -> None:
    assert isinstance(classify_failure("You've hit your limit · resets 3am"), ClaudeUsageLimited)
    assert isinstance(classify_failure("OAuth token has expired"), ClaudeAuthError)
    assert isinstance(classify_failure("socket hang up"), ClaudeTransient)
