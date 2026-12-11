import asyncio
import logging
import os
import plistlib
import signal
import stat
import subprocess
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from telegram.error import Conflict, NetworkError

from apply_sathi import __version__, cli, profile_commands
from apply_sathi.browser import TargetClosedError
from apply_sathi.config import AppConfig
from apply_sathi.keychain import SecretName, SecretStore
from apply_sathi.launch_agent import LABEL, ServiceDisabledError
from apply_sathi.logging_setup import RedactingFilter
from apply_sathi.portals.base import PageLayoutChanged, PortalBlocked
from apply_sathi.run_lock import hold_run_lock
from apply_sathi.runtime import StartupProblem, open_store
from apply_sathi.store import Setting
from apply_sathi.telegram_bot import LinkCandidate, TelegramUnavailable
from conftest import TEST_PROFILE_ID
from fakes import TELEGRAM_TOKEN, link_telegram
from test_keychain import MemoryKeyring


@pytest.fixture(autouse=True)
def isolated_process_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """`main` sets up logging and reads the home folder; keep both away from the real ones."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    root_logger = logging.getLogger()
    handlers, level = root_logger.handlers[:], root_logger.level
    yield
    for handler in root_logger.handlers:
        if handler not in handlers:
            handler.close()
    root_logger.handlers[:] = handlers
    root_logger.setLevel(level)


@pytest.fixture
def keychain(monkeypatch: pytest.MonkeyPatch) -> SecretStore:
    secrets = SecretStore(TEST_PROFILE_ID, MemoryKeyring())
    monkeypatch.setattr(cli, "SecretStore", lambda profile_id: secrets)
    return secrets


def run_cli(root: Path, *args: str) -> int:
    return cli.main(["--root", str(root), *args])


def test_version_flag_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--version"])
    assert exit_info.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_secrets_set_saves_without_printing(
    tmp_path: Path,
    keychain: SecretStore,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    make_project: Callable[..., Path],
) -> None:
    make_project()
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt: TELEGRAM_TOKEN)
    assert run_cli(tmp_path, "secrets", "set", "telegram") == 0
    assert keychain.get(SecretName.TELEGRAM_BOT_TOKEN) == TELEGRAM_TOKEN
    captured = capsys.readouterr()
    assert TELEGRAM_TOKEN not in captured.out + captured.err


def test_secrets_set_saves_into_the_chosen_profile(
    make_project: Callable[..., Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    make_project()
    beta = tmp_path / "profiles" / "beta"
    beta.mkdir()
    backend = MemoryKeyring()
    monkeypatch.setattr(cli, "SecretStore", lambda profile_id: SecretStore(profile_id, backend))
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt: TELEGRAM_TOKEN)

    assert run_cli(tmp_path, "secrets", "set", "telegram", "--profile", "beta") == 0

    assert backend.items[("apply-sathi/beta", "telegram_bot_token")] == TELEGRAM_TOKEN
    assert ("apply-sathi/test-user", "telegram_bot_token") not in backend.items


def test_secrets_set_asks_before_saving_an_odd_value(
    tmp_path: Path,
    keychain: SecretStore,
    monkeypatch: pytest.MonkeyPatch,
    make_project: Callable[..., Path],
) -> None:
    make_project()
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt: "not-a-token")
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert run_cli(tmp_path, "secrets", "set", "anthropic") == 1
    assert not keychain.has(SecretName.ANTHROPIC_API_KEY)


def test_missing_config_exits_78(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "profiles" / "alpha").mkdir(parents=True)
    assert run_cli(tmp_path, "status", "--profile", "alpha") == 78
    assert "apply-sathi profile create" in capsys.readouterr().err


@pytest.mark.parametrize("pick", [("--profile", "beta"), ()])
def test_a_symlinked_profile_is_refused(
    app_config: AppConfig,
    repo_root: Path,
    capsys: pytest.CaptureFixture[str],
    pick: tuple[str, ...],
) -> None:
    """profiles/beta -> profiles/test-user would run beta on test-user's data."""
    (repo_root / "profiles" / "beta").symlink_to(app_config.root)
    (repo_root / "profiles" / "active").write_text("beta\n")

    assert run_cli(repo_root, "status", *pick) == 78

    assert "symlink" in capsys.readouterr().err
    assert not app_config.data_dir.exists()


def test_resume_clears_the_pause(app_config: AppConfig, repo_root: Path) -> None:
    store = open_store(app_config)
    store.set_setting(Setting.PAUSED_REASON, "captcha")
    store.set_setting(Setting.CONSECUTIVE_FAILURES, "3")
    store.close()

    assert run_cli(repo_root, "resume") == 0

    store = open_store(app_config)
    assert store.get_setting(Setting.PAUSED_REASON) is None
    assert store.get_setting(Setting.CONSECUTIVE_FAILURES) == "0"
    store.close()


def test_status_reports_pause_and_cap(
    app_config: AppConfig, capsys: pytest.CaptureFixture[str], repo_root: Path
) -> None:
    store = open_store(app_config)
    store.set_setting(Setting.PAUSED_REASON, "captcha on naukri")
    store.close()
    assert run_cli(repo_root, "status") == 0
    out = capsys.readouterr().out
    assert "Paused: captcha on naukri" in out
    assert "Applied today: 0 of 15" in out
    assert "Claude: your Claude Code login" in out


def test_run_exits_78_and_lists_setup_steps(
    app_config: AppConfig,
    keychain: SecretStore,
    capsys: pytest.CaptureFixture[str],
    repo_root: Path,
) -> None:
    assert run_cli(repo_root, "run") == 78
    err = capsys.readouterr().err
    assert "apply-sathi secrets set telegram --profile test-user" in err
    assert "apply-sathi telegram link --profile test-user" in err


def test_install_service_refuses_while_setup_incomplete(
    app_config: AppConfig, keychain: SecretStore, monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    def fail_install(*args: object, **kwargs: object) -> None:
        raise AssertionError("must not install")

    monkeypatch.setattr(profile_commands, "install", fail_install)
    assert run_cli(repo_root, "install-service") == 78


def fill_keychain(keychain: SecretStore) -> None:
    keychain.set(SecretName.TELEGRAM_BOT_TOKEN, TELEGRAM_TOKEN)


def test_install_service_creates_the_log_dir_and_installs(
    app_config: AppConfig, keychain: SecretStore, monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    fill_keychain(keychain)
    link_telegram(app_config)
    # Without `main`'s own log setup, only install-service itself can create the log folder.
    monkeypatch.setattr(cli, "setup_logging", lambda log_dir, verbose: RedactingFilter())
    installed: dict[str, Any] = {}

    def fake_install(plist: bytes, path: Path) -> None:
        installed["plist"] = plist
        installed["path"] = path
        installed["log_dir_mode"] = stat.S_IMODE((app_config.data_dir / "logs").stat().st_mode)

    monkeypatch.setattr(profile_commands, "install", fake_install)

    assert run_cli(repo_root, "install-service") == 0

    assert installed["path"] == Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
    assert str(app_config.data_dir / "logs" / "launchd.out.log").encode() in installed["plist"]
    assert installed["log_dir_mode"] == 0o700
    assert TELEGRAM_TOKEN.encode() not in installed["plist"]
    assert plistlib.loads(installed["plist"])["ProgramArguments"][-2:] == [
        "--profile",
        TEST_PROFILE_ID,
    ]


def test_install_service_reports_a_launchctl_failure(
    app_config: AppConfig,
    keychain: SecretStore,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    repo_root: Path,
) -> None:
    fill_keychain(keychain)
    link_telegram(app_config)

    def failing_install(plist: bytes, path: Path) -> None:
        raise subprocess.CalledProcessError(5, ["launchctl"])

    monkeypatch.setattr(profile_commands, "install", failing_install)

    assert run_cli(repo_root, "install-service") == 1
    assert "exit 5" in capsys.readouterr().err


def test_install_service_says_how_to_turn_on_a_disabled_service(
    app_config: AppConfig,
    keychain: SecretStore,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    repo_root: Path,
) -> None:
    fill_keychain(keychain)
    link_telegram(app_config)

    def disabled_install(plist: bytes, path: Path) -> None:
        raise ServiceDisabledError("turn it back on with `launchctl enable gui/501/x`")

    monkeypatch.setattr(profile_commands, "install", disabled_install)

    assert run_cli(repo_root, "install-service") == 1
    err = capsys.readouterr().err
    assert "Could not install the service" in err
    assert "launchctl enable gui/501/x" in err


def test_install_service_takes_no_profile_flag(app_config: AppConfig, repo_root: Path) -> None:
    with pytest.raises(SystemExit):
        run_cli(repo_root, "install-service", "--profile", "test-user")


def test_install_service_refuses_while_a_terminal_run_holds_the_lock(
    app_config: AppConfig,
    repo_root: Path,
    keychain: SecretStore,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    keychain.set(SecretName.TELEGRAM_BOT_TOKEN, TELEGRAM_TOKEN)
    link_telegram(app_config)
    monkeypatch.setattr(profile_commands, "install", lambda *a: pytest.fail("must not install"))
    with hold_run_lock(repo_root / "profiles", "test-user"):
        assert run_cli(repo_root, "install-service") == 78
    assert "running in a terminal" in capsys.readouterr().err


def test_uninstall_service_when_not_installed(
    app_config: AppConfig, capsys: pytest.CaptureFixture[str], repo_root: Path
) -> None:
    assert run_cli(repo_root, "uninstall-service") == 0
    assert "not installed" in capsys.readouterr().out


def test_run_never_prints_or_logs_the_cause_of_a_startup_problem(
    app_config: AppConfig,
    keychain: SecretStore,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    repo_root: Path,
) -> None:
    async def failing_run_service(*args: object, **kwargs: object) -> None:
        try:
            raise NetworkError(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getMe failed")
        except NetworkError as cause:
            raise StartupProblem(["Telegram is unreachable (NetworkError)"]) from cause

    monkeypatch.setattr(cli, "run_service", failing_run_service)

    assert run_cli(repo_root, "run") == 78

    captured = capsys.readouterr()
    log_text = (app_config.data_dir / "logs" / "apply-sathi.log").read_text()
    for text in (captured.out, captured.err, log_text):
        assert TELEGRAM_TOKEN not in text
        assert "Traceback" not in text
    assert "Telegram is unreachable (NetworkError)" in captured.err
    assert "Telegram is unreachable (NetworkError)" in log_text


class FakeBot:
    def __init__(self, token: str) -> None:
        pass

    async def __aenter__(self) -> FakeBot:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None


def patch_link(monkeypatch: pytest.MonkeyPatch, outcome: LinkCandidate | Exception | None) -> None:
    async def fake_wait_for_link(bot: object, timeout_seconds: float) -> LinkCandidate | None:
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(cli, "Bot", FakeBot)
    monkeypatch.setattr(cli, "wait_for_link", fake_wait_for_link)


def test_telegram_link_saves_the_confirmed_account(
    app_config: AppConfig, keychain: SecretStore, monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    fill_keychain(keychain)
    patch_link(monkeypatch, LinkCandidate(chat_id=42, user_id=43, first_name="Asha"))
    monkeypatch.setattr("builtins.input", lambda prompt: "y")

    assert run_cli(repo_root, "telegram", "link") == 0

    store = open_store(app_config)
    assert store.get_setting(Setting.TELEGRAM_CHAT_ID) == "42"
    assert store.get_setting(Setting.TELEGRAM_USER_ID) == "43"
    store.close()


def test_telegram_link_saves_nothing_when_declined(
    app_config: AppConfig, keychain: SecretStore, monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    fill_keychain(keychain)
    patch_link(monkeypatch, LinkCandidate(chat_id=42, user_id=43, first_name="Asha"))
    monkeypatch.setattr("builtins.input", lambda prompt: "n")

    assert run_cli(repo_root, "telegram", "link") == 1

    store = open_store(app_config)
    assert store.get_setting(Setting.TELEGRAM_CHAT_ID) is None
    store.close()


def test_telegram_link_times_out_with_a_clear_message(
    app_config: AppConfig,
    keychain: SecretStore,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    repo_root: Path,
) -> None:
    fill_keychain(keychain)
    patch_link(monkeypatch, None)

    assert run_cli(repo_root, "telegram", "link") == 1
    assert "No message arrived" in capsys.readouterr().err


def test_telegram_link_reports_a_second_reader_of_the_bot(
    app_config: AppConfig,
    keychain: SecretStore,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    repo_root: Path,
) -> None:
    fill_keychain(keychain)
    unavailable = TelegramUnavailable("conflict")
    unavailable.__cause__ = Conflict("terminated by other getUpdates request")
    patch_link(monkeypatch, unavailable)

    assert run_cli(repo_root, "telegram", "link") == 1
    assert "Another apply-sathi is reading" in capsys.readouterr().err


def test_telegram_link_network_failure_prints_only_the_error_type(
    app_config: AppConfig,
    keychain: SecretStore,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    repo_root: Path,
) -> None:
    fill_keychain(keychain)
    leaky = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates unreachable"
    unavailable = TelegramUnavailable(leaky)
    unavailable.__cause__ = NetworkError(leaky)
    patch_link(monkeypatch, unavailable)

    assert run_cli(repo_root, "telegram", "link") == 1

    captured = capsys.readouterr()
    assert "Could not reach Telegram (NetworkError)" in captured.err
    assert TELEGRAM_TOKEN not in captured.out + captured.err


class FakePage:
    def __init__(self) -> None:
        self.visited: list[str] = []

    async def goto(self, url: str) -> None:
        self.visited.append(url)


class FakePortal:
    login_url = "https://portal.example/login"

    def __init__(self, logged_in: bool) -> None:
        self._logged_in = logged_in

    async def is_logged_in(self, page: object) -> bool:
        return self._logged_in


def patch_browser(monkeypatch: pytest.MonkeyPatch, page: object) -> None:
    @asynccontextmanager
    async def fake_profile(*args: object, **kwargs: object) -> AsyncIterator[object]:
        yield page

    monkeypatch.setattr(cli, "open_browser_profile", fake_profile)


def test_login_opens_the_login_page_and_confirms(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    page = FakePage()
    patch_browser(monkeypatch, page)
    monkeypatch.setattr(cli, "build_portal", lambda name: FakePortal(logged_in=True))
    monkeypatch.setattr("builtins.input", lambda prompt: "")

    assert run_cli(repo_root, "login") == 0
    assert page.visited == [FakePortal.login_url]


def test_login_fails_when_still_logged_out(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    patch_browser(monkeypatch, FakePage())
    monkeypatch.setattr(cli, "build_portal", lambda name: FakePortal(logged_in=False))
    monkeypatch.setattr("builtins.input", lambda prompt: "")

    assert run_cli(repo_root, "login") == 1


def test_login_rejects_an_unknown_portal(app_config: AppConfig, repo_root: Path) -> None:
    assert run_cli(repo_root, "login", "nowhere") == 78


def test_login_says_to_stop_the_service_when_the_profile_is_in_use(
    app_config: AppConfig,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    repo_root: Path,
) -> None:
    @asynccontextmanager
    async def locked_profile(*args: object, **kwargs: object) -> AsyncIterator[object]:
        raise cli.PlaywrightError("profile is locked")
        yield

    monkeypatch.setattr(cli, "open_browser_profile", locked_profile)

    assert run_cli(repo_root, "login") == 1
    assert "uninstall-service" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("lines", "expected_code"),
    [
        (["Search page", "  ok      cards (12)"], 0),
        (["Search page", "  MISSING title (0)"], 1),
        (["Search page blocked by a captcha check at https://x.example."], 1),
        (["Search page failed: PageLayoutChanged: no cards"], 1),
    ],
)
def test_inspect_exit_code_reflects_the_findings(
    app_config: AppConfig,
    monkeypatch: pytest.MonkeyPatch,
    lines: list[str],
    expected_code: int,
    repo_root: Path,
) -> None:
    patch_browser(monkeypatch, FakePage())
    seen: dict[str, Any] = {}

    async def fake_inspect(
        page: object, portal: object, search_url: str, snapshot_dir: Path
    ) -> list[str]:
        seen["snapshot_dir"] = snapshot_dir
        seen["search_url"] = search_url
        return lines

    monkeypatch.setattr(cli, "inspect_portal", fake_inspect)

    assert run_cli(repo_root, "inspect") == expected_code
    assert seen["snapshot_dir"] == app_config.data_dir / "snapshots"
    assert seen["search_url"] == (
        "https://www.naukri.com/python-jobs-in-hyderabad?ctcFilter=15to25&ctcFilter=25to50"
    )


def test_secrets_set_accepts_yes_in_any_case_for_an_odd_value(
    tmp_path: Path,
    keychain: SecretStore,
    monkeypatch: pytest.MonkeyPatch,
    make_project: Callable[..., Path],
) -> None:
    make_project()
    monkeypatch.setattr(cli.getpass, "getpass", lambda prompt: "not-a-token")
    monkeypatch.setattr("builtins.input", lambda prompt: " Yes ")
    assert run_cli(tmp_path, "secrets", "set", "anthropic") == 0
    assert keychain.has(SecretName.ANTHROPIC_API_KEY)


def raise_eof(prompt: str) -> str:
    raise EOFError


def test_secrets_set_treats_closed_input_as_cancelled(
    tmp_path: Path,
    keychain: SecretStore,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    make_project: Callable[..., Path],
) -> None:
    make_project()
    monkeypatch.setattr(cli.getpass, "getpass", raise_eof)

    assert run_cli(tmp_path, "secrets", "set", "telegram") == 1

    assert "No input; cancelled." in capsys.readouterr().err
    assert not keychain.has(SecretName.TELEGRAM_BOT_TOKEN)


def test_telegram_link_treats_closed_input_as_cancelled(
    app_config: AppConfig,
    keychain: SecretStore,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    repo_root: Path,
) -> None:
    fill_keychain(keychain)
    patch_link(monkeypatch, LinkCandidate(chat_id=42, user_id=43, first_name="Asha"))
    monkeypatch.setattr("builtins.input", raise_eof)

    assert run_cli(repo_root, "telegram", "link") == 1

    assert "No input; cancelled." in capsys.readouterr().err
    store = open_store(app_config)
    assert store.get_setting(Setting.TELEGRAM_CHAT_ID) is None
    store.close()


def test_telegram_link_prompt_strips_control_and_bidi_characters_and_caps_the_name(
    app_config: AppConfig, keychain: SecretStore, monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    fill_keychain(keychain)
    hostile = "\x1b[2JAsha\u202e\u200b" + "x" * 100
    patch_link(monkeypatch, LinkCandidate(chat_id=42, user_id=43, first_name=hostile))
    prompts: list[str] = []

    def answer_no(prompt: str) -> str:
        prompts.append(prompt)
        return "n"

    monkeypatch.setattr("builtins.input", answer_no)

    run_cli(repo_root, "telegram", "link")

    expected_name = ("[2JAsha" + "x" * 100)[: cli.MAX_DISPLAY_NAME_CHARS]
    assert prompts == [f"Link Telegram user {expected_name} (id 43)? [y/N] "]


def test_telegram_link_accepts_yes(
    app_config: AppConfig, keychain: SecretStore, monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    fill_keychain(keychain)
    patch_link(monkeypatch, LinkCandidate(chat_id=42, user_id=43, first_name="Asha"))
    monkeypatch.setattr("builtins.input", lambda prompt: "YES")

    assert run_cli(repo_root, "telegram", "link") == 0


def test_failed_install_reports_without_a_traceback(
    app_config: AppConfig,
    keychain: SecretStore,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    repo_root: Path,
) -> None:
    """`install` removes a plist it half-wrote itself (see test_launch_agent)."""
    fill_keychain(keychain)
    link_telegram(app_config)

    def disk_full(content: bytes, path: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(profile_commands, "install", disk_full)

    assert run_cli(repo_root, "install-service") == 1

    err = capsys.readouterr().err
    assert "Could not install the service: disk full" in err
    assert "Traceback" not in err


@pytest.mark.parametrize(
    "error", [PortalBlocked("captcha", "https://x.example"), PageLayoutChanged("no marker")]
)
def test_login_reports_a_portal_check_failure_without_a_traceback(
    app_config: AppConfig,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
    repo_root: Path,
) -> None:
    class UncheckablePortal(FakePortal):
        async def is_logged_in(self, page: object) -> bool:
            raise error

    patch_browser(monkeypatch, FakePage())
    monkeypatch.setattr(cli, "build_portal", lambda name: UncheckablePortal(logged_in=False))
    monkeypatch.setattr("builtins.input", lambda prompt: "")

    assert run_cli(repo_root, "login") == 1

    err = capsys.readouterr().err
    assert "Could not tell whether you are logged in" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("signal_number", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_run_stops_cleanly_on_a_signal(
    app_config: AppConfig,
    monkeypatch: pytest.MonkeyPatch,
    signal_number: signal.Signals,
    repo_root: Path,
) -> None:
    seen: dict[str, Any] = {}

    async def fake_run_service(*args: object, stop: asyncio.Event, **kwargs: object) -> None:
        seen["stop"] = stop
        os.kill(os.getpid(), signal_number)
        await asyncio.wait_for(stop.wait(), timeout=5)

    monkeypatch.setattr(cli, "run_service", fake_run_service)

    assert run_cli(repo_root, "run") == 0
    assert seen["stop"].is_set()
    log_text = (app_config.data_dir / "logs" / "apply-sathi.log").read_text()
    assert f"stop requested ({signal_number.name}); finishing the current step" in log_text
    assert "apply-sathi stopped cleanly" in log_text


def test_run_exits_non_zero_when_the_browser_closes(
    app_config: AppConfig,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    repo_root: Path,
) -> None:
    async def browser_closed(*args: object, **kwargs: object) -> None:
        raise TargetClosedError()

    monkeypatch.setattr(cli, "run_service", browser_closed)

    assert run_cli(repo_root, "run") == 1

    assert "The apply-sathi browser closed" in capsys.readouterr().err
    log_text = (app_config.data_dir / "logs" / "apply-sathi.log").read_text()
    assert "the browser closed; exiting so the service restarts with a fresh browser" in log_text


@pytest.mark.parametrize(("command", "dry_run"), [("dry-run", True), ("run", False)])
def test_commands_pass_the_dry_run_flag_to_the_service(
    app_config: AppConfig,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    dry_run: bool,
    repo_root: Path,
) -> None:
    seen: dict[str, Any] = {}

    async def fake_run_service(*args: object, **kwargs: object) -> None:
        seen.update(kwargs)

    monkeypatch.setattr(cli, "run_service", fake_run_service)

    assert run_cli(repo_root, command) == 0
    assert seen["dry_run"] is dry_run


def test_no_active_profile_is_a_config_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_cli(tmp_path, "status") == 78
    assert "No active profile" in capsys.readouterr().err


def test_profile_flag_picks_a_non_active_profile(
    app_config: AppConfig, repo_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = repo_root / "profiles" / "beta"
    other.mkdir()
    (other / "config").symlink_to(app_config.root / "config")
    (repo_root / "profiles" / "beta" / "data").mkdir()

    assert run_cli(repo_root, "status", "--profile", "beta") == 0

    assert (other / "data" / "logs").is_dir()  # logged into beta's own folder
    capsys.readouterr()


def test_unknown_profile_flag_is_a_config_error(
    app_config: AppConfig, repo_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_cli(repo_root, "status", "--profile", "ghost") == 78
    assert "does not exist" in capsys.readouterr().err


@pytest.mark.parametrize(
    "command", [["run"], ["dry-run"], ["login"], ["inspect"], ["telegram", "link"]]
)
def test_browser_and_bot_commands_refuse_while_another_profile_runs(
    app_config: AppConfig,
    repo_root: Path,
    keychain: SecretStore,
    command: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    with hold_run_lock(repo_root / "profiles", "beta"):
        assert run_cli(repo_root, *command) == 78
    assert "apply-sathi is already running for beta" in capsys.readouterr().err


def test_status_works_while_the_bot_runs(
    app_config: AppConfig, repo_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with hold_run_lock(repo_root / "profiles", "test-user"):
        assert run_cli(repo_root, "status") == 0


def test_profile_create_via_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "config").mkdir()
    for name in ("profile", "search"):
        (tmp_path / "config" / f"{name}.example.yaml").write_text(f"{name}: example\n")
    assert run_cli(tmp_path, "profile", "create", "alpha") == 0
    assert (tmp_path / "profiles" / "alpha" / "config" / "search.yaml").is_file()


def test_init_is_gone(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        run_cli(tmp_path, "init")


def test_main_points_playwright_at_the_project_browsers_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
    run_cli(tmp_path, "profile", "list")
    assert os.environ["PLAYWRIGHT_BROWSERS_PATH"] == str(
        tmp_path.resolve() / ".playwright-browsers"
    )
