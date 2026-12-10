import asyncio
import stat
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page
from telegram.error import InvalidToken, NetworkError
from telegram.ext import Application

from apply_sathi.claude.backend import ClaudeAuthError, ClaudeTransient, ClaudeUsageLimited
from apply_sathi.claude.factory import CallCappedBackend
from apply_sathi.config import AppConfig
from apply_sathi.daemon import Daemon
from apply_sathi.keychain import SecretName, SecretStore
from apply_sathi.logging_setup import RedactingFilter
from apply_sathi.portals.base import PageLayoutChanged
from apply_sathi.runtime import (
    StartupProblem,
    _check_claude_at_startup,
    _read_resume,
    _register_commands,
    _run_daemon,
    _telegram_session,
    claude_secret_name,
    linked_chat,
    local_today,
    open_store,
    run_service,
    startup_problems,
    status_lines,
)
from apply_sathi.store import JobStatus, Setting, Store
from apply_sathi.telegram_bot import Button, TelegramGateway
from conftest import TEST_PROFILE_ID, load_test_profile, ready_search
from fakes import ScriptedBackend
from test_claude_factory import with_backend
from test_daemon import CARD_ID, FakePortal, Harness, approved_job_with_card, harness
from test_keychain import MemoryKeyring

DAY = date(2026, 12, 8)


def test_open_store_is_private(app_config: AppConfig) -> None:
    store = open_store(app_config)
    store.close()
    assert stat.S_IMODE(app_config.data_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE((app_config.data_dir / "apply-sathi.db").stat().st_mode) == 0o600


def test_local_today_uses_configured_timezone(app_config: AppConfig) -> None:
    late_utc = datetime(2026, 12, 8, 20, 0, tzinfo=UTC)
    assert local_today(app_config, clock=lambda: late_utc) == date(2026, 12, 9)


def test_startup_problems_list_missing_secrets_and_link(app_config: AppConfig) -> None:
    store = open_store(app_config)
    secrets = SecretStore(TEST_PROFILE_ID, MemoryKeyring())
    problems = "\n".join(startup_problems(app_config, secrets, store, dry_run=False))
    assert "apply-sathi secrets set telegram" in problems
    assert "claude_code" not in problems
    assert "oauth" not in problems.lower()
    assert "apply-sathi telegram link" in problems

    secrets.set(SecretName.TELEGRAM_BOT_TOKEN, "123456:" + "a" * 35)
    store.set_setting(Setting.TELEGRAM_CHAT_ID, "5")
    store.set_setting(Setting.TELEGRAM_USER_ID, "7")
    assert linked_chat(store) == (5, 7)
    assert startup_problems(app_config, secrets, store, dry_run=False) == []


# ---- startup problems ------------------------------------------------------------------------


class LockedKeyring(MemoryKeyring):
    def get_password(self, service_name: str, username: str) -> str | None:
        raise RuntimeError("keychain is locked")


def link_chat(store: Store) -> None:
    store.set_setting(Setting.TELEGRAM_CHAT_ID, "5")
    store.set_setting(Setting.TELEGRAM_USER_ID, "7")


def link_chat_on_disk(config: AppConfig) -> None:
    store = open_store(config)
    link_chat(store)
    store.close()


def test_claude_secret_name_follows_the_backend(app_config: AppConfig) -> None:
    assert claude_secret_name(app_config) is None
    assert claude_secret_name(with_backend(app_config, "anthropic_api")) is (
        SecretName.ANTHROPIC_API_KEY
    )


def test_dry_run_skips_the_run_readiness_checks(make_project: Callable[..., Path]) -> None:
    root = make_project(None, ready_search)
    (root / "Resume.pdf").write_bytes(b"%PDF-1.4 placeholder")
    config = load_test_profile(root)
    store = Store.in_memory()
    secrets = SecretStore(TEST_PROFILE_ID, MemoryKeyring())
    secrets.set(SecretName.TELEGRAM_BOT_TOKEN, "123456:" + "a" * 35)
    link_chat(store)
    assert startup_problems(config, secrets, store, dry_run=True) == []
    assert any("reviewed" in p for p in startup_problems(config, secrets, store, dry_run=False))


def test_locked_keychain_is_told_apart_from_a_missing_secret(app_config: AppConfig) -> None:
    store = Store.in_memory()
    locked = "\n".join(
        startup_problems(
            app_config, SecretStore(TEST_PROFILE_ID, LockedKeyring()), store, dry_run=False
        )
    )
    assert "locked or not answering for telegram_bot_token" in locked
    assert "Keychain has no" not in locked
    missing = "\n".join(
        startup_problems(
            app_config, SecretStore(TEST_PROFILE_ID, MemoryKeyring()), store, dry_run=False
        )
    )
    assert "Keychain has no telegram_bot_token" in missing
    assert "not answering" not in missing


def test_startup_problems_hints_name_the_profile(app_config: AppConfig) -> None:
    store = open_store(app_config)
    try:
        problems = startup_problems(
            app_config, SecretStore("test-user", MemoryKeyring()), store, dry_run=False
        )
    finally:
        store.close()
    assert any("apply-sathi secrets set telegram --profile test-user" in p for p in problems)
    assert any("apply-sathi telegram link --profile test-user" in p for p in problems)


async def start_service(config: AppConfig, secrets: SecretStore) -> None:
    await run_service(config, secrets, RedactingFilter(), dry_run=False, stop=asyncio.Event())


async def test_run_service_needs_the_telegram_token(app_config: AppConfig) -> None:
    secrets = SecretStore(TEST_PROFILE_ID, MemoryKeyring())
    link_chat_on_disk(app_config)
    with pytest.raises(StartupProblem) as raised:
        await start_service(app_config, secrets)
    assert any("telegram_bot_token" in problem for problem in raised.value.problems)


async def test_run_service_needs_the_secret_of_the_chosen_backend(app_config: AppConfig) -> None:
    config = with_backend(app_config, "anthropic_api")
    secrets = SecretStore(TEST_PROFILE_ID, MemoryKeyring())
    secrets.set(SecretName.TELEGRAM_BOT_TOKEN, "123456:" + "a" * 35)
    link_chat_on_disk(config)
    with pytest.raises(StartupProblem) as raised:
        await start_service(config, secrets)
    assert [p for p in raised.value.problems if "anthropic_api_key" in p]


def test_claude_code_backend_asks_for_no_claude_secret(app_config: AppConfig) -> None:
    store = Store.in_memory()
    link_chat(store)
    secrets = SecretStore(TEST_PROFILE_ID, MemoryKeyring())
    secrets.set(SecretName.TELEGRAM_BOT_TOKEN, "123456:" + "a" * 35)
    assert startup_problems(app_config, secrets, store, dry_run=False) == []


def test_anthropic_api_backend_still_requires_its_key(app_config: AppConfig) -> None:
    store = Store.in_memory()
    link_chat(store)
    secrets = SecretStore(TEST_PROFILE_ID, MemoryKeyring())
    secrets.set(SecretName.TELEGRAM_BOT_TOKEN, "123456:" + "a" * 35)
    problems = startup_problems(
        with_backend(app_config, "anthropic_api"), secrets, store, dry_run=False
    )
    assert problems == [
        "Keychain has no anthropic_api_key: run "
        "`apply-sathi secrets set anthropic --profile test-user`"
    ]


async def test_run_service_needs_a_linked_chat_and_leaks_no_secret(app_config: AppConfig) -> None:
    telegram_token = "123456:" + "Z" * 35
    secrets = SecretStore(TEST_PROFILE_ID, MemoryKeyring())
    secrets.set(SecretName.TELEGRAM_BOT_TOKEN, telegram_token)
    with pytest.raises(StartupProblem) as raised:
        await start_service(app_config, secrets)
    assert any("telegram link" in problem for problem in raised.value.problems)
    assert telegram_token not in str(raised.value)
    assert telegram_token not in repr(raised.value.problems)


# ---- Claude at startup -----------------------------------------------------------------------


def capped(*outcomes: object) -> CallCappedBackend:
    return CallCappedBackend(ScriptedBackend(*outcomes), Store.in_memory(), 100, lambda: DAY)


async def test_claude_ready_at_startup_has_no_pause_reason() -> None:
    assert await _check_claude_at_startup(capped({"ok": True}), "m") is None


async def test_busy_claude_warns_instead_of_exiting() -> None:
    reason = await _check_claude_at_startup(capped(ClaudeTransient("overloaded")), "m")
    assert reason == "Claude was unavailable at startup (ClaudeTransient)"


async def test_usage_limited_claude_warns_instead_of_exiting() -> None:
    reason = await _check_claude_at_startup(capped(ClaudeUsageLimited("limit")), "m")
    assert reason == "Claude's usage limit was reached"


async def test_rejected_claude_credential_is_a_startup_problem() -> None:
    with pytest.raises(StartupProblem) as raised:
        await _check_claude_at_startup(capped(ClaudeAuthError("bad token")), "m")
    assert "ClaudeAuthError" in str(raised.value)


def test_unreadable_resume_is_a_startup_problem(app_config: AppConfig) -> None:
    with pytest.raises(StartupProblem) as raised:
        _read_resume(app_config)
    assert "ResumeError" in str(raised.value)


# ---- Telegram session ------------------------------------------------------------------------


class FakeUpdater:
    def __init__(self, calls: list[str], *, polling_error: Exception | None = None) -> None:
        self.running = False
        self.fail_stop = False
        self._calls = calls
        self._polling_error = polling_error

    async def start_polling(self, **_options: object) -> None:
        self._calls.append("updater.start_polling")
        if self._polling_error:
            raise self._polling_error
        self.running = True

    async def stop(self) -> None:
        self._calls.append("updater.stop")
        if self.fail_stop:
            raise RuntimeError("updater stop failed")
        self.running = False


class FakeApplication:
    """Mirrors PTB: shutdown() refuses to run while the application is still running."""

    def __init__(
        self, *, polling_error: Exception | None = None, init_error: Exception | None = None
    ) -> None:
        self.calls: list[str] = []
        self.running = False
        self.updater = FakeUpdater(self.calls, polling_error=polling_error)
        self._init_error = init_error

    async def initialize(self) -> None:
        self.calls.append("initialize")
        if self._init_error:
            raise self._init_error

    async def start(self) -> None:
        self.calls.append("start")
        self.running = True

    async def stop(self) -> None:
        self.calls.append("stop")
        self.running = False

    async def shutdown(self) -> None:
        self.calls.append("shutdown")
        if self.running:
            raise RuntimeError("This Application is still running!")


def as_application(fake: FakeApplication) -> Application:
    return cast(Application, fake)


async def test_telegram_session_starts_and_stops_in_order() -> None:
    fake = FakeApplication()
    async with _telegram_session(as_application(fake), dry_run=False, profile_id=TEST_PROFILE_ID):
        assert fake.running
        assert fake.updater.running
    assert fake.calls == [
        "initialize",
        "start",
        "updater.start_polling",
        "updater.stop",
        "stop",
        "shutdown",
    ]


async def test_dry_run_telegram_session_does_not_poll() -> None:
    fake = FakeApplication()
    async with _telegram_session(as_application(fake), dry_run=True, profile_id=TEST_PROFILE_ID):
        pass
    assert fake.calls == ["initialize", "shutdown"]


async def test_failed_polling_start_does_not_hide_the_real_error() -> None:
    fake = FakeApplication(polling_error=RuntimeError("polling boom"))
    with pytest.raises(RuntimeError, match="polling boom"):
        async with _telegram_session(
            as_application(fake), dry_run=False, profile_id=TEST_PROFILE_ID
        ):
            pytest.fail("the session body must not run")
    assert fake.calls == ["initialize", "start", "updater.start_polling", "stop", "shutdown"]


async def test_one_failed_stop_does_not_skip_the_rest_or_mask_the_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeApplication()
    fake.updater.fail_stop = True
    with pytest.raises(ValueError, match="daemon crashed"):
        async with _telegram_session(
            as_application(fake), dry_run=False, profile_id=TEST_PROFILE_ID
        ):
            raise ValueError("daemon crashed")
    assert fake.calls[-3:] == ["updater.stop", "stop", "shutdown"]
    assert "could not stop the Telegram updater" in caplog.text


async def test_rejected_bot_token_is_a_startup_problem() -> None:
    fake = FakeApplication(init_error=InvalidToken("Not Found"))
    with pytest.raises(StartupProblem) as raised:
        async with _telegram_session(
            as_application(fake), dry_run=False, profile_id=TEST_PROFILE_ID
        ):
            pytest.fail("the session body must not run")
    assert "Telegram rejected the bot token" in str(raised.value)
    assert "apply-sathi secrets set telegram --profile test-user" in str(raised.value)
    assert fake.calls[-1] == "shutdown"


async def test_unreachable_telegram_is_a_startup_problem_without_the_url() -> None:
    url = "https://api.telegram.org/bot123456:SECRETPART/getMe"
    fake = FakeApplication(init_error=NetworkError(f"connect failed for {url}"))
    with pytest.raises(StartupProblem) as raised:
        async with _telegram_session(
            as_application(fake), dry_run=False, profile_id=TEST_PROFILE_ID
        ):
            pytest.fail("the session body must not run")
    assert "NetworkError" in str(raised.value)
    assert "SECRETPART" not in str(raised.value)


class RecordingCommandBot:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.registered: list[tuple[list[str], int]] = []

    async def set_my_commands(self, commands: object, scope: object) -> None:
        if self.error is not None:
            raise self.error
        self.registered.append(([c.command for c in commands], scope.chat_id))  # type: ignore[attr-defined]


async def test_commands_are_registered_for_the_linked_chat() -> None:
    bot = RecordingCommandBot()
    await _register_commands(cast(Application, SimpleNamespace(bot=bot)), 5005)
    assert bot.registered == [(["pending", "today", "status"], 5005)]


async def test_a_failed_command_registration_is_logged_and_never_blocks_startup(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bot = RecordingCommandBot(error=NetworkError("offline"))
    await _register_commands(cast(Application, SimpleNamespace(bot=bot)), 5005)
    assert "could not register the Telegram bot commands" in caplog.text


def test_status_lines_report_the_shared_facts(app_config: AppConfig) -> None:
    store = Store.in_memory()
    store.set_setting(Setting.PAUSED_REASON, "captcha on naukri")
    lines = status_lines(app_config, store)
    assert lines[:2] == ["Paused: captcha on naukri", "Applied today: 0 of 15"]
    assert "Waiting for you: 0" in lines
    assert "Queued: 0" in lines
    assert "Needs you: 0" in lines
    assert "Telegram linked: no" in lines
    assert "Claude: your Claude Code login" in lines
    assert not any("_" in line for line in lines)


# ---- daemon start ----------------------------------------------------------------------------


class UnreachablePortal(FakePortal):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    async def is_logged_in(self, page: Page) -> bool:
        raise self.error


def stopped_event() -> asyncio.Event:
    event = asyncio.Event()
    event.set()
    return event


def gateway_for(h: Harness) -> TelegramGateway:
    return TelegramGateway(h.sender, h.store, chat_id=5, user_id=7, clock=h.clock)


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (PlaywrightError("browser closed"), "I could not check your login (PlaywrightError)"),
        (PageLayoutChanged("no login marker"), "I could not check your login (PageLayoutChanged)"),
    ],
)
async def test_failed_startup_login_check_pauses_and_keeps_running(
    app_config: AppConfig, error: Exception, reason: str
) -> None:
    h = harness(app_config, UnreachablePortal(error))
    await _run_daemon(
        h.daemon, h.store, gateway_for(h), dry_run=False, stop=stopped_event(), startup_warning=None
    )
    assert h.daemon.paused_reason() == reason
    assert reason in h.sender.sent[-1].text


async def test_restart_notice_is_a_notifying_reply_on_the_job_card(app_config: AppConfig) -> None:
    h = harness(app_config, FakePortal())
    job_id = approved_job_with_card(h.store)
    h.store.transition(job_id, JobStatus.APPLYING)
    await _run_daemon(
        h.daemon, h.store, gateway_for(h), dry_run=False, stop=stopped_event(), startup_warning=None
    )
    assert h.store.get_job(job_id).status is JobStatus.NEEDS_HUMAN
    notice = next(m for m in h.sender.sent if m.text.startswith("🔄 I restarted while applying"))
    assert (notice.reply_to, notice.silent) == (CARD_ID, False)
    assert "🙋 Needs you" in h.sender.edits[0].text


@pytest.mark.parametrize("unfinished", [JobStatus.NEEDS_HUMAN, JobStatus.FAILED])
async def test_startup_refreshes_the_cards_of_jobs_the_owner_can_finish(
    app_config: AppConfig, unfinished: JobStatus
) -> None:
    h = harness(app_config, FakePortal())
    job_id = approved_job_with_card(h.store)
    h.store.transition(job_id, JobStatus.APPLYING)
    h.store.transition(job_id, unfinished, "something stopped the apply")
    await _run_daemon(
        h.daemon, h.store, gateway_for(h), dry_run=False, stop=stopped_event(), startup_warning=None
    )
    card = next(edit for edit in h.sender.edits if edit.message_id == CARD_ID)
    retry = [Button("🔁 Retry", f"retry:{job_id}")] if unfinished is JobStatus.FAILED else []
    assert card.rows[0] == [
        Button("✅ I applied it", f"applied:{job_id}", style="success"),
        *retry,
    ]
    assert not any(m.reply_to == CARD_ID for m in h.sender.sent)


async def test_a_failed_card_refresh_at_startup_never_blocks_it(app_config: AppConfig) -> None:
    h = harness(app_config, FakePortal(logged_in=False))
    job_id = approved_job_with_card(h.store)
    h.store.transition(job_id, JobStatus.APPLYING)
    h.store.transition(job_id, JobStatus.NEEDS_HUMAN, "a question needs your answer")
    h.sender.fail_edits = True
    await _run_daemon(
        h.daemon, h.store, gateway_for(h), dry_run=False, stop=stopped_event(), startup_warning=None
    )
    assert "logged out of Naukri" in (h.daemon.paused_reason() or "")


async def test_failed_dry_run_login_check_ends_with_a_message_not_a_traceback(
    app_config: AppConfig, caplog: pytest.LogCaptureFixture
) -> None:
    h = harness(app_config, UnreachablePortal(PlaywrightError("browser closed")))
    await _run_daemon(
        h.daemon, h.store, gateway_for(h), dry_run=True, stop=stopped_event(), startup_warning=None
    )
    assert "dry run stopped, the login check failed: PlaywrightError" in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


async def test_claude_warning_at_startup_is_alerted_without_pausing(
    app_config: AppConfig,
) -> None:
    h = harness(app_config, FakePortal(logged_in=True))
    await _run_daemon(
        h.daemon,
        h.store,
        gateway_for(h),
        dry_run=False,
        stop=stopped_event(),
        startup_warning="Claude usage limit reached",
    )
    assert h.daemon.paused_reason() is None
    assert h.store.get_setting(Setting.PAUSED_REASON) is None
    assert "Claude usage limit reached" in h.sender.sent[-1].text
    assert "next search time" in h.sender.sent[-1].text


async def test_claude_warning_at_startup_still_checks_the_portal_login(
    app_config: AppConfig,
) -> None:
    h = harness(app_config, FakePortal(logged_in=False))
    await _run_daemon(
        h.daemon,
        h.store,
        gateway_for(h),
        dry_run=False,
        stop=stopped_event(),
        startup_warning="Claude usage limit reached",
    )
    assert "logged out of Naukri" in (h.daemon.paused_reason() or "")


async def test_dry_run_with_unavailable_claude_exits_without_pausing(
    app_config: AppConfig,
) -> None:
    h = harness(app_config, FakePortal())
    with pytest.raises(StartupProblem):
        await _run_daemon(
            h.daemon,
            h.store,
            gateway_for(h),
            dry_run=True,
            stop=stopped_event(),
            startup_warning="Claude usage limit reached",
        )
    assert h.daemon.paused_reason() is None


class BlockedDryRunDaemon:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled = False

    async def dry_run(self) -> None:
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise


async def test_dry_run_blocked_in_the_daemon_ends_promptly_when_stop_is_set(
    app_config: AppConfig,
) -> None:
    h = harness(app_config, FakePortal())
    daemon = BlockedDryRunDaemon()
    stop = asyncio.Event()
    run = asyncio.create_task(
        _run_daemon(
            cast(Daemon, daemon),
            h.store,
            gateway_for(h),
            dry_run=True,
            stop=stop,
            startup_warning=None,
        )
    )
    await asyncio.wait_for(daemon.started.wait(), timeout=1)

    stop.set()
    await asyncio.wait_for(run, timeout=1)

    assert daemon.cancelled
