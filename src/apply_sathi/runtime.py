"""Wire one run: readiness checks, secrets, Claude backend, Telegram, browser and portals."""

import asyncio
import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path

import httpx
from playwright.async_api import Error as PlaywrightError
from telegram.error import InvalidToken, TelegramError
from telegram.ext import Application

from apply_sathi.answering import AnswerResolver
from apply_sathi.browser import (
    SCREENSHOT_RETENTION_DAYS,
    TargetClosedError,
    open_browser_profile,
    prune_old_files,
    save_failure_screenshot,
)
from apply_sathi.chatgpt.backend import ChatGPTBackend
from apply_sathi.chatgpt.fallback import ChatGPTWithFallback
from apply_sathi.claude.backend import (
    ClaudeBackend,
    ClaudeError,
    ClaudeTransient,
    ClaudeUsageLimited,
)
from apply_sathi.claude.factory import (
    CallCappedBackend,
    build_backend,
    build_claude_code,
    verify_backend,
)
from apply_sathi.config import AppConfig, dry_run_problems, run_readiness_problems
from apply_sathi.daemon import Daemon, failure_name, interrupted_apply_notice
from apply_sathi.keychain import (
    SecretName,
    SecretNotSet,
    SecretStore,
    SecretUnavailable,
    secret_set_command,
)
from apply_sathi.launch_agent import plist_path
from apply_sathi.logging_setup import RedactingFilter
from apply_sathi.portals.base import PageLayoutChanged
from apply_sathi.portals.registry import build_portal
from apply_sathi.profiles import profile_command
from apply_sathi.resume import ResumeError, extract_resume_text
from apply_sathi.scoring import Scorer
from apply_sathi.store import JobStatus, Setting, Store, utc_now
from apply_sathi.telegram_bot import (
    STATUS_LABELS,
    PtbSender,
    TelegramGateway,
    build_application,
    register_bot_commands,
    register_handlers,
)

logger = logging.getLogger(__name__)

DB_FILE = "apply-sathi.db"
_TELEGRAM_UPDATES = ["message", "callback_query"]
CLAUDE_BACKEND_NAMES = {"claude_code": "your Claude Code login", "anthropic_api": "API key"}


class StartupProblem(Exception):
    def __init__(self, problems: list[str]) -> None:
        super().__init__("\n".join(problems))
        self.problems = problems


def open_store(config: AppConfig) -> Store:
    return Store.open(config.data_dir / DB_FILE)


def linked_chat(store: Store) -> tuple[int, int] | None:
    chat_id = store.get_setting(Setting.TELEGRAM_CHAT_ID)
    user_id = store.get_setting(Setting.TELEGRAM_USER_ID)
    if chat_id is None or user_id is None:
        return None
    return int(chat_id), int(user_id)


def local_today(config: AppConfig, clock: Callable[[], datetime] = utc_now) -> date:
    return clock().astimezone(config.search.schedule.tz).date()


def status_lines(config: AppConfig, store: Store) -> list[str]:
    """Today's progress and queue; shown by `apply-sathi status` and the /status command."""
    lines = [
        f"Paused: {store.get_setting(Setting.PAUSED_REASON) or 'no, running normally'}",
        f"Applied today: {store.applied_count(local_today(config))} of "
        f"{config.search.limits.daily_apply_cap}",
    ]
    for status in (JobStatus.PENDING_APPROVAL, JobStatus.APPROVED, JobStatus.NEEDS_HUMAN):
        lines.append(f"{STATUS_LABELS[status].capitalize()}: {len(store.jobs_with_status(status))}")
    lines.append(f"Telegram linked: {'yes' if linked_chat(store) else 'no'}")
    if config.ai.provider == "chatgpt":
        lines.append(f"AI: ChatGPT ({config.ai.chatgpt_model}), fallback: Claude Code")
    else:
        lines.append(f"Claude: {CLAUDE_BACKEND_NAMES[config.search.claude.backend]}")
    installed = plist_path(Path.home()).exists()
    lines.append(f"Background service: {'installed' if installed else 'not installed'}")
    return lines


def claude_secret_name(config: AppConfig) -> SecretName | None:
    """The Keychain secret the Claude backend needs; None when it uses the Claude Code login."""
    if config.ai.provider == "claude" and config.search.claude.backend == "anthropic_api":
        return SecretName.ANTHROPIC_API_KEY
    return None


def _secret_problem(secrets: SecretStore, name: SecretName) -> str | None:
    try:
        secrets.get(name)
    except SecretNotSet:
        return f"Keychain has no {name.value}: run `{secret_set_command(name, secrets.profile_id)}`"
    except SecretUnavailable:
        return (
            f"Keychain is locked or not answering for {name.value}: unlock the login keychain "
            "and retry"
        )
    return None


def startup_problems(
    config: AppConfig, secrets: SecretStore, store: Store, *, dry_run: bool
) -> list[str]:
    problems = dry_run_problems(config) if dry_run else run_readiness_problems(config)
    claude_secret = claude_secret_name(config)
    required = [SecretName.TELEGRAM_BOT_TOKEN] + ([claude_secret] if claude_secret else [])
    for name in required:
        problem = _secret_problem(secrets, name)
        if problem is not None:
            problems.append(problem)
    if linked_chat(store) is None:
        problems.append(
            f"Telegram is not linked: run `{profile_command(config.profile_id, 'telegram link')}`"
        )
    return problems


def _screenshot_dir(config: AppConfig) -> Path:
    return config.data_dir / "logs" / "screenshots"


def _build_ai(
    config: AppConfig, secrets: SecretStore, store: Store, *, persist_fallback: bool = False
) -> ClaudeBackend:
    settings = config.search.claude
    limit = settings.max_calls_per_day

    def today() -> date:
        return local_today(config)

    if config.ai.provider == "claude":
        return CallCappedBackend(build_backend(config, secrets, os.environ), store, limit, today)
    fallback = CallCappedBackend(build_claude_code(config, os.environ), store, limit, today)
    primary = ChatGPTBackend(
        config.chatgpt_credentials,
        config.ai.chatgpt_model,
        settings.timeout_seconds,
        httpx.AsyncClient(timeout=settings.timeout_seconds, trust_env=False),
    )
    return ChatGPTWithFallback(
        CallCappedBackend(primary, store, limit, today, counter="chatgpt_calls"),
        fallback,
        store if persist_fallback else None,
    )


async def check_report(config: AppConfig, secrets: SecretStore) -> tuple[list[str], bool]:
    """Everything `run` needs, checked once, including one tiny Claude call and portal login."""
    store = open_store(config)
    try:
        problems = startup_problems(config, secrets, store, dry_run=False)
        lines = [f"MISSING {problem}" for problem in problems]
        claude_secret = claude_secret_name(config)
        if claude_secret is not None and not secrets.has(claude_secret):
            return lines, False
        backend = _build_ai(config, secrets, store)
        try:
            await verify_backend(backend, config.search.claude.first_pass_model)
            lines.append(f"ok      AI backend {backend.name}")
            if isinstance(backend, ChatGPTWithFallback) and backend.fallback_notice:
                lines.append(f"WARNING {backend.fallback_notice}")
        except ClaudeError as exc:
            lines.append(f"FAILED  AI backend {backend.name}: {exc}")
            problems.append("claude")
        finally:
            await backend.close()
        try:
            async with open_browser_profile(
                config.path(config.search.browser.profile_dir), config.search.browser.channel
            ) as page:
                for name in config.enabled_portals():
                    if await build_portal(name).is_logged_in(page):
                        lines.append(f"ok      logged in to {name}")
                    else:
                        lines.append(
                            f"MISSING login to {name}: run "
                            f"`{profile_command(config.profile_id, f'login {name}')}`"
                        )
                        problems.append(name)
        except PlaywrightError as exc:
            lines.append(f"FAILED  browser profile: {exc} (is the service running?)")
            problems.append("browser")
        return lines, not problems
    finally:
        store.close()


async def run_service(
    config: AppConfig,
    secrets: SecretStore,
    redactor: RedactingFilter,
    *,
    dry_run: bool,
    stop: asyncio.Event,
) -> None:
    store = open_store(config)
    try:
        problems = startup_problems(config, secrets, store, dry_run=dry_run)
        chat = linked_chat(store)
        if problems or chat is None:
            raise StartupProblem(problems or ["Telegram is not linked"])
        try:
            token = secrets.get(SecretName.TELEGRAM_BOT_TOKEN)
            redactor.add_secret(token)
            claude_secret = claude_secret_name(config)
            if claude_secret is not None:
                redactor.add_secret(secrets.get(claude_secret))
            backend = _build_ai(config, secrets, store, persist_fallback=not dry_run)
        except SecretUnavailable as exc:
            raise StartupProblem([str(exc)]) from exc
        chat_id, user_id = chat
        try:
            await _serve(
                config, store, backend, token, chat_id, user_id, dry_run=dry_run, stop=stop
            )
        finally:
            await backend.close()
    finally:
        store.close()


async def _check_claude_at_startup(backend: ClaudeBackend, model: str) -> str | None:
    """A broken credential stops startup. A temporary failure only warns."""
    provider = "ChatGPT" if backend.name == "chatgpt" else "Claude"
    try:
        await verify_backend(backend, model)
    except ClaudeTransient as exc:
        logger.warning("AI unavailable at startup: %s", exc)
        return f"{provider} was unavailable at startup ({type(exc).__name__})"
    except ClaudeUsageLimited as exc:
        logger.warning("AI usage limited at startup: %s", exc)
        return f"{provider}'s usage limit was reached"
    except ClaudeError as exc:
        raise StartupProblem([f"{type(exc).__name__}: {exc}"]) from exc
    return None


def _read_resume(config: AppConfig) -> str:
    try:
        return extract_resume_text(config.path(config.profile.resume_path))
    except ResumeError as exc:
        raise StartupProblem([f"{type(exc).__name__}: {exc}"]) from exc


async def _best_effort(description: str, action: Callable[[], Awaitable[object]]) -> None:
    try:
        await action()
    except Exception:
        logger.warning("could not %s", description, exc_info=True)


async def _register_commands(application: Application, chat_id: int) -> None:
    await _best_effort(
        "register the Telegram bot commands",
        lambda: register_bot_commands(application.bot, chat_id),
    )


async def _start_telegram(application: Application, *, dry_run: bool, profile_id: str) -> None:
    updater = application.updater
    if updater is None:
        raise StartupProblem(["the Telegram application was built without an updater"])
    try:
        await application.initialize()
        if not dry_run:
            await application.start()
            await updater.start_polling(allowed_updates=_TELEGRAM_UPDATES)
    except InvalidToken as exc:
        command = secret_set_command(SecretName.TELEGRAM_BOT_TOKEN, profile_id)
        raise StartupProblem([f"Telegram rejected the bot token: run `{command}`"]) from exc
    except TelegramError as exc:
        # Only the type is shown: network error text can carry the request URL with the token.
        raise StartupProblem(
            [f"Telegram is unreachable ({type(exc).__name__}); launchd will retry shortly"]
        ) from exc


async def _stop_telegram(application: Application) -> None:
    """Stop only what is running, and never let one failed stop hide the next or the real error."""
    updater = application.updater
    if updater is not None and updater.running:
        await _best_effort("stop the Telegram updater", updater.stop)
    if application.running:
        await _best_effort("stop the Telegram application", application.stop)
    await _best_effort("shut down the Telegram application", application.shutdown)


@asynccontextmanager
async def _telegram_session(
    application: Application, *, dry_run: bool, profile_id: str
) -> AsyncIterator[None]:
    try:
        await _start_telegram(application, dry_run=dry_run, profile_id=profile_id)
        yield
    finally:
        await _stop_telegram(application)


async def _dry_run_until_stopped(daemon: Daemon, stop: asyncio.Event) -> None:
    """Run one dry pass, but give up promptly when the process is told to stop."""
    dry_run = asyncio.create_task(daemon.dry_run())
    stopped = asyncio.create_task(stop.wait())
    try:
        await asyncio.wait({dry_run, stopped}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        stopped.cancel()
        dry_run.cancel()  # does nothing when the pass already finished
        try:
            await dry_run  # a finished pass re-raises its own error here
        except asyncio.CancelledError:
            logger.info("dry run stopped before it finished")


async def _run_daemon(
    daemon: Daemon,
    store: Store,
    gateway: TelegramGateway,
    *,
    dry_run: bool,
    stop: asyncio.Event,
    startup_warning: str | None,
) -> None:
    if dry_run:
        if startup_warning is not None:
            raise StartupProblem([startup_warning])
        try:
            await _dry_run_until_stopped(daemon, stop)
        except TargetClosedError:
            raise
        except (PlaywrightError, PageLayoutChanged) as exc:
            logger.error("dry run stopped, the login check failed: %s", failure_name(exc))
        return
    await gateway.refresh_unfinished_cards()
    for job in store.recover_interrupted():
        await gateway.update_card(job, interrupted_apply_notice(job))
    if startup_warning is not None:
        # Not a pause: Claude is usually back by the next search time, and a pause would
        # keep the service idle until someone resumes it.
        await gateway.notify(
            f"⚠️ {startup_warning}. I'll keep going and retry at the next search time."
        )
    await daemon.logged_in()
    await daemon.run_forever(stop)


async def _serve(
    config: AppConfig,
    store: Store,
    backend: ClaudeBackend,
    token: str,
    chat_id: int,
    user_id: int,
    *,
    dry_run: bool,
    stop: asyncio.Event,
) -> None:
    startup_warning = await _check_claude_at_startup(backend, config.search.claude.first_pass_model)
    resume_text = _read_resume(config)
    application = build_application(token)
    gateway = TelegramGateway(
        PtbSender(application.bot, chat_id),
        store,
        chat_id=chat_id,
        user_id=user_id,
        timezone=config.search.schedule.tz,
    )
    resolver = AnswerResolver(
        store=store,
        profile=config.profile,
        resume_path=config.path(config.profile.resume_path),
        backend=backend,
        answer_model=config.search.claude.answer_model,
        human=gateway,
        reply_timeout_seconds=config.search.answering.reply_timeout_minutes * 60,
        confirm_claude_answers=config.search.answering.confirm_claude_answers,
    )
    register_handlers(application, gateway, lambda: "\n".join(status_lines(config, store)))
    screenshots = _screenshot_dir(config)
    prune_old_files(screenshots, SCREENSHOT_RETENTION_DAYS)
    async with (
        _telegram_session(application, dry_run=dry_run, profile_id=config.profile_id),
        open_browser_profile(
            config.path(config.search.browser.profile_dir), config.search.browser.channel
        ) as page,
    ):
        if not dry_run:
            await _register_commands(application, chat_id)
        if isinstance(backend, ChatGPTWithFallback):
            backend.notify = gateway.notify
            if backend.fallback_notice:
                await gateway.notify(backend.fallback_notice)
        daemon = Daemon(
            config=config,
            store=store,
            scorer=Scorer.from_config(backend, config, resume_text),
            resolver=resolver,
            gateway=gateway,
            portals={name: build_portal(name) for name in config.enabled_portals()},
            page=page,
            save_screenshot=lambda label: save_failure_screenshot(page, screenshots, label),
            on_scheduled_search=(
                backend.scheduled_search_started
                if isinstance(backend, ChatGPTWithFallback)
                else None
            ),
        )
        if not dry_run:
            logger.info("apply-sathi running with the %s backend", backend.name)
        await _run_daemon(
            daemon, store, gateway, dry_run=dry_run, stop=stop, startup_warning=startup_warning
        )
