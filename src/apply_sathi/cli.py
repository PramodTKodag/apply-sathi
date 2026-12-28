"""Command-line entry point: setup, checks, the service and its launchd agent."""

import argparse
import asyncio
import getpass
import logging
import os
import signal
import sys
import unicodedata
from collections.abc import Callable
from pathlib import Path

from playwright.async_api import Error as PlaywrightError
from telegram import Bot
from telegram.error import Conflict, InvalidToken, TelegramError

from apply_sathi import __version__
from apply_sathi.browser import TargetClosedError, open_browser_profile
from apply_sathi.chatgpt import auth as chatgpt_auth
from apply_sathi.claude.backend import ClaudeError
from apply_sathi.config import (
    PLAYWRIGHT_BROWSERS_DIRNAME,
    AppConfig,
    ConfigError,
    chatgpt_credentials_dir,
    load_config,
)
from apply_sathi.inspection import inspect_portal
from apply_sathi.keychain import (
    SECRET_TARGETS,
    SecretName,
    SecretStore,
    SecretUnavailable,
    secret_set_command,
    shape_warning,
)
from apply_sathi.launch_agent import plist_path, uninstall
from apply_sathi.logging_setup import RedactingFilter, setup_logging
from apply_sathi.portals.base import PageLayoutChanged, PortalBlocked
from apply_sathi.portals.registry import build_portal
from apply_sathi.profile_commands import (
    install_launch_agent,
    profile_create,
    profile_list,
    profile_use,
)
from apply_sathi.profiles import ProfileError, profiles_dir, resolve_profile
from apply_sathi.run_lock import RunLockBusy, hold_run_lock
from apply_sathi.runtime import (
    StartupProblem,
    check_report,
    open_store,
    run_service,
    status_lines,
)
from apply_sathi.store import Setting
from apply_sathi.telegram_bot import TelegramUnavailable, wait_for_link

logger = logging.getLogger(__name__)

EX_OK, EX_FAILED, EX_CONFIG = 0, 1, 78
LINK_TIMEOUT_SECONDS = 300
LOCKED_COMMANDS = frozenset({"run", "dry-run", "login", "inspect", "telegram"})
# Lines `inspect_portal` prints when a selector is missing or a page could not be checked.
INSPECTION_FAILURE_MARKERS = ("MISSING", " blocked by ", " failed: ")
MAX_DISPLAY_NAME_CHARS = 64
_INVISIBLE_CATEGORIES = frozenset({"Cc", "Cf"})  # control and bidi/format characters
PROFILE_IN_USE_HINT = (
    "Could not open the apply-sathi browser profile. If the service is running, stop it "
    "with `apply-sathi uninstall-service`, then try again."
)
BROWSER_CLOSED_HINT = (
    "The apply-sathi browser closed. The background service restarts by itself; "
    "if you ran it by hand, start it again."
)


def _profile_option() -> argparse.ArgumentParser:
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument(
        "--profile", metavar="ID", help="profile to use (default: the active profile)"
    )
    return parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="apply-sathi",
        description="Supervised job-application assistant with Telegram approvals.",
    )
    parser.add_argument("--version", action="version", version=f"apply-sathi {__version__}")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="project folder")
    parser.add_argument("--verbose", action="store_true", help="debug logging")
    profile_option = _profile_option()
    commands = parser.add_subparsers(dest="command", required=True)
    profile = commands.add_parser("profile", help="create, list and switch profiles")
    profile_commands = profile.add_subparsers(dest="profile_command", required=True)
    profile_commands.add_parser("create", help="create a profile from the examples").add_argument(
        "profile_id", metavar="ID"
    )
    profile_commands.add_parser("list", help="show every profile and its queue")
    profile_commands.add_parser("use", help="switch the bot to a profile").add_argument(
        "profile_id", metavar="ID"
    )
    chatgpt = commands.add_parser("chatgpt", help="manage the shared ChatGPT connection")
    chatgpt_commands = chatgpt.add_subparsers(dest="chatgpt_command", required=True)
    chatgpt_commands.add_parser("login", help="authorize ChatGPT plan usage in your browser")
    chatgpt_commands.add_parser("logout", help="remove the local ChatGPT connection")
    secrets = commands.add_parser("secrets", help="manage Keychain secrets")
    secrets_commands = secrets.add_subparsers(dest="secrets_command", required=True)
    secrets_set = secrets_commands.add_parser(
        "set", help="save a secret to Keychain", parents=[profile_option]
    )
    secrets_set.add_argument("target", choices=sorted(SECRET_TARGETS))
    telegram = commands.add_parser("telegram", help="Telegram setup")
    telegram_commands = telegram.add_subparsers(dest="telegram_command", required=True)
    telegram_commands.add_parser(
        "link", help="link your Telegram account to the bot", parents=[profile_option]
    )
    for name, help_text in (
        ("login", "log in to a portal in the apply-sathi browser"),
        ("inspect", "check a portal's page selectors on the live site"),
    ):
        command = commands.add_parser(name, help=help_text, parents=[profile_option])
        command.add_argument("portal", nargs="?", help="portal name (default: first enabled)")
    for name, help_text in (
        ("resume", "clear a pause"),
        ("check", "check everything `run` needs"),
        ("dry-run", "search and score once; never apply"),
        ("run", "run the service"),
        ("status", "show today's progress and queue"),
    ):
        commands.add_parser(name, help=help_text, parents=[profile_option])
    for name, help_text in (
        ("install-service", "start the active profile's service at login with launchd"),
        ("uninstall-service", "stop and remove the launchd service"),
    ):
        commands.add_parser(name, help=help_text)
    return parser


def main(argv: list[str] | None = None) -> int:
    os.umask(0o077)
    args = build_parser().parse_args(argv)
    repo_root: Path = args.root.resolve()
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(repo_root / PLAYWRIGHT_BROWSERS_DIRNAME))
    try:
        return _dispatch(args, repo_root)
    except EOFError:  # stdin closed: every prompt counts as a "no"
        print("No input; cancelled.", file=sys.stderr)
        return EX_FAILED


def _dispatch(args: argparse.Namespace, repo_root: Path) -> int:
    if args.command == "profile":
        if args.profile_command == "create":
            return profile_create(repo_root, args.profile_id)
        if args.profile_command == "use":
            return profile_use(repo_root, args.profile_id)
        return profile_list(repo_root)
    if args.command == "chatgpt":
        return _chatgpt_connection(repo_root, args.chatgpt_command)
    if args.command == "uninstall-service":
        return _uninstall_service()
    try:
        profile_id = resolve_profile(repo_root, getattr(args, "profile", None))
    except ProfileError as exc:
        print(exc, file=sys.stderr)
        return EX_CONFIG
    if args.command == "secrets":
        return _secrets_set(SECRET_TARGETS[args.target], profile_id)
    try:
        config = load_config(repo_root, profile_id)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return EX_CONFIG
    redactor = setup_logging(config.data_dir / "logs", verbose=args.verbose)
    secrets = SecretStore(profile_id)
    handlers: dict[str, Callable[[], int]] = {
        "telegram": lambda: asyncio.run(_telegram_link(config, secrets)),
        "login": lambda: asyncio.run(_login(config, args.portal)),
        "inspect": lambda: asyncio.run(_inspect(config, args.portal)),
        "resume": lambda: _resume(config),
        "check": lambda: _check(config, secrets),
        "dry-run": lambda: _service(config, secrets, redactor, dry_run=True),
        "run": lambda: _service(config, secrets, redactor, dry_run=False),
        "install-service": lambda: install_launch_agent(repo_root, config, secrets),
        "status": lambda: _status(config),
    }
    if args.command not in LOCKED_COMMANDS:
        return handlers[args.command]()
    try:
        with hold_run_lock(profiles_dir(repo_root), profile_id):
            return handlers[args.command]()
    except RunLockBusy as exc:
        logger.error("%s", exc)
        print(
            f"{exc}. Stop it first: `apply-sathi uninstall-service`, or Ctrl-C in the "
            "terminal running it.",
            file=sys.stderr,
        )
        return EX_CONFIG


# ---- setup ---------------------------------------------------------------------------------


def _chatgpt_connection(repo_root: Path, command: str) -> int:
    directory = chatgpt_credentials_dir(repo_root)
    try:
        if command == "login":
            print("Continue with ChatGPT in your browser and allow plan usage.", flush=True)
            chatgpt_auth.login(directory)
            print("ChatGPT connected for all Apply Sathi profiles.")
        else:
            chatgpt_auth.logout(directory)
            print("Local ChatGPT connection removed.")
    except ClaudeError as exc:
        print(exc, file=sys.stderr)
        return EX_FAILED
    except (OSError, ValueError):
        print("Could not access the local ChatGPT credential store.", file=sys.stderr)
        return EX_FAILED
    return EX_OK


def _secrets_set(name: SecretName, profile_id: str) -> int:
    value = getpass.getpass(f"Paste {name.value} (input is hidden): ").strip()
    if not value:
        print("Nothing entered; nothing saved.", file=sys.stderr)
        return EX_FAILED
    warning = shape_warning(name, value)
    if warning and not _confirmed(
        input(f"That does not look right: {warning}. Save anyway? [y/N] ")
    ):
        print("Not saved.")
        return EX_FAILED
    try:
        SecretStore(profile_id).set(name, value)
    except SecretUnavailable as exc:
        print(f"Keychain error: {exc}", file=sys.stderr)
        return EX_FAILED
    print(f"Saved {name.value} to Keychain.")
    return EX_OK


def _confirmed(answer: str) -> bool:
    return answer.strip().lower() in {"y", "yes"}


def _display_name(untrusted: str) -> str:
    """A Telegram first name is attacker-controlled: drop terminal-control and bidi characters."""
    visible = "".join(c for c in untrusted if unicodedata.category(c) not in _INVISIBLE_CATEGORIES)
    return visible[:MAX_DISPLAY_NAME_CHARS]


def _telegram_failure_message(cause: BaseException | None, profile_id: str) -> str:
    """Only the failure kind is shown: network error text can carry the request URL and token."""
    if isinstance(cause, Conflict):
        return (
            "Another apply-sathi is reading this bot's messages. Stop the service with "
            "`apply-sathi uninstall-service`, then try again."
        )
    if isinstance(cause, InvalidToken):
        return (
            "Telegram rejected the bot token: run "
            f"`{secret_set_command(SecretName.TELEGRAM_BOT_TOKEN, profile_id)}`"
        )
    kind = type(cause).__name__ if cause is not None else "unknown error"
    return f"Could not reach Telegram ({kind}). Check the network and try again."


async def _telegram_link(config: AppConfig, secrets: SecretStore) -> int:
    try:
        token = secrets.get(SecretName.TELEGRAM_BOT_TOKEN)
    except SecretUnavailable as exc:
        print(exc, file=sys.stderr)
        return EX_CONFIG
    print("Open Telegram and send any message to your bot (waiting up to 5 minutes)...")
    try:
        async with Bot(token) as bot:
            candidate = await wait_for_link(bot, LINK_TIMEOUT_SECONDS)
    except TelegramUnavailable as exc:
        print(_telegram_failure_message(exc.__cause__, secrets.profile_id), file=sys.stderr)
        return EX_FAILED
    except TelegramError as exc:
        print(_telegram_failure_message(exc, secrets.profile_id), file=sys.stderr)
        return EX_FAILED
    if candidate is None:
        print("No message arrived. Run the command again.", file=sys.stderr)
        return EX_FAILED
    name = _display_name(candidate.first_name)
    answer = await asyncio.to_thread(
        input, f"Link Telegram user {name} (id {candidate.user_id})? [y/N] "
    )
    if not _confirmed(answer):
        print("Not linked.")
        return EX_FAILED
    store = open_store(config)
    try:
        store.set_setting(Setting.TELEGRAM_CHAT_ID, str(candidate.chat_id))
        store.set_setting(Setting.TELEGRAM_USER_ID, str(candidate.user_id))
    finally:
        store.close()
    print("Linked. Only this account can approve jobs or answer questions.")
    return EX_OK


def _portal_name(config: AppConfig, requested: str | None) -> str | None:
    enabled = list(config.enabled_portals())
    if requested is None:
        return enabled[0] if enabled else None
    return requested if requested in enabled else None


async def _login(config: AppConfig, requested: str | None) -> int:
    name = _portal_name(config, requested)
    if name is None:
        print("No such enabled portal in config/search.yaml.", file=sys.stderr)
        return EX_CONFIG
    portal = build_portal(name)
    browser = config.search.browser
    try:
        async with open_browser_profile(config.path(browser.profile_dir), browser.channel) as page:
            await page.goto(portal.login_url)
            await asyncio.to_thread(
                input, f"Log in to {name} in the browser window, then press Enter here. "
            )
            logged_in = await portal.is_logged_in(page)
    except PlaywrightError as exc:
        logger.warning("login browser error: %s", exc)
        print(PROFILE_IN_USE_HINT, file=sys.stderr)
        return EX_FAILED
    except (PortalBlocked, PageLayoutChanged) as exc:
        logger.warning("login check failed: %s", exc)
        print(f"Could not tell whether you are logged in to {name}: {exc}", file=sys.stderr)
        return EX_FAILED
    if not logged_in:
        print(f"Still not logged in to {name}. Run the command again.", file=sys.stderr)
        return EX_FAILED
    print(f"Logged in to {name}. If apply-sathi is paused, run `apply-sathi resume`.")
    return EX_OK


async def _inspect(config: AppConfig, requested: str | None) -> int:
    name = _portal_name(config, requested)
    if name is None:
        print("No such enabled portal in config/search.yaml.", file=sys.stderr)
        return EX_CONFIG
    urls = config.search.portals[name].search_urls
    if not urls:
        print(f"Add a search URL for {name} in config/search.yaml first.", file=sys.stderr)
        return EX_CONFIG
    browser = config.search.browser
    portal = build_portal(name)
    search_url = portal.search_url(str(urls[0]), config.search.filters.salary_lpa)
    try:
        async with open_browser_profile(config.path(browser.profile_dir), browser.channel) as page:
            lines = await inspect_portal(page, portal, search_url, config.data_dir / "snapshots")
    except PlaywrightError as exc:
        logger.warning("inspect browser error: %s", exc)
        print(PROFILE_IN_USE_HINT, file=sys.stderr)
        return EX_FAILED
    print("\n".join(lines))
    failed = any(marker in line for line in lines for marker in INSPECTION_FAILURE_MARKERS)
    return EX_FAILED if failed else EX_OK


# ---- operating -----------------------------------------------------------------------------


def _resume(config: AppConfig) -> int:
    store = open_store(config)
    try:
        reason = store.get_setting(Setting.PAUSED_REASON)
        store.delete_setting(Setting.PAUSED_REASON)
        store.set_setting(Setting.CONSECUTIVE_FAILURES, "0")
    finally:
        store.close()
    print(f"Resumed (was paused: {reason})." if reason else "apply-sathi was not paused.")
    return EX_OK


def _check(config: AppConfig, secrets: SecretStore) -> int:
    try:
        lines, ready = asyncio.run(check_report(config, secrets))
    except SecretUnavailable as exc:
        print(exc, file=sys.stderr)
        return EX_CONFIG
    print("\n".join(lines))
    print("Ready to run." if ready else "Not ready yet; fix the lines above.")
    return EX_OK if ready else EX_CONFIG


def _service(
    config: AppConfig, secrets: SecretStore, redactor: RedactingFilter, *, dry_run: bool
) -> int:
    try:
        asyncio.run(_service_until_signalled(config, secrets, redactor, dry_run=dry_run))
    except StartupProblem as exc:
        # Never log the exception itself: its cause chain can carry the bot token.
        logger.error("cannot start: %s", "; ".join(exc.problems))
        print("Cannot start yet:\n" + "\n".join(f"- {p}" for p in exc.problems), file=sys.stderr)
        return EX_CONFIG
    except TargetClosedError:
        # A non-zero exit lets launchd's KeepAlive restart the service with a fresh browser.
        logger.error("the browser closed; exiting so the service restarts with a fresh browser")
        print(BROWSER_CLOSED_HINT, file=sys.stderr)
        return EX_FAILED
    except PlaywrightError as exc:
        logger.error("browser error at startup: %s", exc)
        print(PROFILE_IN_USE_HINT, file=sys.stderr)
        return EX_CONFIG
    return EX_OK


async def _service_until_signalled(
    config: AppConfig, secrets: SecretStore, redactor: RedactingFilter, *, dry_run: bool
) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signal_number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        loop.add_signal_handler(signal_number, _request_stop, stop, signal_number)
    await run_service(config, secrets, redactor, dry_run=dry_run, stop=stop)
    logger.info("apply-sathi stopped cleanly")


def _request_stop(stop: asyncio.Event, signal_number: signal.Signals) -> None:
    logger.info("stop requested (%s); finishing the current step", signal_number.name)
    stop.set()


def _uninstall_service() -> int:
    removed = uninstall(plist_path(Path.home()))
    print("Service stopped and removed." if removed else "The service was not installed.")
    return EX_OK


def _status(config: AppConfig) -> int:
    store = open_store(config)
    try:
        lines = status_lines(config, store)
    finally:
        store.close()
    print("\n".join(lines))
    return EX_OK
