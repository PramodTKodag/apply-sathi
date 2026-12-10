"""`apply-sathi profile ...`: create, list and switch profiles."""

import contextlib
import logging
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from apply_sathi.browser import ensure_private_dir
from apply_sathi.config import AppConfig, ConfigError, load_config, run_readiness_problems
from apply_sathi.keychain import SecretStore
from apply_sathi.launch_agent import install, plist_path, render_plist
from apply_sathi.profiles import (
    ProfileError,
    create_profile,
    list_profile_ids,
    profile_command,
    profiles_dir,
    read_active,
    resolve_profile,
    write_active,
)
from apply_sathi.run_lock import run_lock_holder
from apply_sathi.runtime import linked_chat, local_today, open_store, startup_problems
from apply_sathi.store import JobStatus

logger = logging.getLogger(__name__)

EX_OK, EX_FAILED, EX_CONFIG = 0, 1, 78


@dataclass(frozen=True)
class ProfileSummary:
    profile_id: str
    work_status: str
    ready: bool
    applied_today: int
    waiting_for_approval: int
    approved_not_applied: int


def summarize_profile(repo_root: Path, profile_id: str) -> ProfileSummary:
    """Raises ConfigError when the profile's YAML is missing or invalid."""
    config = load_config(repo_root, profile_id)
    store = open_store(config)
    try:
        return ProfileSummary(
            profile_id=profile_id,
            work_status=config.profile.facts.work_status,
            # `profile use` also needs the Keychain token; list stays off the Keychain.
            ready=not run_readiness_problems(config) and linked_chat(store) is not None,
            applied_today=store.applied_count(local_today(config)),
            waiting_for_approval=len(store.jobs_with_status(JobStatus.PENDING_APPROVAL)),
            approved_not_applied=len(store.jobs_with_status(JobStatus.APPROVED)),
        )
    finally:
        store.close()


def profile_create(repo_root: Path, profile_id: str) -> int:
    try:
        root = create_profile(repo_root, profile_id)
    except ProfileError as exc:
        print(exc, file=sys.stderr)
        return EX_CONFIG
    print(f"created  {root}")
    print("Next:")
    for step in (
        f"fill in {root / 'config' / 'profile.yaml'} and {root / 'config' / 'search.yaml'}",
        f"put the resume where profile.yaml's resume_path points (relative to {root})",
        profile_command(profile_id, "secrets set telegram"),
        profile_command(profile_id, "telegram link"),
        profile_command(profile_id, "login"),
        profile_command(profile_id, "check"),
        f"apply-sathi profile use {profile_id}",
    ):
        print(f"  - {step}")
    return EX_OK


def profile_list(repo_root: Path) -> int:
    profile_ids = list_profile_ids(repo_root)
    if not profile_ids:
        print("No profiles yet. Run `apply-sathi profile create <id>`.")
        return EX_OK
    active = read_active(repo_root)
    for profile_id in profile_ids:
        print(_summary_line(repo_root, profile_id, active=profile_id == active))
    return EX_OK


def _summary_line(repo_root: Path, profile_id: str, *, active: bool) -> str:
    marker = "*" if active else " "
    try:
        summary = summarize_profile(repo_root, profile_id)
    except ConfigError:
        return (
            f"{marker} {profile_id:<16} config error: run `{profile_command(profile_id, 'check')}`"
        )
    return (
        f"{marker} {profile_id:<16} {summary.work_status:<11} "
        f"{'ready' if summary.ready else 'not ready':<9}  "
        f"applied today {summary.applied_today}  "
        f"waiting for approval {summary.waiting_for_approval}  "
        f"approved, not applied {summary.approved_not_applied}"
    )


SWITCH_WARNING = (
    "Cards waiting for approval expire after that profile's approval_expiry_hours "
    "(48 h by default), and Telegram keeps button taps for only 24 h while its bot is off. "
    "Approved jobs wait for that profile's next turn."
)


def _terminal_run_problem(repo_root: Path) -> str | None:
    """A `run` started by hand holds the lock with no service installed: stopping it is the
    owner's call, never ours."""
    holder = run_lock_holder(profiles_dir(repo_root))
    if holder is None or plist_path(Path.home()).exists():
        return None
    return f"apply-sathi is running in a terminal for {holder}. Stop it (Ctrl-C) first."


def _refuse_unless_ready(
    repo_root: Path, config: AppConfig, secrets: SecretStore, heading: str
) -> int | None:
    """Print why `config`'s profile cannot run as the service yet; None when it can."""
    store = open_store(config)
    try:
        problems = startup_problems(config, secrets, store, dry_run=False)
    finally:
        store.close()
    if problems:
        print(heading + "\n" + "\n".join(f"- {p}" for p in problems), file=sys.stderr)
        return EX_CONFIG
    terminal_run = _terminal_run_problem(repo_root)
    if terminal_run is not None:
        print(terminal_run, file=sys.stderr)
        return EX_CONFIG
    return None


def _write_and_start_service(repo_root: Path, config: AppConfig) -> int:
    """Render the plist and bootstrap it; launchctl stops the old service first."""
    log_dir = config.data_dir / "logs"
    try:
        ensure_private_dir(log_dir)  # launchd fails to start the job if its log folder is missing
    except OSError as exc:
        return _service_install_failed(str(exc))  # nothing installed yet: leave the old plist
    path = plist_path(Path.home())
    plist = render_plist(
        python=Path(sys.executable),
        project_root=repo_root,
        profile_id=config.profile_id,
        path_env=os.environ.get("PATH", "/usr/bin:/bin"),
        log_dir=log_dir,
    )
    try:
        install(plist, path)
    except (subprocess.CalledProcessError, OSError) as exc:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)  # do not leave a half-installed agent behind
        reason = (
            f"launchctl failed (exit {exc.returncode})"
            if isinstance(exc, subprocess.CalledProcessError)
            else str(exc)
        )
        return _service_install_failed(reason)
    print(f"Installed and started for {config.profile_id}: {path}")
    return EX_OK


def _service_install_failed(reason: str) -> int:
    logger.error("service install failed: %s", reason)
    print(f"Could not install the service: {reason}.", file=sys.stderr)
    return EX_FAILED


def install_launch_agent(repo_root: Path, config: AppConfig, secrets: SecretStore) -> int:
    """(Re)install the launchd service for `config`'s profile."""
    refusal = _refuse_unless_ready(repo_root, config, secrets, "Finish setup first:")
    if refusal is not None:
        return refusal
    return _write_and_start_service(repo_root, config)


def profile_use(
    repo_root: Path,
    target_id: str,
    *,
    ask: Callable[[str], str] = input,
    secrets_factory: Callable[[str], SecretStore] = SecretStore,
) -> int:
    try:
        resolve_profile(repo_root, target_id)
    except ProfileError as exc:
        print(exc, file=sys.stderr)
        return EX_CONFIG
    current = read_active(repo_root)
    if current == target_id:
        print(f"{target_id} is already the active profile.")
        return EX_OK
    try:
        config = load_config(repo_root, target_id)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return EX_CONFIG
    refusal = _refuse_unless_ready(
        repo_root, config, secrets_factory(target_id), f"{target_id} is not ready:"
    )
    if refusal is not None:
        return refusal
    if current is not None and current in list_profile_ids(repo_root):
        _print_queue_left_behind(repo_root, current)
        if ask(f"Switch from {current} to {target_id}? [y/N] ").strip().lower() not in {"y", "yes"}:
            print("Not switched.")
            return EX_FAILED
    write_active(repo_root, target_id)
    logger.info("active profile is now %s", target_id)
    print(f"Active profile: {target_id}")
    if not plist_path(Path.home()).exists():
        print("Start it with `apply-sathi run`, or `apply-sathi install-service` to run at login.")
        return EX_OK
    code = _write_and_start_service(repo_root, config)
    if code != EX_OK:
        print(
            f"The active profile is now {target_id}, but its service is not running. "
            "Run `apply-sathi install-service` to start it.",
            file=sys.stderr,
        )
    return code


def _print_queue_left_behind(repo_root: Path, profile_id: str) -> None:
    try:
        summary = summarize_profile(repo_root, profile_id)
    except ConfigError:
        print(f"Could not read {profile_id}'s queue (config error).")
        return
    print(
        f"{profile_id} still has {summary.waiting_for_approval} job(s) waiting for approval "
        f"and {summary.approved_not_applied} approved job(s) not applied yet."
    )
    print(SWITCH_WARNING)
