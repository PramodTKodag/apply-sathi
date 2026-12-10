"""`apply-sathi profile ...`: create, list and switch profiles."""

import sys
from dataclasses import dataclass
from pathlib import Path

from apply_sathi.config import ConfigError, load_config, run_readiness_problems
from apply_sathi.profiles import (
    ProfileError,
    create_profile,
    list_profile_ids,
    profile_command,
    profile_root,
    read_active,
)
from apply_sathi.runtime import local_today, open_store
from apply_sathi.store import JobStatus

EX_OK, EX_CONFIG = 0, 78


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
    config = load_config(profile_root(repo_root, profile_id))
    store = open_store(config)
    try:
        return ProfileSummary(
            profile_id=profile_id,
            work_status=config.profile.facts.work_status,
            ready=not run_readiness_problems(config),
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
