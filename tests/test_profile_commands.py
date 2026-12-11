"""`profile create` and `profile list`. Everything here is fake data."""

import plistlib
import shutil
import subprocess
from pathlib import Path

import pytest

from apply_sathi import profile_commands
from apply_sathi.config import AppConfig, load_config
from apply_sathi.keychain import SecretName, SecretStore
from apply_sathi.launch_agent import ServiceDisabledError, plist_path
from apply_sathi.profile_commands import (
    profile_create,
    profile_list,
    profile_use,
    summarize_profile,
)
from apply_sathi.profiles import read_active
from apply_sathi.run_lock import hold_run_lock
from apply_sathi.runtime import open_store
from apply_sathi.store import JobStatus, NewJob, Store
from fakes import TELEGRAM_TOKEN, link_telegram
from test_keychain import MemoryKeyring
from test_profiles import make_repo


def _insert_job_with_status(store: Store, portal_job_id: str, status: JobStatus) -> None:
    """Add a job and move it to PENDING_APPROVAL or APPROVED through the store's own methods."""
    job_id = store.add_job(
        NewJob(
            portal="naukri",
            portal_job_id=portal_job_id,
            url=f"https://www.naukri.com/job-listings-backend-engineer-acme-{portal_job_id}",
            title="Backend Engineer",
            company="Acme Corp",
            location="Hyderabad",
            experience_text="5-10 Yrs",
            salary_text="Not disclosed",
            employment_text="Full Time, Permanent",
            description="Build APIs.",
            apply_type="easy",
        )
    )
    store.record_score(
        job_id,
        final_score=80,
        track="Backend",
        fits=["Stack: Python"],
        mismatches=[],
        not_stated=[],
        verdict="Python role",
    )
    if status is JobStatus.PENDING_APPROVAL:
        store.mark_approval_sent(job_id, message_id=int(portal_job_id))
    else:
        store.transition(job_id, status)


def test_profile_create_prints_next_steps_naming_the_profile(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_repo(tmp_path)

    assert profile_create(repo, "alpha") == 0

    out = capsys.readouterr().out
    assert str(repo / "profiles" / "alpha") in out
    assert "apply-sathi secrets set telegram --profile alpha" in out
    assert "apply-sathi telegram link --profile alpha" in out
    assert "apply-sathi login --profile alpha" in out
    assert "apply-sathi profile use alpha" in out


def test_profile_create_twice_fails_without_changes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_repo(tmp_path)
    profile_create(repo, "alpha")
    assert profile_create(repo, "alpha") == 78
    assert "already exists" in capsys.readouterr().err


def test_profile_create_rejects_a_bad_id(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert profile_create(make_repo(tmp_path), "Bad Id") == 78
    assert "not a valid profile id" in capsys.readouterr().err


def test_summary_counts_the_profiles_own_queue(app_config: AppConfig, repo_root: Path) -> None:
    link_telegram(app_config)
    store = open_store(app_config)
    try:
        for portal_job_id, status in (
            ("1", JobStatus.PENDING_APPROVAL),
            ("2", JobStatus.APPROVED),
            ("3", JobStatus.APPROVED),
        ):
            _insert_job_with_status(store, portal_job_id, status)
    finally:
        store.close()

    summary = summarize_profile(repo_root, "test-user")

    assert summary.profile_id == "test-user"
    assert summary.work_status == "experienced"
    assert summary.ready is True
    assert (summary.waiting_for_approval, summary.approved_not_applied) == (1, 2)
    assert summary.applied_today == 0


def test_profile_list_marks_the_active_profile_and_flags_broken_config(
    app_config: AppConfig, repo_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = repo_root / "profiles" / "beta" / "config"
    broken.mkdir(parents=True)
    (broken / "profile.yaml").write_text("not: [valid\n")

    link_telegram(app_config)

    assert profile_list(repo_root) == 0

    lines = capsys.readouterr().out.splitlines()  # sorted by id: beta, then test-user
    assert lines[0].startswith("  beta")
    assert "config error" in lines[0]
    assert "apply-sathi check --profile beta" in lines[0]
    assert lines[1].startswith("* test-user")
    assert " ready " in lines[1]
    assert "not ready" not in lines[1]


def test_profile_list_says_not_ready_until_telegram_is_linked(
    app_config: AppConfig, repo_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The same DB check `profile use` makes; list never reads the Keychain."""
    assert summarize_profile(repo_root, "test-user").ready is False

    assert profile_list(repo_root) == 0

    assert "not ready" in capsys.readouterr().out


def test_profile_list_with_no_profiles_says_how_to_start(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert profile_list(tmp_path) == 0
    assert "apply-sathi profile create <id>" in capsys.readouterr().out


@pytest.fixture
def two_ready_profiles(
    app_config: AppConfig, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> MemoryKeyring:
    """test-user (active) and beta, both ready: config, resume, token, Telegram linked."""
    beta = repo_root / "profiles" / "beta"
    shutil.copytree(app_config.root, beta)  # same synthetic config; separate DB, data, logs
    backend = MemoryKeyring()
    for profile_id in ("test-user", "beta"):
        SecretStore(profile_id, backend).set(SecretName.TELEGRAM_BOT_TOKEN, TELEGRAM_TOKEN)
        link_telegram(load_config(repo_root, profile_id))
    monkeypatch.setenv("HOME", str(repo_root / "home"))
    return backend


def test_use_switches_after_confirming_and_shows_the_old_queue(
    two_ready_profiles: MemoryKeyring, repo_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = open_store(load_config(repo_root, "test-user"))
    try:
        _insert_job_with_status(store, "1", JobStatus.APPROVED)
    finally:
        store.close()
    prompts: list[str] = []

    code = profile_use(
        repo_root,
        "beta",
        ask=lambda prompt: prompts.append(prompt) or "y",
        secrets_factory=lambda pid: SecretStore(pid, two_ready_profiles),
    )

    assert code == 0
    assert read_active(repo_root) == "beta"
    out = capsys.readouterr().out
    assert "test-user still has 0 job(s) waiting for approval and 1 approved" in out
    assert prompts == ["Switch from test-user to beta? [y/N] "]


def test_use_keeps_the_old_profile_when_not_confirmed(
    two_ready_profiles: MemoryKeyring, repo_root: Path
) -> None:
    code = profile_use(
        repo_root,
        "beta",
        ask=lambda prompt: "n",
        secrets_factory=lambda pid: SecretStore(pid, two_ready_profiles),
    )
    assert code == 1
    assert read_active(repo_root) == "test-user"


def test_use_refuses_a_profile_that_is_not_ready(
    app_config: AppConfig, repo_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shutil.copytree(app_config.root, repo_root / "profiles" / "beta")  # no token, not linked

    code = profile_use(
        repo_root,
        "beta",
        ask=lambda prompt: pytest.fail("must not ask"),
        secrets_factory=lambda pid: SecretStore(pid, MemoryKeyring()),
    )

    assert code == 78
    assert read_active(repo_root) == "test-user"
    err = capsys.readouterr().err
    assert "apply-sathi secrets set telegram --profile beta" in err
    assert "apply-sathi telegram link --profile beta" in err


def test_use_refuses_while_a_terminal_run_holds_the_lock(
    two_ready_profiles: MemoryKeyring, repo_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with hold_run_lock(repo_root / "profiles", "test-user"):
        code = profile_use(
            repo_root,
            "beta",
            ask=lambda prompt: pytest.fail("asked before refusing"),
            secrets_factory=lambda pid: SecretStore(pid, two_ready_profiles),
        )
    assert code == 78
    assert read_active(repo_root) == "test-user"
    assert "running in a terminal for test-user" in capsys.readouterr().err


def test_use_restarts_an_installed_service_for_the_new_profile(
    two_ready_profiles: MemoryKeyring, repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plist = plist_path(repo_root / "home")
    plist.parent.mkdir(parents=True)
    plist.write_bytes(b"old")
    installed: dict[str, bytes] = {}
    monkeypatch.setattr(
        profile_commands, "install", lambda data, path: installed.update(plist=data)
    )

    with hold_run_lock(repo_root / "profiles", "test-user"):  # the running service holds it
        code = profile_use(
            repo_root,
            "beta",
            ask=lambda prompt: "y",
            secrets_factory=lambda pid: SecretStore(pid, two_ready_profiles),
        )

    assert code == 0
    assert read_active(repo_root) == "beta"
    args = plistlib.loads(installed["plist"])["ProgramArguments"]
    assert args[-2:] == ["--profile", "beta"]


def test_use_says_how_to_recover_when_the_service_cannot_be_restarted(
    two_ready_profiles: MemoryKeyring,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    plist = plist_path(repo_root / "home")
    plist.parent.mkdir(parents=True)
    plist.write_bytes(b"old")

    def failing_install(data: bytes, path: Path) -> None:
        raise subprocess.CalledProcessError(5, ["launchctl"])

    monkeypatch.setattr(profile_commands, "install", failing_install)

    code = profile_use(
        repo_root,
        "beta",
        ask=lambda prompt: "y",
        secrets_factory=lambda pid: SecretStore(pid, two_ready_profiles),
    )

    assert code == 1
    assert read_active(repo_root) == "beta"
    err = capsys.readouterr().err
    assert "active profile is now beta, but its service is not running" in err
    assert "apply-sathi install-service" in err


def test_use_keeps_the_old_agent_and_says_how_to_turn_on_a_disabled_service(
    two_ready_profiles: MemoryKeyring,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    plist = plist_path(repo_root / "home")
    plist.parent.mkdir(parents=True)
    plist.write_bytes(b"old")

    def disabled_install(data: bytes, path: Path) -> None:
        raise ServiceDisabledError("turn it back on with `launchctl enable gui/501/x`")

    monkeypatch.setattr(profile_commands, "install", disabled_install)

    code = profile_use(
        repo_root,
        "beta",
        ask=lambda prompt: "y",
        secrets_factory=lambda pid: SecretStore(pid, two_ready_profiles),
    )

    assert code == 1
    assert plist.read_bytes() == b"old"
    err = capsys.readouterr().err
    assert "launchctl enable gui/501/x" in err
    assert "active profile is now beta, but its service is not running" in err


def test_use_says_how_to_recover_when_the_log_folder_cannot_be_made(
    two_ready_profiles: MemoryKeyring,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    plist = plist_path(repo_root / "home")
    plist.parent.mkdir(parents=True)
    plist.write_bytes(b"old")

    def unwritable(path: Path) -> None:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(profile_commands, "ensure_private_dir", unwritable)
    monkeypatch.setattr(
        profile_commands, "install", lambda data, path: pytest.fail("installed anyway")
    )

    code = profile_use(
        repo_root,
        "beta",
        ask=lambda prompt: "y",
        secrets_factory=lambda pid: SecretStore(pid, two_ready_profiles),
    )

    assert code == 1
    assert read_active(repo_root) == "beta"
    assert plist.read_bytes() == b"old"  # the loaded service's plist is left for install-service
    err = capsys.readouterr().err
    assert "Could not install the service" in err
    assert "Permission denied" in err
    assert "active profile is now beta, but its service is not running" in err
    assert "apply-sathi install-service" in err


def test_use_of_the_active_profile_is_a_no_op(
    two_ready_profiles: MemoryKeyring, repo_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = profile_use(
        repo_root,
        "test-user",
        ask=lambda prompt: pytest.fail("must not ask"),
        secrets_factory=lambda pid: SecretStore(pid, two_ready_profiles),
    )
    assert code == 0
    assert "already the active profile" in capsys.readouterr().out


def test_use_with_no_active_profile_does_not_ask(
    two_ready_profiles: MemoryKeyring, repo_root: Path
) -> None:
    (repo_root / "profiles" / "active").unlink()
    code = profile_use(
        repo_root,
        "beta",
        ask=lambda prompt: pytest.fail("must not ask"),
        secrets_factory=lambda pid: SecretStore(pid, two_ready_profiles),
    )
    assert code == 0
    assert read_active(repo_root) == "beta"
