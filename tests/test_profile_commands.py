"""`profile create` and `profile list`. Everything here is fake data."""

from pathlib import Path

import pytest

from apply_sathi.config import AppConfig
from apply_sathi.profile_commands import profile_create, profile_list, summarize_profile
from apply_sathi.runtime import open_store
from apply_sathi.store import JobStatus, NewJob, Store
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

    assert profile_list(repo_root) == 0

    lines = capsys.readouterr().out.splitlines()  # sorted by id: beta, then test-user
    assert lines[0].startswith("  beta")
    assert "config error" in lines[0]
    assert "apply-sathi check --profile beta" in lines[0]
    assert lines[1].startswith("* test-user")
    assert "ready" in lines[1]


def test_profile_list_with_no_profiles_says_how_to_start(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert profile_list(tmp_path) == 0
    assert "apply-sathi profile create <id>" in capsys.readouterr().out
