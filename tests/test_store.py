import sqlite3
import stat
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from apply_sathi.store import (
    _SCHEMA,
    InvalidTransition,
    JobNotFound,
    JobStatus,
    NewJob,
    Setting,
    Store,
)

NOW = datetime(2026, 12, 8, 10, 0, tzinfo=UTC)
TODAY = date(2026, 12, 8)


def make_job(job_id: str = "101", portal: str = "naukri") -> NewJob:
    return NewJob(
        portal=portal,
        portal_job_id=job_id,
        url=f"https://www.naukri.com/job-listings-backend-engineer-acme-{job_id}",
        title="Senior Backend Engineer",
        company="Acme Corp",
        location="Hyderabad",
        experience_text="5-10 Yrs",
        salary_text="Not disclosed",
        employment_text="Full Time, Permanent",
        description="Build APIs.",
        apply_type="easy",
    )


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock(NOW)


@pytest.fixture
def store(clock: Clock) -> Store:
    return Store.in_memory(clock=clock)


def drive_to(store: Store, job_id: int, *path: JobStatus) -> None:
    for status in path:
        store.transition(job_id, status)


def test_add_and_get_job(store: Store) -> None:
    job_id = store.add_job(make_job())
    job = store.get_job(job_id)
    assert job.status is JobStatus.DISCOVERED
    assert job.title == "Senior Backend Engineer"
    assert (job.fits, job.mismatches, job.not_stated, job.verdict) == ((), (), (), "")
    assert store.has_job("naukri", "101")
    assert not store.has_job("naukri", "102")


def test_same_portal_job_cannot_be_added_twice(store: Store) -> None:
    store.add_job(make_job())
    with pytest.raises(Exception, match="UNIQUE"):
        store.add_job(make_job())


def test_full_happy_path(store: Store) -> None:
    job_id = store.add_job(make_job())
    store.record_first_pass(job_id, 72)
    store.record_score(
        job_id,
        final_score=81,
        track="Backend",
        fits=["Stack: Python, on your profile"],
        mismatches=["Work mode: on-site, you want remote"],
        not_stated=["salary", "experience_range"],
        verdict="Python role, but on-site",
    )
    store.mark_approval_sent(job_id, message_id=55)
    drive_to(store, job_id, JobStatus.APPROVED, JobStatus.APPLYING)
    store.mark_applied(job_id, TODAY)
    job = store.get_job(job_id)
    assert job.status is JobStatus.APPLIED
    assert (job.first_pass_score, job.final_score, job.track) == (72, 81, "Backend")
    assert job.fits == ("Stack: Python, on your profile",)
    assert job.mismatches == ("Work mode: on-site, you want remote",)
    assert job.not_stated == ("salary", "experience_range")
    assert job.verdict == "Python role, but on-site"
    assert job.telegram_message_id == 55
    assert store.applied_count(TODAY) == 1
    assert store.applied_count(TODAY, portal="naukri") == 1
    assert store.applied_count(TODAY, portal="other") == 0


def test_already_applied_on_the_portal_is_applied_but_uses_no_cap(store: Store) -> None:
    job_id = store.add_job(make_job())
    store.record_score(
        job_id, final_score=80, track="T", fits=["r"], mismatches=[], not_stated=[], verdict=""
    )
    drive_to(store, job_id, JobStatus.APPROVED, JobStatus.APPLYING)
    store.mark_already_applied(job_id)
    job = store.get_job(job_id)
    assert job.status is JobStatus.APPLIED
    assert job.status_reason == "already applied on the portal"
    assert store.applied_count(TODAY) == 0
    assert store.applied_count(TODAY, portal="naukri") == 0


def test_each_start_of_an_apply_is_counted(store: Store) -> None:
    job_id = store.add_job(make_job())
    store.record_score(
        job_id, final_score=80, track="T", fits=["r"], mismatches=[], not_stated=[], verdict=""
    )
    drive_to(store, job_id, JobStatus.APPROVED)
    assert store.get_job(job_id).apply_attempts == 0
    for attempt in (1, 2):
        store.transition(job_id, JobStatus.APPLYING)
        store.transition(job_id, JobStatus.APPROVED, "the browser closed while applying")
        assert store.get_job(job_id).apply_attempts == attempt


def test_an_approved_job_can_be_given_up_on(store: Store) -> None:
    job_id = store.add_job(make_job())
    store.record_score(
        job_id, final_score=80, track="T", fits=["r"], mismatches=[], not_stated=[], verdict=""
    )
    drive_to(store, job_id, JobStatus.APPROVED)
    store.transition(job_id, JobStatus.FAILED, "gave up")
    assert store.get_job(job_id).status is JobStatus.FAILED


def test_forbidden_transition_raises(store: Store) -> None:
    job_id = store.add_job(make_job())
    with pytest.raises(InvalidTransition, match="discovered -> applying"):
        store.transition(job_id, JobStatus.APPLYING)
    assert store.get_job(job_id).status is JobStatus.DISCOVERED


def test_unknown_job_raises(store: Store) -> None:
    with pytest.raises(JobNotFound):
        store.get_job(999)


def test_add_job_with_skip_status(store: Store) -> None:
    job_id = store.add_job(make_job(), JobStatus.SKIPPED_FILTERED, "excluded company")
    job = store.get_job(job_id)
    assert job.status is JobStatus.SKIPPED_FILTERED
    assert job.status_reason == "excluded company"


def test_expire_stale_approvals(store: Store, clock: Clock) -> None:
    old = store.add_job(make_job("1"))
    store.record_score(
        old, final_score=80, track="T", fits=["r"], mismatches=[], not_stated=[], verdict=""
    )
    store.mark_approval_sent(old, 1)
    clock.now = NOW + timedelta(hours=10)
    fresh = store.add_job(make_job("2"))
    store.record_score(
        fresh, final_score=80, track="T", fits=["r"], mismatches=[], not_stated=[], verdict=""
    )
    store.mark_approval_sent(fresh, 2)
    expired = store.expire_stale_approvals(older_than=NOW + timedelta(hours=1))
    assert [job.id for job in expired] == [old]
    assert store.get_job(old).status is JobStatus.EXPIRED
    assert store.get_job(fresh).status is JobStatus.PENDING_APPROVAL


def needs_human_job(store: Store) -> int:
    job_id = store.add_job(make_job())
    store.record_score(
        job_id, final_score=80, track="T", fits=["r"], mismatches=[], not_stated=[], verdict=""
    )
    drive_to(store, job_id, JobStatus.APPROVED, JobStatus.APPLYING, JobStatus.NEEDS_HUMAN)
    return job_id


def failed_job(store: Store) -> int:
    job_id = store.add_job(make_job())
    store.record_score(
        job_id, final_score=80, track="T", fits=["r"], mismatches=[], not_stated=[], verdict=""
    )
    drive_to(store, job_id, JobStatus.APPROVED, JobStatus.APPLYING, JobStatus.FAILED)
    return job_id


@pytest.mark.parametrize("make_job_to_mark", [needs_human_job, failed_job])
def test_a_job_the_owner_applied_to_by_hand_is_applied_and_counted(
    store: Store, make_job_to_mark: Callable[[Store], int]
) -> None:
    job_id = make_job_to_mark(store)
    store.mark_applied_by_hand(job_id, TODAY)
    job = store.get_job(job_id)
    assert job.status is JobStatus.APPLIED
    assert job.status_reason == "applied by you"
    assert store.applied_count(TODAY) == 1
    assert store.applied_count(TODAY, portal="naukri") == 1


@pytest.mark.parametrize("make_job_to_mark", [needs_human_job, failed_job])
def test_marking_applied_by_hand_leaves_the_failure_streak_alone(
    store: Store, make_job_to_mark: Callable[[Store], int]
) -> None:
    job_id = make_job_to_mark(store)
    store.set_setting(Setting.CONSECUTIVE_FAILURES, "2")
    store.mark_applied_by_hand(job_id, TODAY)
    assert store.get_setting(Setting.CONSECUTIVE_FAILURES) == "2"


@pytest.mark.parametrize("make_job_to_mark", [needs_human_job, failed_job])
def test_needs_human_and_failed_reach_applied_only_through_mark_applied_by_hand(
    store: Store, make_job_to_mark: Callable[[Store], int]
) -> None:
    job_id = make_job_to_mark(store)
    status = store.get_job(job_id).status
    with pytest.raises(InvalidTransition):
        store.transition(job_id, JobStatus.APPLIED)
    with pytest.raises(InvalidTransition):
        store.mark_applied(job_id, TODAY)
    with pytest.raises(InvalidTransition):
        store.mark_already_applied(job_id)
    assert store.get_job(job_id).status is status


@pytest.mark.parametrize(
    "path",
    [
        (JobStatus.APPROVED,),
        (JobStatus.APPROVED, JobStatus.APPLYING),
    ],
)
def test_marking_applied_by_hand_refuses_a_job_that_does_not_need_the_owner(
    store: Store, path: tuple[JobStatus, ...]
) -> None:
    job_id = store.add_job(make_job())
    store.record_score(
        job_id, final_score=80, track="T", fits=["r"], mismatches=[], not_stated=[], verdict=""
    )
    drive_to(store, job_id, *path)
    with pytest.raises(InvalidTransition):
        store.mark_applied_by_hand(job_id, TODAY)
    assert store.get_job(job_id).status is path[-1]
    assert store.applied_count(TODAY) == 0


def test_a_failed_job_is_requeued_with_its_apply_attempts_reset(store: Store) -> None:
    job_id = store.add_job(make_job())
    store.record_score(
        job_id, final_score=80, track="T", fits=["r"], mismatches=[], not_stated=[], verdict=""
    )
    drive_to(store, job_id, JobStatus.APPROVED)
    for _ in range(3):
        drive_to(store, job_id, JobStatus.APPLYING, JobStatus.APPROVED)
    store.transition(job_id, JobStatus.FAILED, "gave up")
    store.set_setting(Setting.CONSECUTIVE_FAILURES, "2")

    store.requeue_failed(job_id)

    job = store.get_job(job_id)
    assert (job.status, job.status_reason) == (JobStatus.APPROVED, "retry requested by you")
    assert job.apply_attempts == 0
    assert store.get_setting(Setting.CONSECUTIVE_FAILURES) == "2"


def job_in(store: Store, status: JobStatus) -> int:
    """A job brought to `status` the way the app gets it there."""
    if status in (
        JobStatus.DISCOVERED,
        JobStatus.SKIPPED_FILTERED,
        JobStatus.SKIPPED_EXTERNAL,
        JobStatus.SKIPPED_LOW_FIT,
    ):
        return store.add_job(make_job(), status)
    job_id = store.add_job(make_job())
    store.record_score(
        job_id, final_score=80, track="T", fits=["r"], mismatches=[], not_stated=[], verdict=""
    )
    if status is JobStatus.SCORED:
        return job_id
    store.mark_approval_sent(job_id, 1)
    if status in (JobStatus.SKIPPED_BY_USER, JobStatus.EXPIRED, JobStatus.APPROVED):
        drive_to(store, job_id, status)
    elif status is JobStatus.APPLIED:
        drive_to(store, job_id, JobStatus.APPROVED, JobStatus.APPLYING)
        store.mark_applied(job_id, TODAY)
    elif status is not JobStatus.PENDING_APPROVAL:
        drive_to(store, job_id, JobStatus.APPROVED, JobStatus.APPLYING)
        if status is not JobStatus.APPLYING:
            drive_to(store, job_id, status)
    assert store.get_job(job_id).status is status
    return job_id


@pytest.mark.parametrize("status", [s for s in JobStatus if s is not JobStatus.FAILED])
def test_only_a_failed_job_can_be_requeued(store: Store, status: JobStatus) -> None:
    job_id = job_in(store, status)
    with pytest.raises(InvalidTransition):
        store.requeue_failed(job_id)
    assert store.get_job(job_id).status is status


def test_transition_cannot_requeue_a_failed_job(store: Store) -> None:
    job_id = failed_job(store)
    with pytest.raises(InvalidTransition):
        store.transition(job_id, JobStatus.APPROVED)
    assert store.get_job(job_id).status is JobStatus.FAILED


def test_transition_refuses_targets_with_dedicated_methods(store: Store) -> None:
    job_id = store.add_job(make_job())
    store.record_score(
        job_id, final_score=80, track="T", fits=["r"], mismatches=[], not_stated=[], verdict=""
    )
    store.mark_approval_sent(job_id, 1)
    drive_to(store, job_id, JobStatus.APPROVED, JobStatus.APPLYING)
    with pytest.raises(InvalidTransition, match="mark_applied"):
        store.transition(job_id, JobStatus.APPLIED)
    assert store.get_job(job_id).status is JobStatus.APPLYING


def test_applying_job_cannot_be_applied_twice(store: Store) -> None:
    job_id = store.add_job(make_job())
    store.record_score(
        job_id, final_score=80, track="T", fits=["r"], mismatches=[], not_stated=[], verdict=""
    )
    store.mark_approval_sent(job_id, 1)
    drive_to(store, job_id, JobStatus.APPROVED, JobStatus.APPLYING)
    with pytest.raises(InvalidTransition, match="applying -> applying"):
        store.transition(job_id, JobStatus.APPLYING)
    assert store.get_job(job_id).status is JobStatus.APPLYING


def test_recover_interrupted_marks_needs_human(store: Store) -> None:
    job_id = store.add_job(make_job())
    store.record_score(
        job_id, final_score=80, track="T", fits=["r"], mismatches=[], not_stated=[], verdict=""
    )
    store.mark_approval_sent(job_id, 1)
    drive_to(store, job_id, JobStatus.APPROVED, JobStatus.APPLYING)
    recovered = store.recover_interrupted()
    assert [job.id for job in recovered] == [job_id]
    assert store.get_job(job_id).status is JobStatus.NEEDS_HUMAN


def test_status_counts_and_updated_since(store: Store, clock: Clock) -> None:
    store.add_job(make_job("1"), JobStatus.SKIPPED_EXTERNAL, "company site")
    clock.now = NOW + timedelta(hours=2)
    store.add_job(make_job("2"))
    counts = store.status_counts_since(NOW + timedelta(hours=1))
    assert counts == {JobStatus.DISCOVERED: 1}
    external = store.jobs_updated_since(NOW, [JobStatus.SKIPPED_EXTERNAL])
    assert [job.portal_job_id for job in external] == ["1"]


def test_daily_counter_respects_limit(store: Store) -> None:
    assert store.try_consume_daily(TODAY, "claude_calls", 2)
    assert store.try_consume_daily(TODAY, "claude_calls", 2)
    assert not store.try_consume_daily(TODAY, "claude_calls", 2)
    assert store.try_consume_daily(TODAY + timedelta(days=1), "claude_calls", 2)


def test_search_runs_are_recorded_per_slot(store: Store) -> None:
    assert not store.search_ran(TODAY, "10:00")
    store.mark_search_ran(TODAY, "10:00")
    store.mark_search_ran(TODAY, "10:00")
    assert store.search_ran(TODAY, "10:00")
    assert not store.search_ran(TODAY, "16:00")


def test_settings_round_trip(store: Store) -> None:
    assert store.get_setting(Setting.PAUSED_REASON) is None
    store.set_setting(Setting.PAUSED_REASON, "captcha")
    assert store.get_setting(Setting.PAUSED_REASON) == "captcha"
    store.delete_setting(Setting.PAUSED_REASON)
    assert store.get_setting(Setting.PAUSED_REASON) is None


def test_saved_answers_and_answer_log(store: Store) -> None:
    job_id = store.add_job(make_job())
    store.log_answer(job_id, "Notice period?", "rule", "30")
    assert store.saved_answer("k1") is None
    store.save_answer("k1", "Visa status?", "Citizen", "human")
    store.save_answer("k1", "Visa status?", "Indian citizen", "human")
    assert store.saved_answer("k1") == "Indian citizen"


def test_open_creates_owner_only_files(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "apply-sathi.db"
    store = Store.open(db_path)
    store.close()
    assert stat.S_IMODE(db_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(db_path.parent.stat().st_mode) == 0o700


def test_record_score_keeps_eligibility_checks(store: Store) -> None:
    job_id = store.add_job(make_job())
    store.record_score(
        job_id,
        final_score=80,
        track="T",
        fits=["r"],
        mismatches=[],
        not_stated=[],
        verdict="",
        eligibility_checks=["Degree: B.Tech only", "⚠️ Bond: 24 months"],
    )
    assert store.get_job(job_id).eligibility_checks == ("Degree: B.Tech only", "⚠️ Bond: 24 months")


def test_record_score_without_checks_stores_none(store: Store) -> None:
    job_id = store.add_job(make_job())
    store.record_score(
        job_id, final_score=80, track="T", fits=["r"], mismatches=[], not_stated=[], verdict=""
    )
    assert store.get_job(job_id).eligibility_checks == ()


def test_open_adds_eligibility_checks_to_an_older_database_and_keeps_its_rows(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "apply-sathi.db"
    db_path.parent.mkdir(mode=0o700)
    old_schema = _SCHEMA.replace("    eligibility_checks TEXT NOT NULL DEFAULT '[]',\n", "")
    assert old_schema != _SCHEMA
    with closing(sqlite3.connect(db_path)) as old:
        old.executescript(old_schema)
        old.execute(
            "INSERT INTO jobs (portal, portal_job_id, url, title, company, location, "
            "experience_text, salary_text, employment_text, description, apply_type, status, "
            "verdict, discovered_at, updated_at) VALUES ('naukri', '101', "
            "'https://www.naukri.com/job-listings-backend-engineer-acme-101', "
            "'Backend Engineer', 'Acme Corp', 'Hyderabad', '5-10 Yrs', '', '', 'Build APIs.', "
            "'easy', 'scored', 'Kept verdict', '2026-12-01T10:00:00+00:00', "
            "'2026-12-01T10:00:00+00:00')"
        )
        old.commit()
    for _ in range(2):  # the second open finds the column already there
        store = Store.open(db_path)
        job = store.get_job(1)
        store.close()
        assert (job.title, job.verdict, job.status) == (
            "Backend Engineer",
            "Kept verdict",
            JobStatus.SCORED,
        )
        assert job.eligibility_checks == ()
