"""SQLite system of record: jobs and their states, answers, settings and daily counters."""

import json
import sqlite3
from collections.abc import Callable, Collection, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

# Job facts a posting can leave out; scoring reports them and the card lists them.
NotStatedFact = Literal["salary", "work_mode", "location", "experience_range"]


def utc_now() -> datetime:
    return datetime.now(UTC)


def _timestamp(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="seconds")


class JobStatus(StrEnum):
    DISCOVERED = "discovered"
    SCORED = "scored"
    SKIPPED_FILTERED = "skipped_filtered"
    SKIPPED_EXTERNAL = "skipped_external"
    SKIPPED_LOW_FIT = "skipped_low_fit"
    PENDING_APPROVAL = "pending_approval"
    SKIPPED_BY_USER = "skipped_by_user"
    EXPIRED = "expired"
    APPROVED = "approved"
    APPLYING = "applying"
    APPLIED = "applied"
    NEEDS_HUMAN = "needs_human"
    FAILED = "failed"


ALLOWED_TRANSITIONS: dict[JobStatus, frozenset[JobStatus]] = {
    JobStatus.DISCOVERED: frozenset(
        {
            JobStatus.SKIPPED_FILTERED,
            JobStatus.SKIPPED_EXTERNAL,
            JobStatus.SKIPPED_LOW_FIT,
            JobStatus.SCORED,
        }
    ),
    JobStatus.SCORED: frozenset(
        {JobStatus.SKIPPED_LOW_FIT, JobStatus.PENDING_APPROVAL, JobStatus.APPROVED}
    ),
    JobStatus.PENDING_APPROVAL: frozenset(
        {JobStatus.SKIPPED_BY_USER, JobStatus.EXPIRED, JobStatus.APPROVED}
    ),
    # FAILED from APPROVED only when the job has used up its apply attempts.
    JobStatus.APPROVED: frozenset({JobStatus.APPLYING, JobStatus.FAILED}),
    # Back to APPROVED only when the browser closed mid-apply: the job is retried after restart.
    JobStatus.APPLYING: frozenset(
        {JobStatus.APPLIED, JobStatus.NEEDS_HUMAN, JobStatus.FAILED, JobStatus.APPROVED}
    ),
    # Only through mark_applied_by_hand(): the owner applied to it themselves.
    JobStatus.NEEDS_HUMAN: frozenset({JobStatus.APPLIED}),
    # APPLIED as above; APPROVED only through requeue_failed(): the owner asked for a retry.
    JobStatus.FAILED: frozenset({JobStatus.APPLIED, JobStatus.APPROVED}),
}
# Jobs the owner can finish in the browser and then mark applied.
APPLIABLE_BY_HAND = frozenset({JobStatus.NEEDS_HUMAN, JobStatus.FAILED})


class Setting(StrEnum):
    TELEGRAM_CHAT_ID = "telegram_chat_id"
    TELEGRAM_USER_ID = "telegram_user_id"
    PAUSED_REASON = "paused_reason"
    CONSECUTIVE_FAILURES = "consecutive_failures"
    LAST_DIGEST_DAY = "last_digest_day"
    USAGE_LIMIT_ALERT_DAY = "usage_limit_alert_day"
    CHATGPT_FALLBACK_REASON = "chatgpt_fallback_reason"
    COUNTER_MESSAGE_ID = "counter_message_id"
    COUNTER_DAY = "counter_day"


_DEDICATED_METHODS: dict[JobStatus, str] = {
    JobStatus.SCORED: "record_score()",
    JobStatus.PENDING_APPROVAL: "mark_approval_sent()",
    JobStatus.APPLIED: "mark_applied(), mark_already_applied() or mark_applied_by_hand()",
}
# (from, to) edges only a dedicated method may take, though transition() reaches `to` otherwise.
_DEDICATED_EDGES = frozenset({(JobStatus.FAILED, JobStatus.APPROVED)})
ALREADY_APPLIED_REASON = "already applied on the portal"
APPLIED_BY_HAND_REASON = "applied by you"
REQUEUED_REASON = "retry requested by you"


class InvalidTransition(Exception):
    """A job was asked to move to a state its current state does not allow."""


class JobNotFound(Exception):
    """No job has the given id."""


@dataclass(frozen=True, slots=True)
class NewJob:
    portal: str
    portal_job_id: str
    url: str
    title: str
    company: str
    location: str
    experience_text: str
    salary_text: str
    employment_text: str
    description: str
    apply_type: str


@dataclass(frozen=True, slots=True)
class JobRecord:
    id: int
    portal: str
    portal_job_id: str
    url: str
    title: str
    company: str
    location: str
    experience_text: str
    salary_text: str
    employment_text: str
    description: str
    apply_type: str
    status: JobStatus
    status_reason: str
    first_pass_score: int | None
    final_score: int | None
    track: str | None
    fits: tuple[str, ...]
    mismatches: tuple[str, ...]
    not_stated: tuple[NotStatedFact, ...]
    verdict: str
    eligibility_checks: tuple[str, ...]
    telegram_message_id: int | None
    approval_sent_at: datetime | None
    apply_attempts: int


_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    portal TEXT NOT NULL,
    portal_job_id TEXT NOT NULL,
    url TEXT NOT NULL,
    title TEXT NOT NULL,
    company TEXT NOT NULL,
    location TEXT NOT NULL,
    experience_text TEXT NOT NULL,
    salary_text TEXT NOT NULL,
    employment_text TEXT NOT NULL,
    description TEXT NOT NULL,
    apply_type TEXT NOT NULL,
    status TEXT NOT NULL,
    status_reason TEXT NOT NULL DEFAULT '',
    first_pass_score INTEGER,
    final_score INTEGER,
    track TEXT,
    fits TEXT NOT NULL DEFAULT '[]',
    mismatches TEXT NOT NULL DEFAULT '[]',
    not_stated TEXT NOT NULL DEFAULT '[]',
    verdict TEXT NOT NULL DEFAULT '',
    eligibility_checks TEXT NOT NULL DEFAULT '[]',
    telegram_message_id INTEGER,
    approval_sent_at TEXT,
    apply_attempts INTEGER NOT NULL DEFAULT 0,
    discovered_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    applied_day TEXT,
    UNIQUE (portal, portal_job_id)
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs (status);
CREATE INDEX IF NOT EXISTS jobs_applied_day ON jobs (applied_day);
CREATE TABLE IF NOT EXISTS answers_log (
    id INTEGER PRIMARY KEY,
    job_id INTEGER NOT NULL REFERENCES jobs (id),
    question_text TEXT NOT NULL,
    source TEXT NOT NULL,
    answer_text TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS saved_answers (
    question_key TEXT PRIMARY KEY,
    question_text TEXT NOT NULL,
    answer TEXT NOT NULL,
    source TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS daily_counters (
    day TEXT NOT NULL,
    counter TEXT NOT NULL,
    count INTEGER NOT NULL,
    PRIMARY KEY (day, counter)
);
CREATE TABLE IF NOT EXISTS search_runs (
    day TEXT NOT NULL,
    slot TEXT NOT NULL,
    PRIMARY KEY (day, slot)
);
"""

# Columns added to `jobs` after the first release, as (name, SQL definition). Opening an older
# database adds the missing ones; existing rows keep their data and get the default.
_ADDED_JOB_COLUMNS: tuple[tuple[str, str], ...] = (
    ("eligibility_checks", "TEXT NOT NULL DEFAULT '[]'"),
)


class Store:
    def __init__(
        self, connection: sqlite3.Connection, clock: Callable[[], datetime] = utc_now
    ) -> None:
        self._db = connection
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)
        self._add_missing_job_columns()
        self._clock = clock

    def _add_missing_job_columns(self) -> None:
        present = {row["name"] for row in self._db.execute("PRAGMA table_info(jobs)")}
        for name, definition in _ADDED_JOB_COLUMNS:
            if name not in present:
                self._db.execute(f"ALTER TABLE jobs ADD COLUMN {name} {definition}")

    @classmethod
    def open(cls, path: Path) -> Store:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        path.parent.chmod(0o700)
        path.touch(mode=0o600, exist_ok=True)
        path.chmod(0o600)
        return cls(sqlite3.connect(path, autocommit=True))

    @classmethod
    def in_memory(cls, clock: Callable[[], datetime] = utc_now) -> Store:
        return cls(sqlite3.connect(":memory:", autocommit=True), clock)

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield self._db
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")

    def _now(self) -> str:
        return _timestamp(self._clock())

    # ---- jobs -------------------------------------------------------------------------------

    def has_job(self, portal: str, portal_job_id: str) -> bool:
        row = self._db.execute(
            "SELECT 1 FROM jobs WHERE portal = ? AND portal_job_id = ?", (portal, portal_job_id)
        ).fetchone()
        return row is not None

    def add_job(
        self, job: NewJob, status: JobStatus = JobStatus.DISCOVERED, reason: str = ""
    ) -> int:
        now = self._now()
        cursor = self._db.execute(
            """INSERT INTO jobs (portal, portal_job_id, url, title, company, location,
                   experience_text, salary_text, employment_text, description, apply_type,
                   status, status_reason, discovered_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                job.portal,
                job.portal_job_id,
                job.url,
                job.title,
                job.company,
                job.location,
                job.experience_text,
                job.salary_text,
                job.employment_text,
                job.description,
                job.apply_type,
                status.value,
                reason,
                now,
                now,
            ),
        )
        return int(cursor.lastrowid or 0)

    def get_job(self, job_id: int) -> JobRecord:
        row = self._db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise JobNotFound(f"job {job_id} does not exist")
        return _to_record(row)

    def jobs_with_status(self, status: JobStatus, portal: str | None = None) -> list[JobRecord]:
        if portal is None:
            rows = self._db.execute(
                "SELECT * FROM jobs WHERE status = ? ORDER BY id", (status.value,)
            )
        else:
            rows = self._db.execute(
                "SELECT * FROM jobs WHERE status = ? AND portal = ? ORDER BY id",
                (status.value, portal),
            )
        return [_to_record(row) for row in rows]

    def jobs_updated_since(self, since: datetime, statuses: Iterable[JobStatus]) -> list[JobRecord]:
        values = [status.value for status in statuses]
        placeholders = ", ".join("?" for _ in values)
        rows = self._db.execute(
            f"SELECT * FROM jobs WHERE updated_at >= ? AND status IN ({placeholders}) "  # noqa: S608 - placeholders only
            "ORDER BY id",
            (_timestamp(since), *values),
        )
        return [_to_record(row) for row in rows]

    def transition(self, job_id: int, new_status: JobStatus, reason: str = "") -> None:
        dedicated_method = _DEDICATED_METHODS.get(new_status)
        if dedicated_method is not None:
            raise InvalidTransition(
                f"job {job_id}: {new_status} must be reached with {dedicated_method}"
            )
        generic_sources = frozenset(JobStatus) - {
            source for source, target in _DEDICATED_EDGES if target is new_status
        }
        with self._transaction() as db:
            self._move(db, job_id, new_status, reason, from_statuses=generic_sources)

    def _move(
        self,
        db: sqlite3.Connection,
        job_id: int,
        new_status: JobStatus,
        reason: str,
        *,
        from_statuses: Collection[JobStatus] | None = None,
    ) -> None:
        """Move the job along an allowed edge, only from `from_statuses` when given."""
        row = db.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise JobNotFound(f"job {job_id} does not exist")
        current = JobStatus(row["status"])
        allowed = new_status in ALLOWED_TRANSITIONS.get(current, frozenset())
        if not allowed or not (from_statuses is None or current in from_statuses):
            raise InvalidTransition(f"job {job_id}: {current} -> {new_status} is not allowed")
        started_apply = int(new_status is JobStatus.APPLYING)
        db.execute(
            "UPDATE jobs SET status = ?, status_reason = ?, updated_at = ?, "
            "apply_attempts = apply_attempts + ? WHERE id = ?",
            (new_status.value, reason, self._now(), started_apply, job_id),
        )

    def record_first_pass(self, job_id: int, score: int) -> None:
        self._db.execute(
            "UPDATE jobs SET first_pass_score = ?, updated_at = ? WHERE id = ?",
            (score, self._now(), job_id),
        )

    def record_score(
        self,
        job_id: int,
        *,
        final_score: int,
        track: str,
        fits: Iterable[str],
        mismatches: Iterable[str],
        not_stated: Iterable[NotStatedFact],
        verdict: str,
        eligibility_checks: Iterable[str] = (),
    ) -> None:
        with self._transaction() as db:
            self._move(db, job_id, JobStatus.SCORED, "")
            db.execute(
                "UPDATE jobs SET final_score = ?, track = ?, fits = ?, mismatches = ?, "
                "not_stated = ?, verdict = ?, eligibility_checks = ? WHERE id = ?",
                (
                    final_score,
                    track,
                    json.dumps(list(fits)),
                    json.dumps(list(mismatches)),
                    json.dumps(list(not_stated)),
                    verdict,
                    json.dumps(list(eligibility_checks)),
                    job_id,
                ),
            )

    def mark_approval_sent(self, job_id: int, message_id: int) -> None:
        with self._transaction() as db:
            self._move(db, job_id, JobStatus.PENDING_APPROVAL, "")
            db.execute(
                "UPDATE jobs SET telegram_message_id = ?, approval_sent_at = ? WHERE id = ?",
                (message_id, self._now(), job_id),
            )

    def mark_applied(self, job_id: int, day: date) -> None:
        """We submitted this application on `day`; it counts toward that day's apply caps."""
        with self._transaction() as db:
            self._move(db, job_id, JobStatus.APPLIED, "", from_statuses=(JobStatus.APPLYING,))
            db.execute("UPDATE jobs SET applied_day = ? WHERE id = ?", (day.isoformat(), job_id))

    def mark_already_applied(self, job_id: int) -> None:
        """The portal already had an application; nothing was submitted, so no cap is used."""
        with self._transaction() as db:
            self._move(
                db,
                job_id,
                JobStatus.APPLIED,
                ALREADY_APPLIED_REASON,
                from_statuses=(JobStatus.APPLYING,),
            )

    def mark_applied_by_hand(self, job_id: int, day: date) -> None:
        """The owner applied to a job that needed them or failed, on `day`; it counts toward caps.

        The failure streak is left as it is: it counts what the bot did, not what the owner did.
        """
        with self._transaction() as db:
            self._move(
                db,
                job_id,
                JobStatus.APPLIED,
                APPLIED_BY_HAND_REASON,
                from_statuses=APPLIABLE_BY_HAND,
            )
            db.execute("UPDATE jobs SET applied_day = ? WHERE id = ?", (day.isoformat(), job_id))

    def requeue_failed(self, job_id: int) -> None:
        """The owner asked for another try at a failed job: approved again, with fresh attempts.

        The failure streak is left as it is: it counts what the bot did, not what the owner did.
        """
        with self._transaction() as db:
            self._move(
                db,
                job_id,
                JobStatus.APPROVED,
                REQUEUED_REASON,
                from_statuses=(JobStatus.FAILED,),
            )
            db.execute("UPDATE jobs SET apply_attempts = 0 WHERE id = ?", (job_id,))

    def applied_count(self, day: date, portal: str | None = None) -> int:
        query = "SELECT COUNT(*) FROM jobs WHERE status = ? AND applied_day = ?"
        params: list[object] = [JobStatus.APPLIED.value, day.isoformat()]
        if portal is not None:
            query += " AND portal = ?"
            params.append(portal)
        return int(self._db.execute(query, params).fetchone()[0])

    def expire_stale_approvals(self, older_than: datetime) -> list[JobRecord]:
        with self._transaction() as db:
            rows = db.execute(
                "SELECT id FROM jobs WHERE status = ? AND approval_sent_at < ? ORDER BY id",
                (JobStatus.PENDING_APPROVAL.value, _timestamp(older_than)),
            ).fetchall()
            for row in rows:
                self._move(db, row["id"], JobStatus.EXPIRED, "no reply before approval expiry")
            return [self.get_job(row["id"]) for row in rows]

    def recover_interrupted(self) -> list[JobRecord]:
        with self._transaction() as db:
            rows = db.execute(
                "SELECT id FROM jobs WHERE status = ? ORDER BY id",
                (JobStatus.APPLYING.value,),
            ).fetchall()
            for row in rows:
                self._move(
                    db,
                    row["id"],
                    JobStatus.NEEDS_HUMAN,
                    "interrupted while applying; check the portal",
                )
            return [self.get_job(row["id"]) for row in rows]

    def status_counts_since(self, since: datetime) -> dict[JobStatus, int]:
        rows = self._db.execute(
            "SELECT status, COUNT(*) AS n FROM jobs WHERE updated_at >= ? GROUP BY status",
            (_timestamp(since),),
        )
        return {JobStatus(row["status"]): int(row["n"]) for row in rows}

    # ---- answers ----------------------------------------------------------------------------

    def log_answer(self, job_id: int, question_text: str, source: str, answer_text: str) -> None:
        self._db.execute(
            "INSERT INTO answers_log (job_id, question_text, source, answer_text, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (job_id, question_text, source, answer_text, self._now()),
        )

    def saved_answer(self, key: str) -> str | None:
        row = self._db.execute(
            "SELECT answer FROM saved_answers WHERE question_key = ?", (key,)
        ).fetchone()
        return None if row is None else str(row["answer"])

    def save_answer(self, key: str, question_text: str, answer: str, source: str) -> None:
        self._db.execute(
            """INSERT INTO saved_answers (question_key, question_text, answer, source, updated_at)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT (question_key) DO UPDATE SET
                   question_text = excluded.question_text, answer = excluded.answer,
                   source = excluded.source, updated_at = excluded.updated_at""",
            (key, question_text, answer, source, self._now()),
        )

    # ---- settings and counters --------------------------------------------------------------

    def get_setting(self, name: Setting) -> str | None:
        row = self._db.execute("SELECT value FROM settings WHERE key = ?", (name.value,)).fetchone()
        return None if row is None else str(row["value"])

    def set_setting(self, name: Setting, value: str) -> None:
        self._db.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?) "
            "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            (name.value, value),
        )

    def delete_setting(self, name: Setting) -> None:
        self._db.execute("DELETE FROM settings WHERE key = ?", (name.value,))

    def try_consume_daily(self, day: date, counter: str, limit: int) -> bool:
        with self._transaction() as db:
            row = db.execute(
                "SELECT count FROM daily_counters WHERE day = ? AND counter = ?",
                (day.isoformat(), counter),
            ).fetchone()
            used = 0 if row is None else int(row["count"])
            if used >= limit:
                return False
            db.execute(
                "INSERT INTO daily_counters (day, counter, count) VALUES (?, ?, 1) "
                "ON CONFLICT (day, counter) DO UPDATE SET count = count + 1",
                (day.isoformat(), counter),
            )
            return True

    def search_ran(self, day: date, slot: str) -> bool:
        row = self._db.execute(
            "SELECT 1 FROM search_runs WHERE day = ? AND slot = ?", (day.isoformat(), slot)
        ).fetchone()
        return row is not None

    def mark_search_ran(self, day: date, slot: str) -> None:
        self._db.execute(
            "INSERT OR IGNORE INTO search_runs (day, slot) VALUES (?, ?)",
            (day.isoformat(), slot),
        )


def _to_record(row: sqlite3.Row) -> JobRecord:
    sent_at = row["approval_sent_at"]
    return JobRecord(
        id=int(row["id"]),
        portal=row["portal"],
        portal_job_id=row["portal_job_id"],
        url=row["url"],
        title=row["title"],
        company=row["company"],
        location=row["location"],
        experience_text=row["experience_text"],
        salary_text=row["salary_text"],
        employment_text=row["employment_text"],
        description=row["description"],
        apply_type=row["apply_type"],
        status=JobStatus(row["status"]),
        status_reason=row["status_reason"],
        first_pass_score=row["first_pass_score"],
        final_score=row["final_score"],
        track=row["track"],
        fits=tuple(json.loads(row["fits"])),
        mismatches=tuple(json.loads(row["mismatches"])),
        not_stated=tuple(json.loads(row["not_stated"])),
        verdict=row["verdict"],
        eligibility_checks=tuple(json.loads(row["eligibility_checks"])),
        telegram_message_id=row["telegram_message_id"],
        approval_sent_at=None if sent_at is None else datetime.fromisoformat(sent_at),
        apply_attempts=int(row["apply_attempts"]),
    )
