"""Test doubles shared across test modules. Fake data only."""

import asyncio
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from apply_sathi.claude.backend import ClaudeRequest, ClaudeResult
from apply_sathi.config import AppConfig
from apply_sathi.runtime import open_store
from apply_sathi.store import JobRecord, JobStatus, NewJob, Setting
from apply_sathi.telegram_bot import Button, TelegramUnavailable

TELEGRAM_TOKEN = "123456:" + "a" * 35


def link_telegram(config: AppConfig) -> None:
    """Mark Telegram as linked in the profile's database, as `telegram link` would."""
    store = open_store(config)
    store.set_setting(Setting.TELEGRAM_CHAT_ID, "42")
    store.set_setting(Setting.TELEGRAM_USER_ID, "42")
    store.close()


class ScriptedBackend:
    """A ClaudeBackend that replays queued outcomes (pydantic objects, dicts or exceptions)."""

    name = "scripted"

    def __init__(self, *outcomes: object) -> None:
        self.outcomes: deque[object] = deque(outcomes)
        self.requests: list[ClaudeRequest[Any]] = []
        self.preflights = 0
        self.closed = False

    def queue(self, *outcomes: object) -> None:
        self.outcomes.extend(outcomes)

    async def preflight(self) -> None:
        self.preflights += 1

    async def complete[R: BaseModel](self, request: ClaudeRequest[R]) -> ClaudeResult[R]:
        self.requests.append(request)
        outcome = self.outcomes.popleft()
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, dict):
            outcome = request.response_model.model_validate(outcome)
        assert isinstance(outcome, request.response_model)
        return ClaudeResult(output=outcome)

    async def close(self) -> None:
        self.closed = True


def job_record(**overrides: object) -> JobRecord:
    values: dict[str, object] = {
        "id": 1,
        "portal": "naukri",
        "portal_job_id": "101",
        "url": "https://www.naukri.com/job-listings-senior-backend-engineer-acme-101",
        "title": "Senior Backend Engineer",
        "company": "Acme Corp",
        "location": "Hyderabad",
        "experience_text": "5-10 Yrs",
        "salary_text": "Not disclosed",
        "employment_text": "Full Time, Permanent",
        "description": "Build Python APIs for payments.",
        "apply_type": "easy",
        "status": JobStatus.DISCOVERED,
        "status_reason": "",
        "first_pass_score": None,
        "final_score": None,
        "track": None,
        "fits": (),
        "mismatches": (),
        "not_stated": (),
        "verdict": "",
        "eligibility_checks": (),
        "telegram_message_id": None,
        "approval_sent_at": None,
        "apply_attempts": 0,
    }
    values.update(overrides)
    return JobRecord(**values)  # type: ignore[arg-type]


def new_job(**overrides: object) -> NewJob:
    values: dict[str, object] = {
        "portal": "naukri",
        "portal_job_id": "101",
        "url": "https://www.naukri.com/job-listings-senior-backend-engineer-acme-101",
        "title": "Senior Backend Engineer",
        "company": "Acme Corp",
        "location": "Hyderabad",
        "experience_text": "5-10 Yrs",
        "salary_text": "Not disclosed",
        "employment_text": "Full Time, Permanent",
        "description": "Build Python APIs for payments.",
        "apply_type": "easy",
    }
    values.update(overrides)
    return NewJob(**values)  # type: ignore[arg-type]


@dataclass
class SentMessage:
    message_id: int
    text: str
    rows: list[list[Button]]
    reply_to: int | None
    silent: bool
    html: bool


@dataclass
class EditedMessage:
    message_id: int
    text: str
    rows: list[list[Button]]
    html: bool


class FakeSender:
    """A MessageSender that records messages instead of calling Telegram."""

    def __init__(self) -> None:
        self.sent: list[SentMessage] = []
        self.edits: list[EditedMessage] = []
        self.pins: list[int] = []
        self.fail = False
        self.fail_edits = False
        self.fail_pins = False
        self.first_message_sent = asyncio.Event()
        self.question_sent = asyncio.Event()

    async def send(
        self,
        text: str,
        rows: Sequence[Sequence[Button]] = (),
        *,
        reply_to: int | None = None,
        silent: bool = False,
        html: bool = False,
    ) -> int:
        if self.fail:
            raise TelegramUnavailable("telegram is down")
        message_id = len(self.sent) + 1
        self.sent.append(
            SentMessage(message_id, text, [list(row) for row in rows], reply_to, silent, html)
        )
        self.first_message_sent.set()
        if text.startswith("❓"):
            self.question_sent.set()
        return message_id

    async def edit(
        self,
        message_id: int,
        text: str,
        rows: Sequence[Sequence[Button]] = (),
        *,
        html: bool = False,
    ) -> None:
        if self.fail or self.fail_edits:
            raise TelegramUnavailable("telegram is down")
        self.edits.append(EditedMessage(message_id, text, [list(row) for row in rows], html))

    async def pin(self, message_id: int) -> None:
        if self.fail or self.fail_pins:
            raise TelegramUnavailable("telegram is down")
        self.pins.append(message_id)
