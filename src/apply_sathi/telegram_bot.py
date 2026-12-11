"""Telegram: approval requests, questions while applying, alerts and the daily digest."""

import asyncio
import logging
import math
import secrets
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta, tzinfo
from html import escape
from typing import Protocol

from telegram import (
    Bot,
    BotCommand,
    BotCommandScopeChat,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    LinkPreviewOptions,
    ReplyParameters,
    Update,
)
from telegram.constants import ChatType, ParseMode
from telegram.error import BadRequest, TelegramError
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from apply_sathi.answering import SENSITIVE_FACT_KEYS, ResolvedAnswer, choices_problem, match_reply
from apply_sathi.portals.base import Question, QuestionKind, decode_choices, encode_choices
from apply_sathi.scheduler import start_of_day
from apply_sathi.scoring import MAX_NOTE_ITEM_CHARS, MAX_VERDICT_CHARS
from apply_sathi.store import (
    APPLIABLE_BY_HAND,
    JobNotFound,
    JobRecord,
    JobStatus,
    Setting,
    Store,
    utc_now,
)

logger = logging.getLogger(__name__)

MAX_FIELD_CHARS = 120
MAX_SHORT_FIELD_CHARS = 60
MAX_NOTE_CHARS = 200
MAX_QUESTION_CHARS = 500
MAX_MESSAGE_CHARS = 3500
MAX_CARD_CHARS = 4096
JOB_TITLE_LABEL = "💼 Job: "
MAX_TOAST_CHARS = 190
MAX_OPTION_BUTTONS = 20
MAX_BUTTON_LABEL_CHARS = 60
# A multi_choice option button shows whether it is ticked; Done sends the ticked options.
TICKED = "☑"
UNTICKED = "☐"
DONE_LABEL = "✅ Done"
DIGEST_LIST_LIMIT = 10
NOT_MODIFIED = "message is not modified"
NOT_WAITING_REPLY = "I'm not waiting for an answer right now."
# At startup, cards of jobs that went to needs_human or failed within this many days are
# re-rendered.
UNFINISHED_CARD_REFRESH_DAYS = 2
# The cancel message for an ask() whose question the owner answered in the browser instead.
ANSWERED_IN_BROWSER = "answered in the browser"
TYPED_ANSWERS_ONLY_REPLY = "I only take typed answers or button taps here."
_NO_PREVIEW = LinkPreviewOptions(is_disabled=True)

STATUS_LABELS: dict[JobStatus, str] = {
    JobStatus.DISCOVERED: "found",
    JobStatus.SCORED: "scored, card not sent yet",
    JobStatus.SKIPPED_FILTERED: "filtered out by your rules",
    JobStatus.SKIPPED_EXTERNAL: "apply on company site",
    JobStatus.SKIPPED_LOW_FIT: "weak fit",
    JobStatus.PENDING_APPROVAL: "waiting for you",
    JobStatus.SKIPPED_BY_USER: "skipped by you",
    JobStatus.EXPIRED: "no reply in time",
    JobStatus.APPROVED: "queued",
    JobStatus.APPLYING: "applying now",
    JobStatus.APPLIED: "applied",
    JobStatus.NEEDS_HUMAN: "needs you",
    JobStatus.FAILED: "failed",
}
_STATUS_EMOJI: dict[JobStatus, str] = {
    JobStatus.PENDING_APPROVAL: "🟡",
    JobStatus.APPROVED: "👍",
    JobStatus.APPLYING: "⏳",
    JobStatus.APPLIED: "✅",
    JobStatus.NEEDS_HUMAN: "🙋",
    JobStatus.FAILED: "❌",
    JobStatus.SKIPPED_BY_USER: "⏭",
    JobStatus.EXPIRED: "⌛",
}
_PRACTICE_RUN_NOUNS: dict[JobStatus, tuple[str, str]] = {
    JobStatus.SCORED: ("strong match", "strong matches"),
    JobStatus.SKIPPED_LOW_FIT: ("weak fit", "weak fits"),
}
_PRACTICE_RUN_LEAD = (
    JobStatus.SCORED,
    JobStatus.SKIPPED_LOW_FIT,
    JobStatus.SKIPPED_FILTERED,
    JobStatus.SKIPPED_EXTERNAL,
)
_PRACTICE_RUN_ORDER = (*_PRACTICE_RUN_LEAD, *(s for s in JobStatus if s not in _PRACTICE_RUN_LEAD))
RESUME_COMMAND = "<code>uv run apply-sathi resume</code>"
TODAY_STATUSES = (
    JobStatus.PENDING_APPROVAL,
    JobStatus.APPROVED,
    JobStatus.APPLYING,
    JobStatus.APPLIED,
    JobStatus.NEEDS_HUMAN,
    JobStatus.FAILED,
)
BOT_COMMANDS = (
    BotCommand("pending", "Jobs waiting for your OK"),
    BotCommand("today", "Today's jobs and how they are going"),
    BotCommand("status", "How things are going right now"),
)


class TelegramUnavailable(Exception):
    """Telegram could not be reached or rejected the request."""


@dataclass(frozen=True, slots=True)
class Button:
    """A callback button (data) or a link button (url); style is success, danger or primary."""

    label: str
    data: str | None = None
    url: str | None = None
    style: str | None = None


class MessageSender(Protocol):
    async def send(
        self,
        text: str,
        rows: Sequence[Sequence[Button]] = (),
        *,
        reply_to: int | None = None,
        silent: bool = False,
        html: bool = False,
    ) -> int: ...

    async def edit(
        self,
        message_id: int,
        text: str,
        rows: Sequence[Sequence[Button]] = (),
        *,
        html: bool = False,
    ) -> None: ...

    async def pin(self, message_id: int) -> None: ...


def _keyboard(rows: Sequence[Sequence[Button]]) -> InlineKeyboardMarkup | None:
    if not rows:
        return None
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(b.label, url=b.url, callback_data=b.data, style=b.style)
                for b in row
            ]
            for row in rows
        ]
    )


class PtbSender:
    """Sends messages to the one linked chat."""

    def __init__(self, bot: Bot, chat_id: int) -> None:
        self._bot = bot
        self._chat_id = chat_id

    async def send(
        self,
        text: str,
        rows: Sequence[Sequence[Button]] = (),
        *,
        reply_to: int | None = None,
        silent: bool = False,
        html: bool = False,
    ) -> int:
        reply = None
        if reply_to is not None:
            reply = ReplyParameters(message_id=reply_to, allow_sending_without_reply=True)
        try:
            message = await self._bot.send_message(
                chat_id=self._chat_id,
                text=text,
                parse_mode=ParseMode.HTML if html else None,
                reply_markup=_keyboard(rows),
                reply_parameters=reply,
                disable_notification=silent,
                link_preview_options=_NO_PREVIEW,
            )
        except TelegramError as exc:
            raise TelegramUnavailable(str(exc)) from exc
        return message.message_id

    async def edit(
        self,
        message_id: int,
        text: str,
        rows: Sequence[Sequence[Button]] = (),
        *,
        html: bool = False,
    ) -> None:
        """Editing without rows also removes the buttons. An unchanged message is not an error."""
        try:
            await self._bot.edit_message_text(
                text=text,
                chat_id=self._chat_id,
                message_id=message_id,
                parse_mode=ParseMode.HTML if html else None,
                reply_markup=_keyboard(rows),
                link_preview_options=_NO_PREVIEW,
            )
        except BadRequest as exc:
            if NOT_MODIFIED in str(exc).lower():
                return
            raise TelegramUnavailable(str(exc)) from exc
        except TelegramError as exc:
            raise TelegramUnavailable(str(exc)) from exc

    async def pin(self, message_id: int) -> None:
        try:
            await self._bot.pin_chat_message(
                chat_id=self._chat_id, message_id=message_id, disable_notification=True
            )
        except TelegramError as exc:
            raise TelegramUnavailable(str(exc)) from exc


async def register_bot_commands(bot: Bot, chat_id: int) -> None:
    """Show the owner-only commands in the linked chat's command menu."""
    await bot.set_my_commands(BOT_COMMANDS, scope=BotCommandScopeChat(chat_id))


def _clip(text: str, limit: int = MAX_FIELD_CHARS) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _status_label(status: JobStatus) -> str:
    return STATUS_LABELS[status]


def _html_field(text: str, limit: int = MAX_SHORT_FIELD_CHARS) -> str:
    """Clip first, then escape, so the escaping can never be cut in half."""
    return escape(_clip(text, limit), quote=False)


def _plain_failure(reason: str, portal_name: str) -> str:
    """Plain words for a stored "ExceptionClass: message" failure. The raw text stays in the DB."""
    kind = reason.partition(":")[0]
    if kind == "PageLayoutChanged":
        return f"the {portal_name} page looked different than expected"
    if "timeout" in reason.lower() or "net::" in reason:
        return f"{portal_name} took too long to respond"
    return "something unexpected went wrong"


def _card_header(job: JobRecord, *, dry_run: bool, updated_at: datetime) -> str:
    if dry_run:
        return "🧪 Practice run — preview only, nothing will be applied"
    emoji = _STATUS_EMOJI.get(job.status, "•")
    label = _status_label(job.status).capitalize()
    match job.status:
        case JobStatus.APPLIED:
            detail = f" at {updated_at:%H:%M}"
        case JobStatus.APPROVED:
            detail = " — I'll apply within your active hours"
        case JobStatus.NEEDS_HUMAN if job.status_reason:
            detail = f" — {_html_field(job.status_reason, MAX_FIELD_CHARS)}"
        case JobStatus.FAILED if job.status_reason:
            detail = f" — {_plain_failure(job.status_reason, job.portal.capitalize())}"
        case _:
            detail = ""
    return f"{emoji} {label}{detail}"


def _fit_band(score: int) -> str:
    if score >= 80:
        return "Strong match"
    if score >= 70:
        return "Good match"
    if score >= 50:
        return "Partial match"
    return "Weak match"


def _fit_line(score: int | None) -> str:
    if score is None:
        return "<b>⭐ Not scored yet</b>"
    return f"<b>⭐ {_fit_band(score)} · {score}/100</b>"


def _notes_quote(check: list[str], fits: list[str]) -> str:
    lines = [
        *(["<b>Check</b>", *check] if check else []),
        *(["<b>Fits</b>", *fits] if fits else []),
    ]
    if not lines:
        return ""
    return "<blockquote expandable>" + "\n".join(lines) + "</blockquote>"


def _notes_block(job: JobRecord, room: int) -> str:
    """Check, then Fits, in one collapsed quote, trimmed to fit `room`: Fits items go first."""
    check = [f"• {_html_field(item, MAX_NOTE_ITEM_CHARS)}" for item in job.mismatches]
    if job.not_stated:
        facts = ", ".join(fact.replace("_", " ") for fact in job.not_stated)
        check.append(f"• Not stated: {_html_field(facts, MAX_NOTE_ITEM_CHARS)}")
    fits = [f"• {_html_field(item, MAX_NOTE_ITEM_CHARS)}" for item in job.fits]
    while (quote := _notes_quote(check, fits)) and len(quote) > room:
        (fits or check).pop()
    return quote


def format_job_card(job: JobRecord, *, dry_run: bool, updated_at: datetime) -> str:
    """The one message that follows a job from approval request to its final status."""
    lines = [
        f"<b>{_card_header(job, dry_run=dry_run, updated_at=updated_at)}</b>",
        f"<b>{JOB_TITLE_LABEL}{_html_field(job.title, MAX_FIELD_CHARS)}</b>",
        _fit_line(job.final_score),
    ]
    if job.verdict:
        lines.append(_html_field(job.verdict, MAX_VERDICT_CHARS))
    lines += [
        f"{_html_field(job.company)} · {_html_field(job.location)}",
        f"Experience: {_html_field(job.experience_text) or '-'}"
        f" · Salary: {_html_field(job.salary_text) or '-'}"
        f" · Track: {_html_field(job.track or 'none')}",
    ]
    footer = f"Updated {updated_at:%H:%M}"
    for check in job.eligibility_checks:
        line = f"Check: {_html_field(check, MAX_FIELD_CHARS)}"
        if len("\n".join([*lines, line, footer])) > MAX_CARD_CHARS:
            break  # the rest would push the card past Telegram's limit
        lines.append(line)
    room = MAX_CARD_CHARS - len("\n".join([*lines, footer])) - 2
    if notes := _notes_block(job, room):
        lines.append(notes)
    return "\n".join([*lines, footer])


def job_card_buttons(job: JobRecord, *, dry_run: bool) -> list[list[Button]]:
    rows: list[list[Button]] = []
    if not dry_run and job.status is JobStatus.PENDING_APPROVAL:
        rows.append(
            [
                Button("Approve", f"approve:{job.id}", style="success"),
                Button("Skip", f"skip:{job.id}", style="danger"),
            ]
        )
    if not dry_run and job.status in APPLIABLE_BY_HAND:
        row = [Button("✅ I applied it", f"applied:{job.id}", style="success")]
        if job.status is JobStatus.FAILED:
            row.append(Button("🔁 Retry", f"retry:{job.id}"))
        rows.append(row)
    rows.append([Button(f"Open on {job.portal.capitalize()}", url=job.url)])
    return rows


def _shown_answer(question: Question, answer: str) -> str:
    """An answer as the owner reads it: a multi_choice answer's picks separated by commas."""
    if question.kind is QuestionKind.MULTI_CHOICE:
        return ", ".join(decode_choices(answer))
    return answer


def _describe_suggestion(question: Question, suggestion: ResolvedAnswer) -> str:
    """The suggestion exactly as it would be sent, so the owner approves what they have read.

    Its length is bounded by Claude's output limit (ANSWER_OUTPUT_TOKENS) for an ordinary
    answer, and by the fixed COVER_LETTER_MAX_CHARS for the cover letter. An employer's own
    maxlength is not capped, so it bounds nothing here.
    """
    keys = ", ".join(key.replace("_", " ") for key in suggestion.fact_keys)
    if SENSITIVE_FACT_KEYS.intersection(suggestion.fact_keys):
        return f"a value from your profile ({keys})"
    return f"{_shown_answer(question, suggestion.text)} (from your profile: {keys})"


def _has_option_buttons(question: Question) -> bool:
    return 0 < len(question.options) <= MAX_OPTION_BUTTONS


def _option_rows(
    token: str, question: Question, ticked: Collection[int] = ()
) -> list[list[Button]]:
    """One button per option. Too many options for a keyboard: the user types the reply.

    A multi_choice option button toggles its tick (the `ticked` indexes) and Done sends them.
    """
    if not _has_option_buttons(question):
        return []
    multi_choice = question.kind is QuestionKind.MULTI_CHOICE
    rows = []
    for index, option in enumerate(question.options):
        label = _clip(option, MAX_BUTTON_LABEL_CHARS) or f"Option {index + 1}"
        if multi_choice:
            label = f"{TICKED if index in ticked else UNTICKED} {label}"
        rows.append([Button(label, f"opt:{token}:{index}")])
    if multi_choice:
        rows.append([Button(DONE_LABEL, f"done:{token}")])
    return rows


def _how_to_answer(question: Question) -> str:
    buttons = _has_option_buttons(question)
    if question.kind is QuestionKind.MULTI_CHOICE:
        if buttons:
            return f"Tick every option that applies, then tap {DONE_LABEL}."
        return "Type every option that applies, separated by commas."
    return "Tap an option below." if buttons else "Just type your answer here."


def format_question_message(
    job: JobRecord,
    question: Question,
    suggestion: ResolvedAnswer | None,
    timeout_seconds: float,
) -> str:
    lines = [
        f"❓ I have a question while applying to {_clip(job.title)} at {_clip(job.company)}",
        "",
        _clip(question.text, MAX_QUESTION_CHARS),
        "",
        _how_to_answer(question),
    ]
    if suggestion is not None:
        lines += [
            f"I suggest: {_describe_suggestion(question, suggestion)}",
            "Tap 'Use suggested' to go with it.",
        ]
    minutes = max(1, round(timeout_seconds / 60))
    lines.append(f"I'll wait {minutes} min. After that I'll leave this job for you.")
    return "\n".join(lines)


def format_status_counts(counts: Mapping[JobStatus, int]) -> str:
    if not counts:
        return "No job activity yet."
    return ", ".join(f"{n} {_status_label(status)}" for status, n in sorted(counts.items()))


def format_practice_run_summary(counts: Mapping[JobStatus, int]) -> str:
    """One sentence on what a practice run found. Strong matches (cards sent) are always listed."""
    total = sum(counts.values())
    if total == 0:
        return "🧪 Practice run finished. No new jobs since the last check. Nothing was applied."
    groups = []
    for status in _PRACTICE_RUN_ORDER:
        n = counts.get(status, 0)
        if n == 0 and status is not JobStatus.SCORED:
            continue
        singular, plural = _PRACTICE_RUN_NOUNS.get(status, (_status_label(status),) * 2)
        groups.append(f"{n} {singular if n == 1 else plural}")
    noun = "job" if total == 1 else "jobs"
    return (
        f"🧪 Practice run finished. I checked {total} new {noun}: {', '.join(groups)}. "
        "Nothing was applied."
    )


def _status_line(job: JobRecord) -> str:
    emoji = _STATUS_EMOJI.get(job.status, "•")
    return (
        f"{emoji} {_html_field(job.title, 80)} at {_html_field(job.company)}"
        f" — {_status_label(job.status)}"
    )


def _link_line(job: JobRecord) -> str:
    return (
        f"- {_html_field(job.title, 80)} at {_html_field(job.company)}: "
        f"{escape(job.url, quote=False)}"
    )


def _limited_lines(jobs: Sequence[JobRecord], render: Callable[[JobRecord], str]) -> list[str]:
    lines = [render(job) for job in jobs[:DIGEST_LIST_LIMIT]]
    if len(jobs) > DIGEST_LIST_LIMIT:
        lines.append(
            f"... and {len(jobs) - DIGEST_LIST_LIMIT} more "
            "(see <code>uv run apply-sathi status</code>)"
        )
    return lines


def _job_lines(
    heading: str, jobs: Sequence[JobRecord], render: Callable[[JobRecord], str]
) -> list[str]:
    return ["", heading, *_limited_lines(jobs, render)] if jobs else []


def _within_limit(lines: Sequence[str]) -> str:
    """Join whole lines only, so a cut can never split an HTML entity."""
    kept: list[str] = []
    used = 0
    for line in lines:
        used += len(line) + 1
        if used > MAX_MESSAGE_CHARS:
            break
        kept.append(line)
    return "\n".join(kept)


def format_job_list(jobs: Sequence[JobRecord], empty: str) -> str:
    return _within_limit(_limited_lines(jobs, _status_line)) if jobs else empty


def format_digest(
    day: date,
    counts: Mapping[JobStatus, int],
    touched: Sequence[JobRecord],
    external: Sequence[JobRecord],
    needs_human: Sequence[JobRecord],
    paused_reason: str | None,
) -> str:
    lines = [f"📋 Your daily summary for {day.isoformat()}", format_status_counts(counts)]
    if paused_reason:
        lines += ["", f"⏸ I'm paused because {_html_field(paused_reason, MAX_NOTE_CHARS)}."]
    lines += _job_lines("Today's jobs:", touched, _status_line)
    lines += _job_lines("Apply on the company site yourself:", external, _link_line)
    lines += _job_lines("These need you:", needs_human, _link_line)
    return _within_limit(lines)


def format_counter(
    day: date, *, applied: int, pending: int, queued: int, needs_you: int, failed: int
) -> str:
    return (
        f"📊 Today {day.day} {day:%b} — ✅ {applied} applied · 🟡 {pending} waiting for you · "
        f"👍 {queued} queued · 🙋 {needs_you} need you · ❌ {failed} failed"
    )


@dataclass(slots=True)
class _PendingQuestion:
    token: str
    question: Question
    suggestion: ResolvedAnswer | None
    reply: asyncio.Future[str]
    text: str
    # Indexes of the ticked options of a multi_choice question.
    ticked: set[int] = field(default_factory=set)
    message_id: int | None = None

    def rows(self) -> list[list[Button]]:
        rows = _option_rows(self.token, self.question, self.ticked)
        if self.suggestion is not None:
            rows.append([Button("Use suggested", f"use:{self.token}")])
        return rows


def _suggested_ticks(question: Question, suggestion: ResolvedAnswer | None) -> set[int]:
    """The options of a multi_choice `suggestion`, ticked from the start."""
    if suggestion is None or question.kind is not QuestionKind.MULTI_CHOICE:
        return set()
    picks = set(decode_choices(suggestion.text))
    return {index for index, option in enumerate(question.options) if option in picks}


def _send_ticked(pending: _PendingQuestion) -> str:
    picks = [
        option for index, option in enumerate(pending.question.options) if index in pending.ticked
    ]
    if not picks:
        return "Tick at least one option first."
    problem = choices_problem(pending.question, picks)
    if problem is not None:
        return f"Can't send that: {problem}."
    pending.reply.set_result(encode_choices(picks))
    return f"Got it: {', '.join(picks)}"


def _receipt(question: Question, reply: str) -> str:
    """The note added to an answered question; a multi_choice one lists the options chosen."""
    chosen = match_reply(question, reply) if question.kind is QuestionKind.MULTI_CHOICE else None
    if chosen is None:
        return "✅ Got your answer, thanks."
    return f"✅ Got your answer, thanks: {_shown_answer(question, chosen)}."


class TelegramGateway:
    def __init__(
        self,
        sender: MessageSender,
        store: Store,
        *,
        chat_id: int,
        user_id: int,
        timezone: tzinfo = UTC,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._sender = sender
        self._store = store
        self.chat_id = chat_id
        self.user_id = user_id
        self._timezone = timezone
        self._clock = clock
        self._pending: _PendingQuestion | None = None
        self._counter_text: str | None = None

    def is_authorised(self, user_id: int | None, chat_id: int | None) -> bool:
        return user_id == self.user_id and chat_id == self.chat_id

    def _local_now(self) -> datetime:
        return self._clock().astimezone(self._timezone)

    async def notify(
        self,
        text: str,
        *,
        reply_to: int | None = None,
        silent: bool = False,
        html: bool = False,
    ) -> bool:
        try:
            await self._sender.send(
                text[:MAX_MESSAGE_CHARS], reply_to=reply_to, silent=silent, html=html
            )
        except TelegramUnavailable as exc:
            logger.warning("could not send a Telegram alert: %s", exc)
            return False
        return True

    def _render_card(
        self, job: JobRecord, *, dry_run: bool = False
    ) -> tuple[str, list[list[Button]]]:
        text = format_job_card(job, dry_run=dry_run, updated_at=self._local_now())
        return text, job_card_buttons(job, dry_run=dry_run)

    async def request_approval(self, job: JobRecord, *, dry_run: bool) -> int:
        pending = replace(job, status=JobStatus.PENDING_APPROVAL)
        text, rows = self._render_card(pending, dry_run=dry_run)
        return await self._sender.send(text, rows, html=True)

    async def update_card(
        self, job: JobRecord, announcement: str | None = None, *, silent: bool = False
    ) -> None:
        """Show the job's new status on its card, then announce it as a reply to that card.

        Without a card (the job was never sent for approval) the announcement is a normal message.
        """
        await self._edit_card(job)
        if announcement is not None:
            await self.notify(announcement, reply_to=job.telegram_message_id, silent=silent)
        await self.refresh_counter()

    async def refresh_unfinished_cards(self) -> None:
        """Re-render recent needs_human and failed cards so they show the current buttons."""
        since = self._clock() - timedelta(days=UNFINISHED_CARD_REFRESH_DAYS)
        for job in self._store.jobs_updated_since(since, APPLIABLE_BY_HAND):
            await self._edit_card(job)
        await self.refresh_counter()

    async def _edit_card(self, job: JobRecord) -> None:
        if job.telegram_message_id is None:
            return
        text, rows = self._render_card(job)
        try:
            await self._sender.edit(job.telegram_message_id, text, rows, html=True)
        except TelegramUnavailable as exc:
            logger.warning("job %s: could not update the approval card: %s", job.id, exc)

    def pending_text(self) -> str:
        jobs = self._store.jobs_with_status(JobStatus.PENDING_APPROVAL)
        return format_job_list(jobs, "Nothing is waiting for you right now.")

    def today_text(self) -> str:
        since = start_of_day(self._local_now())
        jobs = self._store.jobs_updated_since(since, TODAY_STATUSES)
        return format_job_list(jobs, "No job activity yet today.")

    async def refresh_counter(self) -> None:
        """Keep the pinned daily counter current. Best effort: it never blocks the flow."""
        try:
            await self._sync_counter()
        except TelegramUnavailable as exc:
            logger.warning("could not update the pinned counter: %s", exc)

    def _counter_message(self, local: datetime) -> str:
        today = local.date()
        queue = {
            status: len(self._store.jobs_with_status(status))
            for status in (JobStatus.PENDING_APPROVAL, JobStatus.APPROVED, JobStatus.NEEDS_HUMAN)
        }
        failed_today = self._store.status_counts_since(start_of_day(local)).get(JobStatus.FAILED, 0)
        return format_counter(
            today,
            applied=self._store.applied_count(today),
            pending=queue[JobStatus.PENDING_APPROVAL],
            queued=queue[JobStatus.APPROVED],
            needs_you=queue[JobStatus.NEEDS_HUMAN],
            failed=failed_today,
        )

    async def _sync_counter(self) -> None:
        local = self._local_now()
        text = self._counter_message(local)
        today = local.date().isoformat()
        message_id = self._store.get_setting(Setting.COUNTER_MESSAGE_ID)
        if message_id is None or self._store.get_setting(Setting.COUNTER_DAY) != today:
            new_id = await self._sender.send(text, silent=True)
            self._store.set_setting(Setting.COUNTER_MESSAGE_ID, str(new_id))
            self._store.set_setting(Setting.COUNTER_DAY, today)
            self._counter_text = text
            await self._sender.pin(new_id)
        elif text != self._counter_text:
            await self._sender.edit(int(message_id), text)
            self._counter_text = text

    async def ask(
        self,
        job: JobRecord,
        question: Question,
        suggestion: ResolvedAnswer | None,
        timeout_seconds: float,
    ) -> str | None:
        if self._pending is not None:
            raise RuntimeError("a question is already waiting for an answer")
        text = format_question_message(job, question, suggestion, timeout_seconds)
        pending = _PendingQuestion(
            secrets.token_hex(4),
            question,
            suggestion,
            asyncio.get_running_loop().create_future(),
            text,
            ticked=_suggested_ticks(question, suggestion),
        )
        self._pending = pending
        try:
            message_id = await self._sender.send(
                text, pending.rows(), reply_to=job.telegram_message_id
            )
            pending.message_id = message_id
            try:
                reply = await asyncio.wait_for(pending.reply, timeout_seconds)
            except TimeoutError:
                await self._sender.edit(
                    message_id, f"{text}\n\n⌛ No reply in time, so I left this one for you."
                )
                return None
            except asyncio.CancelledError as exc:
                if ANSWERED_IN_BROWSER in exc.args:
                    await self._mark_answered_in_browser(job, message_id, text)
                raise
            await self._mark_answered(job, message_id, text, _receipt(question, reply))
            return reply
        except TelegramUnavailable as exc:
            logger.warning("job %s: could not ask on Telegram: %s", job.id, exc)
            return None
        finally:
            self._pending = None

    async def _mark_answered(
        self, job: JobRecord, message_id: int, text: str, receipt: str
    ) -> None:
        """Cosmetic receipt: a failure here must not lose the answer."""
        try:
            await self._sender.edit(message_id, f"{text}\n\n{receipt}")
        except TelegramUnavailable as exc:
            logger.warning("job %s: could not mark the question as answered: %s", job.id, exc)

    async def _mark_answered_in_browser(self, job: JobRecord, message_id: int, text: str) -> None:
        """Cosmetic receipt: a failure here must not stop the cancellation."""
        try:
            await self._sender.edit(message_id, f"{text}\n\n🖐 You answered this one in Chrome.")
        except TelegramUnavailable as exc:
            logger.warning(
                "job %s: could not mark the question as answered in Chrome: %s", job.id, exc
            )

    def waiting_for_answer(self) -> bool:
        return self._pending is not None and not self._pending.reply.done()

    def handle_text(self, text: str) -> bool:
        pending = self._pending
        if pending is None or pending.reply.done():
            return False
        pending.reply.set_result(text)
        return True

    async def handle_callback(self, data: str) -> str:
        action, _, rest = data.partition(":")
        if action in {"approve", "skip"}:
            return await self._decide(action == "approve", rest)
        if action in {"opt", "use", "done"}:
            return _clip(await self._answer_from_button(action, rest), MAX_TOAST_CHARS)
        if action == "applied":
            return await self._mark_applied_by_hand(rest)
        if action == "retry":
            return await self._retry(rest)
        return "I don't know that action."

    async def _decide(self, approve: bool, raw_job_id: str) -> str:
        try:
            job = self._store.get_job(int(raw_job_id))
        except ValueError, OverflowError, JobNotFound:
            return "I can't find that job."
        if job.status is not JobStatus.PENDING_APPROVAL:
            return f"Nothing to do. Its status is now: {_status_label(job.status)}."
        if approve:
            self._store.transition(job.id, JobStatus.APPROVED, "approved on Telegram")
            note = "👍 Approved. I'll apply within your active hours."
        else:
            self._store.transition(job.id, JobStatus.SKIPPED_BY_USER, "skipped on Telegram")
            note = "⏭ Skipped."
        await self.update_card(self._store.get_job(job.id))
        return note

    async def _mark_applied_by_hand(self, raw_job_id: str) -> str:
        try:
            job = self._store.get_job(int(raw_job_id))
        except ValueError, OverflowError, JobNotFound:
            return "I can't find that job."
        if job.status not in APPLIABLE_BY_HAND:
            return f"Nothing to do. Its status is now: {_status_label(job.status)}."
        self._store.mark_applied_by_hand(job.id, self._local_now().date())
        logger.info("job %s: marked applied by the owner", job.id)
        await self.update_card(self._store.get_job(job.id))
        return "✅ Marked as applied."

    async def _retry(self, raw_job_id: str) -> str:
        try:
            job = self._store.get_job(int(raw_job_id))
        except ValueError, OverflowError, JobNotFound:
            return "I can't find that job."
        if job.status is not JobStatus.FAILED:
            return f"Nothing to do. Its status is now: {_status_label(job.status)}."
        self._store.requeue_failed(job.id)
        logger.info("job %s: queued again by the owner", job.id)
        await self.update_card(self._store.get_job(job.id))
        return "🔁 Queued again. I'll retry within your active hours."

    async def _answer_from_button(self, action: str, rest: str) -> str:
        token, _, raw_index = rest.partition(":")
        pending = self._pending
        if pending is None or pending.token != token or pending.reply.done():
            return "This question is no longer waiting for an answer."
        if action == "use":
            if pending.suggestion is None:
                return "I have no suggestion for this question."
            pending.reply.set_result(pending.suggestion.text)
            return "Got it, using my suggestion."
        if action == "done":
            return _send_ticked(pending)
        try:
            index = int(raw_index)
            option = pending.question.options[index]
        except ValueError, IndexError:
            return "I don't know that option."
        if pending.question.kind is QuestionKind.MULTI_CHOICE:
            return await self._toggle(pending, index, option)
        pending.reply.set_result(option)
        return f"Got it: {option}"

    async def _toggle(self, pending: _PendingQuestion, index: int, option: str) -> str:
        """Tick or untick a multi_choice option and show it on the question's buttons."""
        pending.ticked ^= {index}
        if pending.message_id is not None:
            try:
                await self._sender.edit(pending.message_id, pending.text, pending.rows())
            except TelegramUnavailable as exc:
                logger.warning("could not update the question's buttons: %s", exc)
        return f"{TICKED if index in pending.ticked else UNTICKED} {option}"


def _authorised_message(chat_id: int, user_id: int) -> filters.BaseFilter:
    return (
        filters.UpdateType.MESSAGE
        & filters.Chat(chat_id=chat_id)
        & filters.User(user_id=user_id)
        & filters.ChatType.PRIVATE
    )


def authorised_text_filter(chat_id: int, user_id: int) -> filters.BaseFilter:
    return _authorised_message(chat_id, user_id) & filters.TEXT & ~filters.COMMAND


def authorised_non_text_filter(chat_id: int, user_id: int) -> filters.BaseFilter:
    """Files, photos, stickers and the like from the owner; service messages are left out."""
    return _authorised_message(chat_id, user_id) & ~filters.TEXT & ~filters.StatusUpdate.ALL


def build_application(token: str) -> Application:
    return Application.builder().token(token).build()


def register_handlers(
    application: Application, gateway: TelegramGateway, status_report: Callable[[], str]
) -> None:
    async def on_text(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        if message is None or message.text is None:
            return
        if not gateway.handle_text(message.text):
            await message.reply_text(NOT_WAITING_REPLY)

    async def on_non_text(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        if message is None:
            return
        waiting = gateway.waiting_for_answer()
        await message.reply_text(TYPED_ANSWERS_ONLY_REPLY if waiting else NOT_WAITING_REPLY)

    async def on_callback(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        if query is None:
            return
        user_id = update.effective_user.id if update.effective_user else None
        chat_id = update.effective_chat.id if update.effective_chat else None
        if not gateway.is_authorised(user_id, chat_id):
            await query.answer()
            return
        await query.answer(await gateway.handle_callback(query.data or ""))

    def command_handler(name: str, render: Callable[[], str]) -> CommandHandler:
        async def on_command(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
            message = update.effective_message
            if message is None:
                return
            await message.reply_text(
                render(), parse_mode=ParseMode.HTML, link_preview_options=_NO_PREVIEW
            )

        return CommandHandler(
            name, on_command, filters=_authorised_message(gateway.chat_id, gateway.user_id)
        )

    application.add_handler(
        MessageHandler(authorised_text_filter(gateway.chat_id, gateway.user_id), on_text)
    )
    application.add_handler(CallbackQueryHandler(on_callback))
    application.add_handler(command_handler("pending", gateway.pending_text))
    application.add_handler(command_handler("today", gateway.today_text))
    application.add_handler(command_handler("status", lambda: escape(status_report(), quote=False)))
    application.add_handler(
        MessageHandler(authorised_non_text_filter(gateway.chat_id, gateway.user_id), on_non_text)
    )


@dataclass(frozen=True, slots=True)
class LinkCandidate:
    chat_id: int
    user_id: int
    first_name: str


async def wait_for_link(
    bot: Bot, timeout_seconds: float, poll_seconds: int = 20
) -> LinkCandidate | None:
    """Return the sender of the first private message to the bot, or None on timeout."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    offset: int | None = None
    try:
        while (remaining := deadline - loop.time()) > 0:
            updates = await bot.get_updates(
                offset=offset,
                timeout=min(poll_seconds, math.ceil(remaining)),
                allowed_updates=["message"],
            )
            for update in updates:
                offset = update.update_id + 1
                message = update.message
                sender = message.from_user if message else None
                if (
                    message
                    and sender
                    and not sender.is_bot
                    and message.chat.type == ChatType.PRIVATE
                ):
                    await bot.get_updates(offset=offset, timeout=0)
                    return LinkCandidate(message.chat.id, sender.id, sender.first_name)
            if not updates:
                await asyncio.sleep(0)
    except TelegramError as exc:
        raise TelegramUnavailable(str(exc)) from exc
    return None
