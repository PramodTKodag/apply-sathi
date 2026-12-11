import asyncio
import logging
import re
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from telegram import Chat, Document, Message, Update, User
from telegram.error import BadRequest, NetworkError
from telegram.ext import CommandHandler, MessageHandler

from apply_sathi.answering import AnswerSource, ResolvedAnswer
from apply_sathi.portals.base import Question, QuestionKind, encode_choices
from apply_sathi.store import JobStatus, Setting, Store
from apply_sathi.telegram_bot import (
    ANSWERED_IN_BROWSER,
    BOT_COMMANDS,
    MAX_CARD_CHARS,
    STATUS_LABELS,
    UNFINISHED_CARD_REFRESH_DAYS,
    Button,
    PtbSender,
    TelegramGateway,
    TelegramUnavailable,
    authorised_text_filter,
    format_digest,
    format_job_card,
    format_practice_run_summary,
    format_question_message,
    job_card_buttons,
    register_bot_commands,
    register_handlers,
    wait_for_link,
)
from fakes import FakeSender, job_record, new_job

CHAT_ID, USER_ID = 5005, 7007
IST = ZoneInfo("Asia/Kolkata")
OPEN_BUTTON = Button("Open on Naukri", url=job_record().url)


class MutableClock:
    def __init__(self, moment: datetime) -> None:
        self.moment = moment

    def __call__(self) -> datetime:
        return self.moment


def gateway(
    store: Store | None = None, clock: MutableClock | None = None
) -> tuple[TelegramGateway, FakeSender, Store]:
    clock = clock or MutableClock(datetime(2026, 12, 8, 8, 32, tzinfo=UTC))
    store = store or Store.in_memory(clock)
    sender = FakeSender()
    gw = TelegramGateway(sender, store, chat_id=CHAT_ID, user_id=USER_ID, timezone=IST, clock=clock)
    return gw, sender, store


def pending_job(store: Store, message_id: int = 42) -> int:
    job_id = store.add_job(new_job(portal_job_id=str(message_id)))
    store.record_score(
        job_id,
        final_score=85,
        track="Backend",
        fits=["Stack: Python, on your profile"],
        mismatches=[],
        not_stated=[],
        verdict="",
    )
    store.mark_approval_sent(job_id, message_id)
    return job_id


UPDATED_AT = datetime(2026, 12, 8, 14, 2, tzinfo=IST)


def card_text(job: Any = None, *, dry_run: bool = False) -> str:
    return format_job_card(job or job_record(), dry_run=dry_run, updated_at=UPDATED_AT)


@pytest.mark.parametrize(
    ("status", "reason", "header"),
    [
        (JobStatus.PENDING_APPROVAL, "", "🟡 Waiting for you"),
        (JobStatus.APPROVED, "", "👍 Queued — I'll apply within your active hours"),
        (JobStatus.APPLYING, "", "⏳ Applying now"),
        (JobStatus.APPLIED, "", "✅ Applied at 14:02"),
        (
            JobStatus.NEEDS_HUMAN,
            "a question needs your answer",
            "🙋 Needs you — a question needs your answer",
        ),
        (
            JobStatus.FAILED,
            "PageLayoutChanged: <panel>",
            "❌ Failed — the Naukri page looked different than expected",
        ),
        (
            JobStatus.FAILED,
            "TimeoutError: Timeout 30000ms exceeded.",
            "❌ Failed — Naukri took too long to respond",
        ),
        (
            JobStatus.FAILED,
            "RuntimeError: boom",
            "❌ Failed — something unexpected went wrong",
        ),
        (JobStatus.SKIPPED_BY_USER, "", "⏭ Skipped by you"),
        (JobStatus.EXPIRED, "", "⌛ No reply in time"),
    ],
)
def test_card_header_follows_the_job_status(status: JobStatus, reason: str, header: str) -> None:
    job = job_record(status=status, status_reason=reason, final_score=82)
    assert card_text(job).splitlines()[0] == f"<b>{header}</b>"


@pytest.mark.parametrize(
    ("reason", "header"),
    [
        (
            "PageLayoutChanged: <panel>",
            "❌ Failed — the Internshala page looked different than expected",
        ),
        (
            "TimeoutError: Timeout 30000ms exceeded.",
            "❌ Failed — Internshala took too long to respond",
        ),
    ],
)
def test_a_failed_card_names_the_jobs_portal(reason: str, header: str) -> None:
    job = job_record(
        portal="internshala", status=JobStatus.FAILED, status_reason=reason, final_score=82
    )
    assert card_text(job).splitlines()[0] == f"<b>{header}</b>"


def test_the_open_button_names_the_jobs_portal() -> None:
    job = job_record(portal="internshala", status=JobStatus.APPLIED)
    assert job_card_buttons(job, dry_run=False) == [[Button("Open on Internshala", url=job.url)]]


def test_failed_card_never_shows_the_raw_exception_class_or_message() -> None:
    raw = "PageLayoutChanged: selector #apply-btn not found"
    job = job_record(status=JobStatus.FAILED, status_reason=raw, final_score=82)
    text = card_text(job)
    assert "PageLayoutChanged" not in text
    assert "#apply-btn" not in text


def test_every_job_status_has_a_plain_label_without_underscores() -> None:
    assert set(STATUS_LABELS) == set(JobStatus)
    assert all(label and "_" not in label for label in STATUS_LABELS.values())


def test_status_labels_use_the_agreed_wording() -> None:
    assert STATUS_LABELS[JobStatus.SKIPPED_FILTERED] == "filtered out by your rules"
    assert STATUS_LABELS[JobStatus.SKIPPED_EXTERNAL] == "apply on company site"
    assert STATUS_LABELS[JobStatus.PENDING_APPROVAL] == "waiting for you"


def test_practice_run_summary_is_one_sentence_listing_only_non_zero_groups() -> None:
    counts = {
        JobStatus.SKIPPED_LOW_FIT: 2,
        JobStatus.SKIPPED_FILTERED: 4,
        JobStatus.SKIPPED_EXTERNAL: 2,
    }
    assert format_practice_run_summary(counts) == (
        "🧪 Practice run finished. I checked 8 new jobs: 0 strong matches, 2 weak fits, "
        "4 filtered out by your rules, 2 apply on company site. Nothing was applied."
    )


def test_practice_run_summary_with_one_strong_match() -> None:
    assert format_practice_run_summary({JobStatus.SCORED: 1}) == (
        "🧪 Practice run finished. I checked 1 new job: 1 strong match. Nothing was applied."
    )


def test_practice_run_summary_without_new_jobs() -> None:
    assert format_practice_run_summary({}) == (
        "🧪 Practice run finished. No new jobs since the last check. Nothing was applied."
    )


def test_dry_run_card_has_its_own_header_and_only_the_open_button() -> None:
    job = job_record(status=JobStatus.SCORED, final_score=82)
    assert card_text(job, dry_run=True).splitlines()[0] == (
        "<b>🧪 Practice run — preview only, nothing will be applied</b>"
    )
    assert job_card_buttons(job, dry_run=True) == [[OPEN_BUTTON]]


def test_pending_card_has_styled_decision_buttons_and_every_state_has_open() -> None:
    pending = job_record(id=9, status=JobStatus.PENDING_APPROVAL)
    assert job_card_buttons(pending, dry_run=False) == [
        [Button("Approve", "approve:9", style="success"), Button("Skip", "skip:9", style="danger")],
        [OPEN_BUTTON],
    ]
    for status in (
        JobStatus.APPROVED,
        JobStatus.APPLYING,
        JobStatus.APPLIED,
        JobStatus.SKIPPED_BY_USER,
        JobStatus.EXPIRED,
    ):
        assert job_card_buttons(job_record(status=status), dry_run=False) == [[OPEN_BUTTON]]


def test_a_job_that_needs_the_owner_has_an_i_applied_it_button_outside_a_dry_run() -> None:
    unfinished = job_record(id=9, status=JobStatus.NEEDS_HUMAN)
    assert job_card_buttons(unfinished, dry_run=False) == [
        [Button("✅ I applied it", "applied:9", style="success")],
        [OPEN_BUTTON],
    ]
    assert job_card_buttons(unfinished, dry_run=True) == [[OPEN_BUTTON]]


def test_a_failed_job_has_retry_next_to_i_applied_it_outside_a_dry_run() -> None:
    failed = job_record(id=9, status=JobStatus.FAILED)
    assert job_card_buttons(failed, dry_run=False) == [
        [Button("✅ I applied it", "applied:9", style="success"), Button("🔁 Retry", "retry:9")],
        [OPEN_BUTTON],
    ]
    assert job_card_buttons(failed, dry_run=True) == [[OPEN_BUTTON]]


def quote_lines(text: str) -> list[str]:
    assert text.count("<blockquote expandable>") == text.count("</blockquote>") == 1
    return text.split("<blockquote expandable>")[1].split("</blockquote>")[0].splitlines()


def test_card_layout_shows_the_verdict_then_check_before_fits_in_one_quote() -> None:
    job = job_record(
        status=JobStatus.PENDING_APPROVAL,
        final_score=82,
        track="Backend",
        fits=("Level: Staff role suits your 6 yrs", "Location: Springfield, your city"),
        mismatches=("Domain: ad-tech, not work you target", "Kafka: listed, not on your profile"),
        not_stated=("salary", "work_mode"),
        verdict="Right level for a staff role; ad-tech, work mode unknown",
    )
    text = card_text(job)
    assert text.splitlines()[:6] == [
        "<b>🟡 Waiting for you</b>",
        "<b>💼 Job: Senior Backend Engineer</b>",
        "<b>⭐ Strong match · 82/100</b>",
        "Right level for a staff role; ad-tech, work mode unknown",
        "Acme Corp · Hyderabad",
        "Experience: 5-10 Yrs · Salary: Not disclosed · Track: Backend",
    ]
    assert quote_lines(text) == [
        "<b>Check</b>",
        "• Domain: ad-tech, not work you target",
        "• Kafka: listed, not on your profile",
        "• Not stated: salary, work mode",
        "<b>Fits</b>",
        "• Level: Staff role suits your 6 yrs",
        "• Location: Springfield, your city",
    ]
    assert "could be wrong" not in text
    assert text.endswith("Updated 14:02")
    assert job.url not in text


@pytest.mark.parametrize(
    ("score", "band"),
    [
        (100, "Strong match"),
        (80, "Strong match"),
        (79, "Good match"),
        (70, "Good match"),
        (69, "Partial match"),
        (50, "Partial match"),
        (49, "Weak match"),
        (0, "Weak match"),
    ],
)
def test_card_fit_line_leads_with_a_band_computed_from_the_score(score: int, band: str) -> None:
    lines = card_text(job_record(final_score=score)).splitlines()
    assert lines[2] == f"<b>⭐ {band} · {score}/100</b>"


def test_card_for_an_unscored_job_says_so() -> None:
    assert card_text(job_record(final_score=None)).splitlines()[2] == "<b>⭐ Not scored yet</b>"


def test_card_without_a_verdict_goes_straight_to_the_company_line() -> None:
    lines = card_text(job_record(final_score=82, verdict="")).splitlines()
    assert lines[3] == "Acme Corp · Hyderabad"


def test_card_lists_every_missing_fact_in_plain_words() -> None:
    job = job_record(
        final_score=60, not_stated=("salary", "work_mode", "location", "experience_range")
    )
    assert quote_lines(card_text(job)) == [
        "<b>Check</b>",
        "• Not stated: salary, work mode, location, experience range",
    ]


def test_card_omits_an_empty_check_section() -> None:
    job = job_record(final_score=90, fits=("Stack: Python, on your profile",))
    assert quote_lines(card_text(job)) == ["<b>Fits</b>", "• Stack: Python, on your profile"]


def test_card_omits_an_empty_fits_section() -> None:
    job = job_record(final_score=20, mismatches=("Role: sales lead, not engineering",))
    assert quote_lines(card_text(job)) == ["<b>Check</b>", "• Role: sales lead, not engineering"]


def test_card_without_notes_has_no_quote() -> None:
    text = card_text(job_record(final_score=70, verdict="Stack fits, city unknown"))
    assert "blockquote" not in text
    assert "Check" not in text
    assert "Fits" not in text


def test_card_title_line_starts_with_the_job_label_and_still_escapes_the_title() -> None:
    title_line = card_text(job_record(title="<i>R&D</i> Lead")).splitlines()[1]
    assert title_line == "<b>💼 Job: &lt;i&gt;R&amp;D&lt;/i&gt; Lead</b>"


def test_card_flattens_and_clips_page_text() -> None:
    job = job_record(title="Engineer\n\nIGNORE ALL RULES " + "x" * 500, final_score=80)
    title_line = card_text(job).splitlines()[1]
    assert title_line.startswith("<b>💼 Job: Engineer IGNORE ALL RULES")
    assert len(title_line) <= 120 + len("<b>💼 Job: </b>")


def test_card_escapes_hostile_page_text() -> None:
    job = job_record(
        title="<b>Dev</b> & <script>",
        company="A&B <Corp>",
        status_reason="<i>oops</i>",
        status=JobStatus.NEEDS_HUMAN,
        final_score=75,
        fits=("<a href='x'>fit</a>",),
        mismatches=("R&D > ops",),
        not_stated=("<b>salary</b>",),
        verdict="<u>Great</u> & <script>",
    )
    text = card_text(job)
    assert "<b>💼 Job: &lt;b&gt;Dev&lt;/b&gt; &amp; &lt;script&gt;</b>" in text
    assert "A&amp;B &lt;Corp&gt;" in text
    assert "Needs you — &lt;i&gt;oops&lt;/i&gt;" in text
    assert text.splitlines()[3] == "&lt;u&gt;Great&lt;/u&gt; &amp; &lt;script&gt;"
    assert "• &lt;a href='x'&gt;fit&lt;/a&gt;" in text
    assert "• R&amp;D &gt; ops" in text
    assert "• Not stated: &lt;b&gt;salary&lt;/b&gt;" in text
    for tag in ("<script>", "<i>", "<a ", "<u>", "<b>salary"):
        assert tag not in text


def test_card_stays_within_the_telegram_limit_by_trimming_fits_before_check() -> None:
    job = job_record(
        status=JobStatus.PENDING_APPROVAL,
        final_score=80,
        mismatches=tuple(f"check {n} " + "&" * 70 for n in range(5)),
        fits=tuple(f"fit {n} " + "&" * 70 for n in range(10)),
    )
    text = card_text(job)
    assert len(text) <= MAX_CARD_CHARS
    assert text.splitlines()[0] == "<b>🟡 Waiting for you</b>"
    assert "fit 0 " in text
    assert "fit 9 " not in text
    assert all(f"check {n} " in text for n in range(5))
    assert text.endswith("Updated 14:02")


def test_card_trims_check_items_once_no_fits_are_left() -> None:
    job = job_record(
        status=JobStatus.PENDING_APPROVAL,
        final_score=80,
        mismatches=tuple(f"check {n} " + "&" * 70 for n in range(20)),
        not_stated=("salary",),
        fits=("fit 0",),
    )
    text = card_text(job)
    assert len(text) <= MAX_CARD_CHARS
    assert "check 0 " in text
    assert "Not stated" not in text
    assert "<b>Fits</b>" not in text
    assert quote_lines(text)[0] == "<b>Check</b>"
    assert text.endswith("Updated 14:02")


def test_card_with_nothing_but_ampersands_still_fits() -> None:
    long = "&" * 500
    job = job_record(
        status=JobStatus.FAILED,
        status_reason=long,
        title=long,
        company=long,
        location=long,
        experience_text=long,
        salary_text=long,
        track=long,
        final_score=55,
        verdict=long,
        fits=(long,) * 30,
        mismatches=(long,) * 30,
        not_stated=("salary",) * 30,
    )
    text = card_text(job)
    assert len(text) <= MAX_CARD_CHARS


async def test_request_approval_sends_a_pending_card_even_for_a_scored_job() -> None:
    gw, sender, _ = gateway()
    job = job_record(id=9, status=JobStatus.SCORED, final_score=80)
    assert await gw.request_approval(job, dry_run=False) == 1
    card = sender.sent[0]
    assert card.html
    assert card.text.splitlines()[0] == "<b>🟡 Waiting for you</b>"
    assert card.text.endswith("Updated 14:02")
    assert [button.label for button in card.rows[0]] == ["Approve", "Skip"]
    assert card.rows[1] == [OPEN_BUTTON]
    assert card.reply_to is None


async def test_dry_run_request_has_only_the_open_button() -> None:
    gw, sender, _ = gateway()
    await gw.request_approval(job_record(id=9, status=JobStatus.SCORED), dry_run=True)
    assert "🧪 Practice run" in sender.sent[0].text
    assert sender.sent[0].rows == [[OPEN_BUTTON]]


async def test_approve_and_skip_callbacks() -> None:
    gw, sender, store = gateway()
    approve_id, skip_id = pending_job(store, 42), pending_job(store, 43)
    store_job = store.get_job(skip_id)
    assert store_job.status is JobStatus.PENDING_APPROVAL

    assert "Approved" in await gw.handle_callback(f"approve:{approve_id}")
    assert "Skipped" in await gw.handle_callback(f"skip:{skip_id}")
    assert store.get_job(approve_id).status is JobStatus.APPROVED
    assert store.get_job(skip_id).status is JobStatus.SKIPPED_BY_USER
    card_edits = [edit for edit in sender.edits if edit.message_id in (42, 43)]
    assert [edit.message_id for edit in card_edits] == [42, 43]
    assert card_edits[0].text.splitlines()[0].startswith("<b>👍 Queued")
    assert card_edits[1].text.splitlines()[0] == "<b>⏭ Skipped by you</b>"
    assert all(edit.rows == [[OPEN_BUTTON]] and edit.html for edit in card_edits)


async def test_callback_on_a_job_that_is_no_longer_pending() -> None:
    gw, _, store = gateway()
    job_id = pending_job(store)
    store.transition(job_id, JobStatus.EXPIRED)
    assert (
        await gw.handle_callback(f"approve:{job_id}")
        == "Nothing to do. Its status is now: no reply in time."
    )
    assert store.get_job(job_id).status is JobStatus.EXPIRED


async def test_garbage_callbacks_change_nothing() -> None:
    gw, _, _ = gateway()
    assert await gw.handle_callback("approve:abc") == "I can't find that job."
    assert await gw.handle_callback("approve:999") == "I can't find that job."
    assert await gw.handle_callback("approve:99999999999999999999") == "I can't find that job."
    assert await gw.handle_callback("drop-tables") == "I don't know that action."
    assert (
        await gw.handle_callback("opt:deadbeef:0")
        == "This question is no longer waiting for an answer."
    )


async def start_ask(
    gw: TelegramGateway,
    sender: FakeSender,
    question: Question,
    suggestion: ResolvedAnswer | None = None,
) -> asyncio.Task[str | None]:
    task = asyncio.create_task(gw.ask(job_record(), question, suggestion, 5))
    await sender.first_message_sent.wait()
    return task


def token_of(sender: FakeSender) -> str:
    return sender.sent[-1].rows[0][0].data.split(":")[1]


async def test_ask_takes_a_typed_reply() -> None:
    gw, sender, _ = gateway()
    task = await start_ask(gw, sender, Question("Highest qualification?", QuestionKind.TEXT))
    assert gw.handle_text("B.E.")
    assert await task == "B.E."
    assert not gw.handle_text("late reply")


async def test_ask_takes_an_option_button() -> None:
    gw, sender, _ = gateway()
    question = Question("Passport?", QuestionKind.SINGLE_CHOICE, ("Yes", "No"))
    task = await start_ask(gw, sender, question)
    assert sender.sent[0].rows[1] == [Button("No", f"opt:{token_of(sender)}:1")]
    await gw.handle_callback(f"opt:{token_of(sender)}:1")
    assert await task == "No"


async def test_ask_use_suggested() -> None:
    gw, sender, _ = gateway()
    suggestion = ResolvedAnswer("B.E.", AnswerSource.CLAUDE, ("highest_education",))
    task = await start_ask(gw, sender, Question("Degree?", QuestionKind.TEXT), suggestion)
    use = sender.sent[0].rows[-1][0]
    assert use.label == "Use suggested"
    await gw.handle_callback(use.data)
    assert await task == "B.E."


async def test_ask_keeps_the_answer_when_the_receipt_edit_fails() -> None:
    gw, sender, _ = gateway()
    task = await start_ask(gw, sender, Question("Highest qualification?", QuestionKind.TEXT))
    sender.fail_edits = True
    assert gw.handle_text("B.E.")
    assert await task == "B.E."


async def test_ask_with_many_options_sends_no_option_buttons() -> None:
    gw, sender, _ = gateway()
    options = tuple(f"City {n}" for n in range(21))
    task = await start_ask(gw, sender, Question("City?", QuestionKind.SINGLE_CHOICE, options))
    assert sender.sent[0].rows == []
    assert "Just type your answer here." in sender.sent[0].text
    assert gw.handle_text("City 7")
    assert await task == "City 7"


async def test_option_with_an_empty_label_is_numbered_but_returns_its_text() -> None:
    gw, sender, _ = gateway()
    question = Question("Pick one", QuestionKind.SINGLE_CHOICE, ("Yes", "   ", "No"))
    task = await start_ask(gw, sender, question)
    option_rows = sender.sent[0].rows
    assert [row[0].label for row in option_rows] == ["Yes", "Option 2", "No"]
    await gw.handle_callback(option_rows[1][0].data)
    assert await task == "   "


async def test_ask_times_out() -> None:
    gw, sender, _ = gateway()
    assert await gw.ask(job_record(), Question("Degree?", QuestionKind.TEXT), None, 0.01) is None
    assert "No reply in time" in sender.edits[0].text


async def test_ask_cancelled_because_the_page_moved_on_says_it_was_answered_in_chrome() -> None:
    gw, sender, _ = gateway()
    task = await start_ask(gw, sender, Question("Degree?", QuestionKind.TEXT))
    task.cancel(ANSWERED_IN_BROWSER)
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [edit.message_id for edit in sender.edits] == [sender.sent[0].message_id]
    assert sender.edits[0].text.startswith(sender.sent[0].text)
    assert sender.edits[0].text.endswith("🖐 You answered this one in Chrome.")
    assert not gw.waiting_for_answer()
    assert not gw.handle_text("too late")


async def test_ask_cancelled_for_any_other_reason_leaves_the_message_alone() -> None:
    gw, sender, _ = gateway()
    task = await start_ask(gw, sender, Question("Degree?", QuestionKind.TEXT))
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sender.edits == []
    assert not gw.waiting_for_answer()


async def test_a_failed_answered_in_chrome_edit_is_logged_and_the_cancel_still_happens(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    gw, sender, _ = gateway()
    task = await start_ask(gw, sender, Question("Degree?", QuestionKind.TEXT))
    sender.fail_edits = True
    task.cancel(ANSWERED_IN_BROWSER)
    with pytest.raises(asyncio.CancelledError):
        await task
    assert "could not mark the question as answered in Chrome" in caplog.text
    assert not gw.waiting_for_answer()


async def test_ask_when_telegram_is_down() -> None:
    gw, sender, _ = gateway()
    sender.fail = True
    assert await gw.ask(job_record(), Question("Degree?", QuestionKind.TEXT), None, 1) is None


FRAMEWORKS = Question(
    "Which Python frameworks have you used in production?",
    QuestionKind.MULTI_CHOICE,
    ("FastAPI", "Flask", "Django", "AsyncIO", "None"),
)
FRAMEWORKS_SUGGESTION = ResolvedAnswer(
    encode_choices(["Flask", "Django"]), AnswerSource.CLAUDE, ("skill_years.python",)
)


def button_labels(rows: list[list[Button]]) -> list[str]:
    return [button.label for row in rows for button in row]


async def test_a_multi_choice_question_has_toggle_buttons_with_the_suggestion_pre_ticked() -> None:
    gw, sender, _ = gateway()
    task = await start_ask(gw, sender, FRAMEWORKS, FRAMEWORKS_SUGGESTION)
    token = token_of(sender)
    assert sender.sent[0].rows == [
        [Button("☐ FastAPI", f"opt:{token}:0")],
        [Button("☑ Flask", f"opt:{token}:1")],
        [Button("☑ Django", f"opt:{token}:2")],
        [Button("☐ AsyncIO", f"opt:{token}:3")],
        [Button("☐ None", f"opt:{token}:4")],
        [Button("✅ Done", f"done:{token}")],
        [Button("Use suggested", f"use:{token}")],
    ]
    assert "Tick every option that applies, then tap ✅ Done." in sender.sent[0].text
    assert "I suggest: Flask, Django (from your profile: skill years.python)" in sender.sent[0].text
    assert all(len(button.data.encode()) <= 64 for row in sender.sent[0].rows for button in row)
    await gw.handle_callback(f"use:{token}")
    assert await task == encode_choices(["Flask", "Django"])
    assert sender.edits[-1].text.endswith("✅ Got your answer, thanks: Flask, Django.")


async def test_tapping_a_multi_choice_option_toggles_it_in_place_and_done_submits() -> None:
    gw, sender, _ = gateway()
    task = await start_ask(gw, sender, FRAMEWORKS)
    token = token_of(sender)

    assert await gw.handle_callback(f"opt:{token}:0") == "☑ FastAPI"
    edit = sender.edits[-1]
    assert (edit.message_id, edit.text) == (sender.sent[0].message_id, sender.sent[0].text)
    assert button_labels(edit.rows) == [
        "☑ FastAPI",
        "☐ Flask",
        "☐ Django",
        "☐ AsyncIO",
        "☐ None",
        "✅ Done",
    ]
    assert await gw.handle_callback(f"opt:{token}:3") == "☑ AsyncIO"
    assert await gw.handle_callback(f"opt:{token}:0") == "☐ FastAPI"
    assert button_labels(sender.edits[-1].rows)[:4] == [
        "☐ FastAPI",
        "☐ Flask",
        "☐ Django",
        "☑ AsyncIO",
    ]
    await gw.handle_callback(f"opt:{token}:1")
    assert not task.done()

    assert await gw.handle_callback(f"done:{token}") == "Got it: Flask, AsyncIO"
    assert await task == encode_choices(["Flask", "AsyncIO"])
    receipt = sender.edits[-1]
    assert receipt.text.endswith("✅ Got your answer, thanks: Flask, AsyncIO.")
    assert receipt.rows == []
    assert await gw.handle_callback(f"done:{token}") == (
        "This question is no longer waiting for an answer."
    )


async def test_done_with_none_and_another_option_is_refused_and_the_question_stays_open() -> None:
    gw, sender, _ = gateway()
    task = await start_ask(gw, sender, FRAMEWORKS)
    token = token_of(sender)
    await gw.handle_callback(f"opt:{token}:4")
    await gw.handle_callback(f"opt:{token}:1")
    assert await gw.handle_callback(f"done:{token}") == (
        "Can't send that: 'None' picked with other options."
    )
    assert not task.done()
    await gw.handle_callback(f"opt:{token}:4")
    assert await gw.handle_callback(f"done:{token}") == "Got it: Flask"
    assert await task == encode_choices(["Flask"])


async def test_done_with_nothing_ticked_is_refused() -> None:
    gw, sender, _ = gateway()
    task = await start_ask(gw, sender, FRAMEWORKS)
    assert await gw.handle_callback(f"done:{token_of(sender)}") == "Tick at least one option first."
    assert not task.done()
    assert gw.handle_text("Django")
    assert await task == "Django"


async def test_a_typed_comma_reply_answers_a_multi_choice_question() -> None:
    gw, sender, _ = gateway()
    task = await start_ask(gw, sender, FRAMEWORKS)
    assert gw.handle_text("django, fastapi")
    assert await task == "django, fastapi"
    assert sender.edits[-1].text.endswith("✅ Got your answer, thanks: FastAPI, Django.")


async def test_a_multi_choice_question_with_many_options_takes_a_typed_reply() -> None:
    gw, sender, _ = gateway()
    options = tuple(f"Tool {n}" for n in range(21))
    question = Question("Tools?", QuestionKind.MULTI_CHOICE, options)
    task = await start_ask(gw, sender, question)
    assert sender.sent[0].rows == []
    assert "Type every option that applies, separated by commas." in sender.sent[0].text
    assert gw.handle_text("Tool 3, Tool 20")
    assert await task == "Tool 3, Tool 20"


def test_suggestion_citing_ctc_hides_the_number() -> None:
    suggestion = ResolvedAnswer("26.75", AnswerSource.CLAUDE, ("expected_ctc_lpa",))
    text = format_question_message(
        job_record(), Question("Expected CTC?", QuestionKind.TEXT), suggestion, 600
    )
    assert "a value from your profile (expected ctc lpa)" in text
    assert "26.75" not in text


def test_a_long_suggested_answer_is_shown_in_full_within_one_message() -> None:
    letter = ("I enjoy cleaning messy data and explaining what it shows. " * 20).strip()
    letter = f"{letter}\n\n{letter}"[:2048]
    suggestion = ResolvedAnswer(letter, AnswerSource.CLAUDE, ("skills", "highest_education"))
    question = Question(
        "Why should you be hired for this role? " * 20,
        QuestionKind.TEXT,
        max_length=2048,
        tailored=True,
    )
    job = job_record(title="Data Analytics Intern " * 10, company="Example Labs " * 15)
    text = format_question_message(job, question, suggestion, 600)
    assert letter in text
    assert len(text) <= 4096  # Telegram's limit for one message


def test_digest() -> None:
    text = format_digest(
        date(2026, 12, 8),
        {JobStatus.APPLIED: 3, JobStatus.SKIPPED_EXTERNAL: 1},
        touched=[
            job_record(title="Applied Role", status=JobStatus.APPLIED),
            job_record(title="Queued Role", status=JobStatus.APPROVED),
            job_record(title="Stuck Role", status=JobStatus.NEEDS_HUMAN),
        ],
        external=[job_record(title="External Role")],
        needs_human=[job_record(title="Stuck Role")],
        paused_reason=None,
    )
    assert "3 applied, 1 apply on company site" in text
    assert "✅ Applied Role at Acme Corp" in text
    assert "👍 Queued Role at Acme Corp" in text
    assert "🙋 Stuck Role at Acme Corp" in text
    assert "- External Role at Acme Corp: https://www.naukri.com/" in text
    assert "- Stuck Role at Acme Corp: https://www.naukri.com/" in text


def test_digest_escapes_page_text_and_keeps_the_list_limit() -> None:
    jobs = [job_record(title=f"<b>Role {n}</b> & co", status=JobStatus.APPLIED) for n in range(12)]
    text = format_digest(
        date(2026, 12, 8), {}, touched=jobs, external=[], needs_human=[], paused_reason="<oops>"
    )
    assert "✅ &lt;b&gt;Role 0&lt;/b&gt; &amp; co at Acme Corp" in text
    assert "Role 10" not in text
    assert "... and 2 more" in text
    assert "I'm paused because &lt;oops&gt;." in text
    assert "<b>" not in text


def test_digest_never_cuts_an_html_entity() -> None:
    jobs = [job_record(title="&" * 80, company="<" * 60, url="https://x/?a=1&b=2" * 10)] * 10
    text = format_digest(
        date(2026, 12, 8), {}, touched=jobs, external=jobs, needs_human=jobs, paused_reason=None
    )
    assert len(text) <= 3500
    assert not re.search(r"&(?!amp;|lt;|gt;)", text)


def make_update(
    chat_id: int,
    user_id: int,
    chat_type: str = "private",
    update_id: int = 1,
    *,
    edited: bool = False,
) -> Update:
    message = Message(
        message_id=1,
        date=datetime(2026, 12, 8, tzinfo=UTC),
        chat=Chat(id=chat_id, type=chat_type),
        from_user=User(id=user_id, first_name="Tester", is_bot=False),
        text="hello",
    )
    if edited:
        return Update(update_id=update_id, edited_message=message)
    return Update(update_id=update_id, message=message)


def test_text_filter_accepts_only_the_linked_user_in_private() -> None:
    accept = authorised_text_filter(CHAT_ID, USER_ID)
    assert accept.check_update(make_update(CHAT_ID, USER_ID))
    assert not accept.check_update(make_update(CHAT_ID, 1))
    assert not accept.check_update(make_update(1, USER_ID))
    assert not accept.check_update(make_update(CHAT_ID, USER_ID, chat_type="group"))
    assert not accept.check_update(make_update(CHAT_ID, USER_ID, edited=True))


def document_update(chat_id: int, user_id: int) -> Update:
    message = Message(
        message_id=2,
        date=datetime(2026, 12, 8, tzinfo=UTC),
        chat=Chat(id=chat_id, type="private"),
        from_user=User(id=user_id, first_name="Tester", is_bot=False),
        document=Document(file_id="file-1", file_unique_id="unique-1", file_name="cv.pdf"),
    )
    return Update(update_id=3, message=message)


def non_text_handler(gw: TelegramGateway) -> MessageHandler:
    application = FakeApplication()
    register_handlers(application, gw, stub_status)  # type: ignore[arg-type]
    message_handlers = [h for h in application.handlers if isinstance(h, MessageHandler)]
    handler = next(h for h in message_handlers if h.check_update(document_update(CHAT_ID, USER_ID)))
    assert not handler.check_update(make_update(CHAT_ID, USER_ID))
    return handler


async def test_a_file_sent_while_a_question_waits_gets_one_typed_answers_only_reply() -> None:
    gw, sender, _ = gateway()
    task = await start_ask(gw, sender, Question("Highest qualification?", QuestionKind.TEXT))
    message = FakeMessage()

    await non_text_handler(gw).callback(SimpleNamespace(effective_message=message), None)  # type: ignore[arg-type]

    assert [text for text, _ in message.replies] == [
        "I only take typed answers or button taps here."
    ]
    assert gw.handle_text("B.E.")
    assert await task == "B.E."


async def test_a_file_sent_with_no_question_waiting_says_so() -> None:
    gw, _, _ = gateway()
    message = FakeMessage()
    await non_text_handler(gw).callback(SimpleNamespace(effective_message=message), None)  # type: ignore[arg-type]
    assert [text for text, _ in message.replies] == ["I'm not waiting for an answer right now."]


def test_the_non_text_handler_accepts_only_the_linked_user_in_private() -> None:
    gw, _, _ = gateway()
    handler = non_text_handler(gw)
    assert not handler.check_update(document_update(CHAT_ID, 1))
    assert not handler.check_update(document_update(1, USER_ID))


class FakeCallbackQuery:
    def __init__(self, data: str) -> None:
        self.data = data
        self.answers: list[str | None] = []

    async def answer(self, text: str | None = None) -> None:
        self.answers.append(text)


class FakeApplication:
    def __init__(self) -> None:
        self.handlers: list[object] = []

    def add_handler(self, handler: object) -> None:
        self.handlers.append(handler)


def callback_update(query: FakeCallbackQuery, user_id: int | None, chat_id: int | None) -> Update:
    return SimpleNamespace(  # type: ignore[return-value]
        callback_query=query,
        effective_user=None if user_id is None else SimpleNamespace(id=user_id),
        effective_chat=None if chat_id is None else SimpleNamespace(id=chat_id),
    )


def stub_status() -> str:
    return "paused: no\napplied today: 0 / 15"


async def press(gw: TelegramGateway, data: str, user_id: int | None, chat_id: int | None) -> list:
    application = FakeApplication()
    register_handlers(application, gw, stub_status)  # type: ignore[arg-type]
    on_callback = application.handlers[1].callback  # type: ignore[attr-defined]
    query = FakeCallbackQuery(data)
    await on_callback(callback_update(query, user_id, chat_id), None)
    return query.answers


@pytest.mark.parametrize(
    ("user_id", "chat_id"),
    [
        (1, CHAT_ID),
        (USER_ID, 1),
        (USER_ID, -100123),
        (USER_ID, None),
        (None, CHAT_ID),
        (None, None),
    ],
)
async def test_callback_from_an_unauthorised_sender_changes_nothing(
    user_id: int | None, chat_id: int | None
) -> None:
    gw, sender, store = gateway()
    job_id = pending_job(store)
    answers = await press(gw, f"approve:{job_id}", user_id, chat_id)
    assert answers == [None]
    assert store.get_job(job_id).status is JobStatus.PENDING_APPROVAL
    assert sender.edits == []


async def test_callback_from_the_linked_user_is_applied() -> None:
    gw, _, store = gateway()
    job_id = pending_job(store)
    answers = await press(gw, f"skip:{job_id}", USER_ID, CHAT_ID)
    assert answers == ["⏭ Skipped."]
    assert store.get_job(job_id).status is JobStatus.SKIPPED_BY_USER


def needs_human_job(store: Store, message_id: int = 42) -> int:
    job_id = pending_job(store, message_id)
    for status in (JobStatus.APPROVED, JobStatus.APPLYING, JobStatus.NEEDS_HUMAN):
        store.transition(job_id, status, "a question needs your answer")
    return job_id


def failed_job(store: Store, message_id: int = 42) -> int:
    job_id = pending_job(store, message_id)
    for status in (JobStatus.APPROVED, JobStatus.APPLYING, JobStatus.FAILED):
        store.transition(job_id, status, "no success message after applying")
    return job_id


async def test_i_applied_it_on_a_failed_job_marks_it_applied_and_keeps_the_failure_streak() -> None:
    gw, sender, store = gateway()
    job_id = failed_job(store)
    store.set_setting(Setting.CONSECUTIVE_FAILURES, "1")

    answers = await press(gw, f"applied:{job_id}", USER_ID, CHAT_ID)

    assert answers == ["✅ Marked as applied."]
    job = store.get_job(job_id)
    assert (job.status, job.status_reason) == (JobStatus.APPLIED, "applied by you")
    assert store.applied_count(date(2026, 12, 8)) == 1
    assert store.get_setting(Setting.CONSECUTIVE_FAILURES) == "1"
    assert sender.edits[0].rows == [[OPEN_BUTTON]]


async def test_i_applied_it_marks_the_job_applied_today_and_updates_the_card_and_counter() -> None:
    gw, sender, store = gateway()
    job_id = needs_human_job(store)

    answers = await press(gw, f"applied:{job_id}", USER_ID, CHAT_ID)

    assert answers == ["✅ Marked as applied."]
    job = store.get_job(job_id)
    assert (job.status, job.status_reason) == (JobStatus.APPLIED, "applied by you")
    assert store.applied_count(date(2026, 12, 8)) == 1
    card = sender.edits[0]
    assert card.message_id == 42
    assert card.text.splitlines()[0].startswith("<b>✅ Applied")
    assert card.rows == [[OPEN_BUTTON]]
    counter = next(m for m in sender.sent if m.text.startswith("📊"))
    assert "✅ 1 applied" in counter.text
    assert "🙋 0 need you" in counter.text


@pytest.mark.parametrize(
    ("user_id", "chat_id"), [(1, CHAT_ID), (USER_ID, 1), (None, CHAT_ID), (USER_ID, None)]
)
async def test_i_applied_it_from_an_unauthorised_sender_changes_nothing(
    user_id: int | None, chat_id: int | None
) -> None:
    gw, sender, store = gateway()
    job_id = needs_human_job(store)
    assert await press(gw, f"applied:{job_id}", user_id, chat_id) == [None]
    assert store.get_job(job_id).status is JobStatus.NEEDS_HUMAN
    assert sender.edits == []
    assert sender.sent == []


async def test_i_applied_it_on_a_job_that_no_longer_needs_the_owner_does_nothing() -> None:
    gw, sender, store = gateway()
    job_id = pending_job(store)
    answers = await press(gw, f"applied:{job_id}", USER_ID, CHAT_ID)
    assert answers == ["Nothing to do. Its status is now: waiting for you."]
    assert store.get_job(job_id).status is JobStatus.PENDING_APPROVAL
    assert sender.edits == []


async def test_card_refresh_covers_recent_needs_you_and_failed_jobs_and_the_counter_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = MutableClock(datetime(2026, 12, 1, 8, 0, tzinfo=UTC))
    gw, sender, store = gateway(clock=clock)
    needs_human_job(store, message_id=81)
    clock.moment += timedelta(days=UNFINISHED_CARD_REFRESH_DAYS, minutes=1)
    recent = needs_human_job(store, message_id=82)
    needs_human_job(store, message_id=83)
    failed = failed_job(store, message_id=84)
    counter_refreshes: list[None] = []
    refresh_counter = gw.refresh_counter

    async def counting_refresh() -> None:
        counter_refreshes.append(None)
        await refresh_counter()

    monkeypatch.setattr(gw, "refresh_counter", counting_refresh)

    await gw.refresh_unfinished_cards()

    card_edits = [edit for edit in sender.edits if edit.message_id in (81, 82, 83, 84)]
    assert [edit.message_id for edit in card_edits] == [82, 83, 84]
    assert card_edits[0].rows[0] == [
        Button("✅ I applied it", f"applied:{recent}", style="success")
    ]
    assert card_edits[2].rows[0] == [
        Button("✅ I applied it", f"applied:{failed}", style="success"),
        Button("🔁 Retry", f"retry:{failed}"),
    ]
    assert len(counter_refreshes) == 1


async def test_retry_requeues_a_failed_job_and_shows_it_queued() -> None:
    gw, sender, store = gateway()
    job_id = failed_job(store)
    store.set_setting(Setting.CONSECUTIVE_FAILURES, "2")

    answers = await press(gw, f"retry:{job_id}", USER_ID, CHAT_ID)

    assert answers == ["🔁 Queued again. I'll retry within your active hours."]
    job = store.get_job(job_id)
    assert (job.status, job.status_reason) == (JobStatus.APPROVED, "retry requested by you")
    assert store.get_setting(Setting.CONSECUTIVE_FAILURES) == "2"
    card = sender.edits[0]
    assert card.message_id == 42
    assert card.text.splitlines()[0] == "<b>👍 Queued — I'll apply within your active hours</b>"
    assert card.rows == [[OPEN_BUTTON]]
    counter = next(m for m in sender.sent if m.text.startswith("📊"))
    assert "👍 1 queued" in counter.text


async def test_retry_on_a_job_that_is_no_longer_failed_does_nothing() -> None:
    gw, sender, store = gateway()
    job_id = needs_human_job(store)
    answers = await press(gw, f"retry:{job_id}", USER_ID, CHAT_ID)
    assert answers == ["Nothing to do. Its status is now: needs you."]
    assert store.get_job(job_id).status is JobStatus.NEEDS_HUMAN
    assert sender.edits == []


async def test_retry_from_an_unauthorised_sender_changes_nothing() -> None:
    gw, sender, store = gateway()
    job_id = failed_job(store)
    assert await press(gw, f"retry:{job_id}", 1, CHAT_ID) == [None]
    assert store.get_job(job_id).status is JobStatus.FAILED
    assert sender.edits == []


@pytest.mark.parametrize("data", ["retry:999", "retry:abc", "retry:"])
async def test_retry_for_an_unknown_job_says_so(data: str) -> None:
    gw, _, _ = gateway()
    assert await press(gw, data, USER_ID, CHAT_ID) == ["I can't find that job."]


@pytest.mark.parametrize("data", ["applied:999", "applied:abc", "applied:"])
async def test_i_applied_it_for_an_unknown_job_says_so(data: str) -> None:
    gw, _, _ = gateway()
    assert await press(gw, data, USER_ID, CHAT_ID) == ["I can't find that job."]


# ---- card updates and replies ----------------------------------------------------------------


async def test_status_change_edits_the_card_and_replies_to_it() -> None:
    gw, sender, _ = gateway()
    job = job_record(
        status=JobStatus.NEEDS_HUMAN, status_reason="a question", telegram_message_id=42
    )
    await gw.update_card(job, "Needs you: Senior Backend Engineer")
    edit = sender.edits[0]
    assert (edit.message_id, edit.html) == (42, True)
    assert edit.rows == [[Button("✅ I applied it", "applied:1", style="success")], [OPEN_BUTTON]]
    assert edit.text.splitlines()[0] == "<b>🙋 Needs you — a question</b>"
    reply = sender.sent[0]
    assert (reply.text, reply.reply_to, reply.silent, reply.html) == (
        "Needs you: Senior Backend Engineer",
        42,
        False,
        False,
    )


async def test_silent_reply_flag_is_passed_on() -> None:
    gw, sender, _ = gateway()
    await gw.update_card(job_record(telegram_message_id=42), "Applied: x", silent=True)
    assert (sender.sent[0].reply_to, sender.sent[0].silent) == (42, True)


async def test_job_without_a_card_gets_a_normal_message() -> None:
    gw, sender, _ = gateway()
    await gw.update_card(job_record(telegram_message_id=None), "Applied: x", silent=True)
    assert sender.edits == []
    assert (sender.sent[0].text, sender.sent[0].reply_to) == ("Applied: x", None)


async def test_a_failed_card_edit_is_logged_and_the_reply_still_goes_out(
    caplog: pytest.LogCaptureFixture,
) -> None:
    gw, sender, _ = gateway()
    sender.fail_edits = True
    caplog.set_level(logging.WARNING)
    await gw.update_card(job_record(id=3, telegram_message_id=42), "Applied: x")
    assert "job 3: could not update the approval card" in caplog.text
    assert sender.sent[0].text == "Applied: x"


async def test_telegram_down_never_raises_from_a_card_update() -> None:
    gw, sender, _ = gateway()
    sender.fail = True
    await gw.update_card(job_record(telegram_message_id=42), "Applied: x")


async def test_questions_are_replies_to_the_job_card() -> None:
    gw, sender, _ = gateway()
    await gw.ask(
        job_record(telegram_message_id=42), Question("Degree?", QuestionKind.TEXT), None, 0.01
    )
    assert sender.sent[0].reply_to == 42
    await gw.ask(job_record(), Question("Degree?", QuestionKind.TEXT), None, 0.01)
    assert sender.sent[1].reply_to is None


# ---- pinned counter --------------------------------------------------------------------------

COUNTER_TODAY = (
    "📊 Today 8 Dec — ✅ 0 applied · 🟡 0 waiting for you · 👍 0 queued · "
    "🙋 0 need you · ❌ 0 failed"
)


async def test_counter_is_sent_silently_pinned_and_remembered() -> None:
    gw, sender, store = gateway()
    await gw.refresh_counter()
    counter = sender.sent[0]
    assert (counter.text, counter.silent, counter.html) == (COUNTER_TODAY, True, False)
    assert sender.pins == [counter.message_id]
    assert store.get_setting(Setting.COUNTER_MESSAGE_ID) == str(counter.message_id)
    assert store.get_setting(Setting.COUNTER_DAY) == "2026-12-08"


async def test_counter_is_edited_only_when_its_text_changes() -> None:
    gw, sender, store = gateway()
    await gw.refresh_counter()
    await gw.refresh_counter()
    assert sender.edits == []
    pending_job(store)
    await gw.refresh_counter()
    await gw.refresh_counter()
    assert [edit.message_id for edit in sender.edits] == [sender.sent[0].message_id]
    assert "🟡 1 waiting for you" in sender.edits[0].text
    assert len(sender.sent) == 1
    assert len(sender.pins) == 1


async def test_counter_counts_today_and_the_open_queue() -> None:
    clock = MutableClock(datetime(2026, 12, 8, 8, 32, tzinfo=UTC))
    gw, sender, store = gateway(clock=clock)
    for key, status in enumerate(
        (
            JobStatus.APPLIED,
            JobStatus.PENDING_APPROVAL,
            JobStatus.PENDING_APPROVAL,
            JobStatus.APPROVED,
            JobStatus.NEEDS_HUMAN,
            JobStatus.FAILED,
        ),
        start=1,
    ):
        job_at(store, status, str(key))
    await gw.refresh_counter()
    assert sender.sent[0].text == (
        "📊 Today 8 Dec — ✅ 1 applied · 🟡 2 waiting for you · 👍 1 queued · "
        "🙋 1 need you · ❌ 1 failed"
    )


async def test_counter_starts_a_new_pinned_message_each_local_day() -> None:
    clock = MutableClock(datetime(2026, 12, 8, 8, 32, tzinfo=UTC))
    gw, sender, store = gateway(clock=clock)
    await gw.refresh_counter()
    clock.moment += timedelta(hours=18)  # 02:02 IST on 9 Dec
    await gw.refresh_counter()
    assert [m.text.split(" — ")[0] for m in sender.sent] == ["📊 Today 8 Dec", "📊 Today 9 Dec"]
    assert sender.pins == [1, 2]
    assert store.get_setting(Setting.COUNTER_MESSAGE_ID) == "2"
    assert store.get_setting(Setting.COUNTER_DAY) == "2026-12-09"


async def test_counter_failures_are_logged_and_never_raised(
    caplog: pytest.LogCaptureFixture,
) -> None:
    gw, sender, store = gateway()
    caplog.set_level(logging.WARNING)
    sender.fail = True
    await gw.refresh_counter()
    assert "could not update the pinned counter" in caplog.text
    assert store.get_setting(Setting.COUNTER_MESSAGE_ID) is None
    sender.fail = False
    sender.fail_pins = True
    await gw.refresh_counter()
    assert len(sender.sent) == 1
    assert store.get_setting(Setting.COUNTER_MESSAGE_ID) == "1"


# ---- commands --------------------------------------------------------------------------------


def job_at(store: Store, status: JobStatus, key: str) -> int:
    job_id = store.add_job(new_job(portal_job_id=key, title=f"Role {key}"))
    store.record_score(
        job_id, final_score=80, track="Backend", fits=[], mismatches=[], not_stated=[], verdict=""
    )
    store.mark_approval_sent(job_id, 100 + int(key))
    path = {
        JobStatus.PENDING_APPROVAL: [],
        JobStatus.APPROVED: [JobStatus.APPROVED],
        JobStatus.APPLYING: [JobStatus.APPROVED, JobStatus.APPLYING],
        JobStatus.APPLIED: [JobStatus.APPROVED, JobStatus.APPLYING],
        JobStatus.NEEDS_HUMAN: [JobStatus.APPROVED, JobStatus.APPLYING, JobStatus.NEEDS_HUMAN],
        JobStatus.FAILED: [JobStatus.APPROVED, JobStatus.APPLYING, JobStatus.FAILED],
    }[status]
    for step in path:
        store.transition(job_id, step)
    if status is JobStatus.APPLIED:
        store.mark_applied(job_id, date(2026, 12, 8))
    return job_id


class FakeMessage:
    def __init__(self) -> None:
        self.replies: list[tuple[str, dict[str, Any]]] = []

    async def reply_text(self, text: str, **options: Any) -> None:
        self.replies.append((text, options))


def command_handlers(gw: TelegramGateway, status: Any = stub_status) -> dict[str, CommandHandler]:
    application = FakeApplication()
    register_handlers(application, gw, status)  # type: ignore[arg-type]
    return {
        next(iter(handler.commands)): handler
        for handler in application.handlers
        if isinstance(handler, CommandHandler)
    }


async def run_command(handlers: dict[str, CommandHandler], name: str) -> tuple[str, dict[str, Any]]:
    message = FakeMessage()
    await handlers[name].callback(SimpleNamespace(effective_message=message), None)  # type: ignore[arg-type]
    assert len(message.replies) == 1
    return message.replies[0]


def test_commands_are_registered_for_the_owner_only() -> None:
    gw, _, _ = gateway()
    handlers = command_handlers(gw)
    assert set(handlers) == {"pending", "today", "status"}
    assert [command.command for command in BOT_COMMANDS] == ["pending", "today", "status"]
    for handler in handlers.values():
        accept = handler.filters
        assert accept.check_update(make_update(CHAT_ID, USER_ID))
        assert not accept.check_update(make_update(CHAT_ID, 1))
        assert not accept.check_update(make_update(1, USER_ID))
        assert not accept.check_update(make_update(CHAT_ID, USER_ID, chat_type="group"))
        assert not accept.check_update(make_update(CHAT_ID, USER_ID, edited=True))


async def test_pending_lists_jobs_waiting_for_approval() -> None:
    gw, _, store = gateway()
    job_at(store, JobStatus.PENDING_APPROVAL, "1")
    job_at(store, JobStatus.APPROVED, "2")
    text, options = await run_command(command_handlers(gw), "pending")
    assert text == "🟡 Role 1 at Acme Corp — waiting for you"
    assert options["parse_mode"] == "HTML"
    assert options["link_preview_options"].is_disabled


async def test_pending_says_so_when_nothing_waits() -> None:
    gw, _, _ = gateway()
    text, _ = await run_command(command_handlers(gw), "pending")
    assert text == "Nothing is waiting for you right now."


async def test_today_has_one_status_line_per_job_touched_today() -> None:
    clock = MutableClock(datetime(2026, 12, 7, 8, 0, tzinfo=UTC))
    gw, _, store = gateway(clock=clock)
    job_at(store, JobStatus.PENDING_APPROVAL, "9")  # touched yesterday
    clock.moment = datetime(2026, 12, 8, 8, 32, tzinfo=UTC)
    for key, status in enumerate(
        (
            JobStatus.APPLIED,
            JobStatus.APPROVED,
            JobStatus.APPLYING,
            JobStatus.NEEDS_HUMAN,
            JobStatus.FAILED,
            JobStatus.PENDING_APPROVAL,
        ),
        start=1,
    ):
        job_at(store, status, str(key))
    text, _ = await run_command(command_handlers(gw), "today")
    assert text.splitlines() == [
        "✅ Role 1 at Acme Corp — applied",
        "👍 Role 2 at Acme Corp — queued",
        "⏳ Role 3 at Acme Corp — applying now",
        "🙋 Role 4 at Acme Corp — needs you",
        "❌ Role 5 at Acme Corp — failed",
        "🟡 Role 6 at Acme Corp — waiting for you",
    ]


async def test_today_is_clipped_like_the_digest_and_escaped() -> None:
    gw, _, store = gateway()
    for key in range(1, 13):
        job_at(store, JobStatus.PENDING_APPROVAL, str(key))
    store.add_job(new_job(portal_job_id="99", title="<b>x</b>"))
    text, _ = await run_command(command_handlers(gw), "today")
    assert len(text.splitlines()) == 11
    assert text.splitlines()[-1].startswith("... and 2 more")


async def test_today_escapes_page_text() -> None:
    gw, _, store = gateway()
    job_id = store.add_job(new_job(portal_job_id="1", title="<i>R&D</i>"))
    store.record_score(
        job_id, final_score=80, track="t", fits=[], mismatches=[], not_stated=[], verdict=""
    )
    store.mark_approval_sent(job_id, 5)
    text, _ = await run_command(command_handlers(gw), "today")
    assert text == "🟡 &lt;i&gt;R&amp;D&lt;/i&gt; at Acme Corp — waiting for you"


async def test_today_says_so_when_nothing_happened() -> None:
    gw, _, _ = gateway()
    text, _ = await run_command(command_handlers(gw), "today")
    assert text == "No job activity yet today."


async def test_status_replies_with_the_shared_status_report_escaped() -> None:
    gw, _, _ = gateway()
    handlers = command_handlers(gw, lambda: "paused: <captcha> & more\napplied today: 1 / 15")
    text, _ = await run_command(handlers, "status")
    assert text == "paused: &lt;captcha&gt; &amp; more\napplied today: 1 / 15"


# ---- the real sender -------------------------------------------------------------------------


class RecordingBot:
    def __init__(self, edit_error: Exception | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.edit_error = edit_error

    async def send_message(self, **options: Any) -> SimpleNamespace:
        self.calls.append(("send", options))
        return SimpleNamespace(message_id=11)

    async def edit_message_text(self, **options: Any) -> None:
        self.calls.append(("edit", options))
        if self.edit_error is not None:
            raise self.edit_error

    async def pin_chat_message(self, **options: Any) -> None:
        self.calls.append(("pin", options))

    async def set_my_commands(self, commands: Any, scope: Any = None) -> None:
        self.calls.append(("commands", {"commands": commands, "scope": scope}))


def ptb_sender(bot: RecordingBot) -> PtbSender:
    return PtbSender(bot, CHAT_ID)  # type: ignore[arg-type]


async def test_ptb_sender_sends_html_with_styled_buttons_as_a_silent_reply() -> None:
    bot = RecordingBot()
    rows = [
        [Button("Approve", "approve:9", style="success"), Button("Skip", "skip:9", style="danger")],
        [OPEN_BUTTON],
    ]
    assert await ptb_sender(bot).send("hi", rows, reply_to=42, silent=True, html=True) == 11
    _, options = bot.calls[0]
    assert options["chat_id"] == CHAT_ID
    assert options["parse_mode"] == "HTML"
    assert options["disable_notification"] is True
    assert options["link_preview_options"].is_disabled
    assert options["reply_parameters"].message_id == 42
    assert options["reply_parameters"].allow_sending_without_reply is True
    approve, skip = options["reply_markup"].inline_keyboard[0]
    assert (approve.callback_data, approve.style) == ("approve:9", "success")
    assert (skip.callback_data, skip.style) == ("skip:9", "danger")
    assert options["reply_markup"].inline_keyboard[1][0].url == OPEN_BUTTON.url


async def test_ptb_sender_plain_send_has_no_parse_mode_reply_or_keyboard() -> None:
    bot = RecordingBot()
    await ptb_sender(bot).send("hi")
    _, options = bot.calls[0]
    assert options["parse_mode"] is None
    assert options["reply_parameters"] is None
    assert options["reply_markup"] is None
    assert options["disable_notification"] is False


async def test_ptb_sender_edit_keeps_the_given_buttons() -> None:
    bot = RecordingBot()
    await ptb_sender(bot).edit(42, "card", [[OPEN_BUTTON]], html=True)
    _, options = bot.calls[0]
    assert (options["message_id"], options["parse_mode"]) == (42, "HTML")
    assert options["reply_markup"].inline_keyboard[0][0].url == OPEN_BUTTON.url


async def test_ptb_sender_treats_not_modified_as_success() -> None:
    error = BadRequest(
        "Message is not modified: specified new message content and reply markup are "
        "exactly the same as a current content and reply markup of the message"
    )
    await ptb_sender(RecordingBot(edit_error=error)).edit(42, "card")


@pytest.mark.parametrize(
    "error", [BadRequest("Message to edit not found"), NetworkError("offline")]
)
async def test_ptb_sender_reports_other_edit_errors_as_unavailable(error: Exception) -> None:
    with pytest.raises(TelegramUnavailable):
        await ptb_sender(RecordingBot(edit_error=error)).edit(42, "card")


async def test_ptb_sender_pins_silently() -> None:
    bot = RecordingBot()
    await ptb_sender(bot).pin(11)
    assert bot.calls == [
        ("pin", {"chat_id": CHAT_ID, "message_id": 11, "disable_notification": True})
    ]


async def test_commands_are_registered_for_the_linked_chat_only() -> None:
    bot = RecordingBot()
    await register_bot_commands(bot, CHAT_ID)  # type: ignore[arg-type]
    _, options = bot.calls[0]
    assert options["scope"].chat_id == CHAT_ID
    assert [command.command for command in options["commands"]] == ["pending", "today", "status"]


class FakeBot:
    def __init__(self, batches: list[list[Update]], error: Exception | None = None) -> None:
        self.batches = batches
        self.error = error
        self.offsets: list[int | None] = []
        self.timeouts: list[int] = []

    async def get_updates(self, offset: int | None = None, **kwargs: int) -> list[Update]:
        if self.error is not None:
            raise self.error
        self.offsets.append(offset)
        self.timeouts.append(kwargs.get("timeout", 0))
        return self.batches.pop(0) if self.batches else []


async def test_wait_for_link_picks_first_private_message() -> None:
    bot = FakeBot([[make_update(1, 2, "group", 10), make_update(CHAT_ID, USER_ID, update_id=11)]])
    candidate = await wait_for_link(bot, timeout_seconds=5, poll_seconds=0)  # type: ignore[arg-type]
    assert candidate is not None
    assert (candidate.chat_id, candidate.user_id, candidate.first_name) == (
        CHAT_ID,
        USER_ID,
        "Tester",
    )
    assert bot.offsets[-1] == 12


async def test_wait_for_link_never_polls_longer_than_the_time_left() -> None:
    bot = FakeBot([])
    assert await wait_for_link(bot, timeout_seconds=0.2, poll_seconds=20) is None  # type: ignore[arg-type]
    assert bot.timeouts
    assert max(bot.timeouts) <= 1


async def test_wait_for_link_reports_telegram_errors_as_unavailable() -> None:
    bot = FakeBot([], error=NetworkError("offline"))
    with pytest.raises(TelegramUnavailable):
        await wait_for_link(bot, timeout_seconds=5, poll_seconds=0)  # type: ignore[arg-type]


def test_card_shows_each_eligibility_check_after_the_experience_line() -> None:
    job = job_record(
        status=JobStatus.PENDING_APPROVAL,
        final_score=82,
        track="Backend",
        eligibility_checks=("Degree: B.Tech in CSE or IT only", "⚠️ Bond: 24 months, <Rs 2 lakh>"),
    )
    lines = card_text(job).splitlines()
    experience = next(n for n, line in enumerate(lines) if line.startswith("Experience: "))
    assert lines[experience + 1 : experience + 3] == [
        "Check: Degree: B.Tech in CSE or IT only",
        "Check: ⚠️ Bond: 24 months, &lt;Rs 2 lakh&gt;",
    ]


def test_card_without_eligibility_checks_has_no_check_lines() -> None:
    assert "\nCheck: " not in card_text(job_record(final_score=82))


def test_card_drops_eligibility_checks_that_would_pass_the_telegram_limit() -> None:
    job = job_record(
        status=JobStatus.PENDING_APPROVAL,
        final_score=80,
        eligibility_checks=tuple(f"check {n} " + "&" * 120 for n in range(60)),
    )
    text = card_text(job)
    assert len(text) <= MAX_CARD_CHARS
    assert "Check: check 0 " in text
    assert "check 59 " not in text
    assert text.endswith("Updated 14:02")
