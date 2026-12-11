import asyncio
import logging
import random
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, cast
from zoneinfo import ZoneInfo

import pytest
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page

from apply_sathi.answering import AnswerResolver, question_key
from apply_sathi.browser import TargetClosedError
from apply_sathi.claude.backend import (
    ClaudeAuthError,
    ClaudeInvalidOutput,
    ClaudeRefused,
    ClaudeTransient,
    ClaudeUsageLimited,
)
from apply_sathi.config import AppConfig
from apply_sathi.daemon import MAX_APPLY_ATTEMPTS, MAX_QUESTIONS_PER_APPLY, Daemon
from apply_sathi.eligibility import NO_ELIGIBILITY_RULES
from apply_sathi.portals.base import (
    ApplyStartOutcome,
    ApplyType,
    BlockKind,
    JobCard,
    JobDetail,
    OffSiteNavigation,
    PageLayoutChanged,
    PortalBlocked,
    Question,
    QuestionChanged,
    QuestionKind,
    SaveCovered,
    TakenOverInBrowser,
    UnsupportedQuestion,
    encode_choices,
)
from apply_sathi.salary import SalaryRange
from apply_sathi.scoring import Scorer
from apply_sathi.store import JobStatus, Setting, Store
from apply_sathi.telegram_bot import Button, TelegramGateway
from fakes import EditedMessage, FakeSender, ScriptedBackend, SentMessage, new_job

IST = ZoneInfo("Asia/Kolkata")
BASE = "https://www.naukri.com/job-listings-role"


def ist(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 8, hour, minute, tzinfo=IST)


def card(job_id: str, title: str = "Senior Backend Engineer") -> JobCard:
    return JobCard(
        portal_job_id=job_id,
        url=f"{BASE}-{job_id}",
        title=title,
        company="Acme Corp",
        location="Hyderabad",
        experience_text="5-10 Yrs",
        salary_text="",
    )


def detail(
    job_card: JobCard,
    apply_type: ApplyType = ApplyType.EASY,
    *,
    description: str = "Build Python APIs.",
) -> JobDetail:
    return JobDetail(
        card=job_card,
        description=description,
        employment_text="Full Time, Permanent",
        apply_type=apply_type,
    )


def eligibility(**rules: object) -> dict[str, Any]:
    return NO_ELIGIBILITY_RULES.model_dump() | rules


def fit(score: int, rules: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "eligibility": rules or eligibility(),
        "score": score,
        "track": "Senior backend engineer",
        "fits": ["Stack: Python, on your profile"],
        "mismatches": [],
        "not_stated": [],
        "verdict": "Python role that matches your stack",
    }


@dataclass
class FakePortal:
    cards: list[JobCard] = field(default_factory=list)
    details: dict[str, JobDetail] = field(default_factory=dict)
    questions: list[Question] = field(default_factory=list)
    start: ApplyStartOutcome = ApplyStartOutcome.QUESTIONS
    confirm: bool = True
    get_job_error: Exception | None = None
    search_error: Exception | None = None
    start_error: Exception | None = None
    question_error: Exception | None = None
    answer_error: Exception | None = None
    abandon_error: Exception | None = None
    name: str = "naukri"
    login_url: str = "https://www.naukri.com/nlogin/login"
    search_selectors: dict[str, str] = field(default_factory=dict)
    job_selectors: dict[str, str] = field(default_factory=dict)
    can_inspect_apply_form: bool = False
    apply_form_selectors: dict[str, str] = field(default_factory=dict)
    logged_in: bool = True
    searches: int = 0
    searched_urls: list[str] = field(default_factory=list)
    opened: list[str] = field(default_factory=list)
    answers: list[tuple[str, str]] = field(default_factory=list)
    uploads: list[Path] = field(default_factory=list)
    abandoned: bool = False
    # Set by a test to act as the owner answering the open question in the browser.
    moved_on_in_browser: asyncio.Event = field(default_factory=asyncio.Event)
    watch_error: Exception | None = None
    # Questions the owner answers in the browser just before the bot acts on them.
    taken_over_before_acting: set[str] = field(default_factory=set)
    # The read (1 for the first) that finds the owner has changed the form in the browser.
    taken_over_on_read: int | None = None
    # Questions Naukri replaces (a nudge, say) while the bot waits for an answer.
    changed_before_acting: set[str] = field(default_factory=set)
    watches: int = 0
    watches_cancelled: int = 0
    reads: int = 0
    # What the panel ends with after a takeover: True once the success message shows.
    takeover_result: bool = True
    takeover_result_error: Exception | None = None
    confirm_error: Exception | None = None
    confirm_calls: int = 0
    takeover_waits: list[float] = field(default_factory=list)
    submit_error: Exception | None = None
    # The apply steps in the order the daemon took them: "answer", "submit", "confirm".
    steps: list[str] = field(default_factory=list)

    async def is_logged_in(self, page: Page) -> bool:
        return self.logged_in

    async def detect_block(self, page: Page) -> BlockKind | None:
        return None

    def search_url(self, url: str, salary: SalaryRange) -> str:
        return f"{url}?salary={salary.min:g}-{salary.max:g}"

    def search_url_problems(self, urls: Sequence[str]) -> list[str]:
        return []

    async def search(self, page: Page, url: str, max_pages: int) -> list[JobCard]:
        self.searches += 1
        self.searched_urls.append(url)
        if self.search_error:
            raise self.search_error
        return list(self.cards)

    async def get_job(self, page: Page, job_card: JobCard) -> JobDetail:
        self.opened.append(job_card.portal_job_id)
        if self.get_job_error:
            raise self.get_job_error
        return self.details[job_card.portal_job_id]

    async def start_apply(self, page: Page) -> ApplyStartOutcome:
        if self.start_error:
            raise self.start_error
        return self.start

    async def read_question(self, page: Page) -> Question | None:
        self.reads += 1
        if self.reads == self.taken_over_on_read:
            raise TakenOverInBrowser("the owner changed the form in the browser")
        if self.question_error:
            raise self.question_error
        return self.questions.pop(0) if self.questions else None

    def _check_still_on_screen(self, question: Question) -> None:
        if question.text in self.taken_over_before_acting:
            raise TakenOverInBrowser("the owner answered the question in the browser")
        if question.text in self.changed_before_acting:
            raise QuestionChanged("the question on screen changed")

    async def answer_question(self, page: Page, question: Question, answer: str) -> None:
        self._check_still_on_screen(question)
        if self.answer_error:
            raise self.answer_error
        self.answers.append((question.text, answer))
        self.steps.append("answer")

    async def upload_file(self, page: Page, question: Question, path: Path) -> None:
        self._check_still_on_screen(question)
        self.uploads.append(path)

    async def watch_for_takeover(self, page: Page) -> None:
        self.watches += 1
        try:
            if self.watch_error:
                raise self.watch_error
            await self.moved_on_in_browser.wait()
        except asyncio.CancelledError:
            self.watches_cancelled += 1
            raise
        self.moved_on_in_browser.clear()

    async def wait_for_takeover_result(self, page: Page, timeout_seconds: float) -> bool:
        self.takeover_waits.append(timeout_seconds)
        if self.takeover_result_error:
            raise self.takeover_result_error
        return self.takeover_result

    async def submit_application(self, page: Page) -> None:
        self.steps.append("submit")
        if self.submit_error:
            raise self.submit_error

    async def confirm_applied(self, page: Page) -> bool:
        self.steps.append("confirm")
        self.confirm_calls += 1
        if self.confirm_error:
            raise self.confirm_error
        return self.confirm

    async def abandon_apply(self, page: Page) -> None:
        self.abandoned = True
        if self.abandon_error:
            raise self.abandon_error


class Clock:
    def __init__(self, moment: datetime) -> None:
        self.moment = moment

    def __call__(self) -> datetime:
        return self.moment

    def advance(self, **delta: float) -> None:
        self.moment += timedelta(**delta)


@dataclass
class Harness:
    daemon: Daemon
    store: Store
    portal: FakePortal
    claude: ScriptedBackend
    sender: FakeSender
    clock: Clock
    screenshots: list[str]
    gateway: TelegramGateway


def tweak(config: AppConfig, section: str, **values: object) -> AppConfig:
    search = config.search
    updated = getattr(search, section).model_copy(update=values)
    return config.model_copy(update={"search": search.model_copy(update={section: updated})})


def with_facts(config: AppConfig, **values: object) -> AppConfig:
    profile = config.profile
    facts = profile.facts.model_copy(update=values)
    return config.model_copy(update={"profile": profile.model_copy(update={"facts": facts})})


MIDDAY = ist(11, 30)


def with_portal_cap(config: AppConfig, cap: int) -> AppConfig:
    portal = config.search.portals["naukri"].model_copy(update={"daily_apply_cap": cap})
    search = config.search.model_copy(update={"portals": {"naukri": portal}})
    return config.model_copy(update={"search": search})


def as_internshala(config: AppConfig) -> AppConfig:
    """The config with its Naukri settings under the name internshala instead."""
    portals = {"internshala": config.search.portals["naukri"]}
    search = config.search.model_copy(update={"portals": portals})
    return config.model_copy(update={"search": search})


def harness(
    config: AppConfig,
    portal: FakePortal,
    at: datetime = MIDDAY,
    *,
    reply_timeout_seconds: float = 0.01,
    store: Store | None = None,
    resume_text: str = "Resume text for tests",
) -> Harness:
    """`store` defaults to a fresh in-memory one; pass a profile's on-disk store to use it."""
    clock = Clock(at)
    store = store if store is not None else Store.in_memory(clock)
    sender = FakeSender()
    gateway = TelegramGateway(sender, store, chat_id=5, user_id=7, timezone=IST, clock=clock)
    claude = ScriptedBackend()
    resolver = AnswerResolver(
        store=store,
        profile=config.profile,
        backend=claude,
        answer_model="claude-sonnet-5-5",
        resume_path=config.path(config.profile.resume_path),
        human=gateway,
        reply_timeout_seconds=reply_timeout_seconds,
        confirm_claude_answers=True,
    )
    screenshots: list[str] = []

    async def save_screenshot(label: str) -> Path | None:
        screenshots.append(label)
        return None

    daemon = Daemon(
        config=config,
        store=store,
        scorer=Scorer.from_config(claude, config, resume_text),
        resolver=resolver,
        gateway=gateway,
        portals={portal.name: portal},
        page=cast(Page, object()),
        save_screenshot=save_screenshot,
        clock=clock,
        rng=random.Random(1),
    )
    return Harness(daemon, store, portal, claude, sender, clock, screenshots, gateway)


def sent_texts(h: Harness) -> list[str]:
    return [message.text for message in h.sender.sent]


def alerts(h: Harness) -> list[SentMessage]:
    """Everything sent except the pinned daily counter."""
    return [message for message in h.sender.sent if not message.text.startswith("📊")]


def approved_job(store: Store, job_id: str = "101", portal: str = "naukri") -> int:
    record_id = store.add_job(new_job(portal=portal, portal_job_id=job_id, url=f"{BASE}-{job_id}"))
    store.record_score(
        record_id, final_score=85, track="none", fits=[], mismatches=[], not_stated=[], verdict=""
    )
    store.transition(record_id, JobStatus.APPROVED)
    return record_id


CARD_ID = 77


def approved_job_with_card(store: Store, job_id: str = "101") -> int:
    record_id = store.add_job(new_job(portal_job_id=job_id, url=f"{BASE}-{job_id}"))
    store.record_score(
        record_id, final_score=85, track="none", fits=[], mismatches=[], not_stated=[], verdict=""
    )
    store.mark_approval_sent(record_id, CARD_ID)
    store.transition(record_id, JobStatus.APPROVED)
    return record_id


def card_edits(h: Harness) -> list[EditedMessage]:
    return [edit for edit in h.sender.edits if edit.message_id == CARD_ID]


def card_headers(h: Harness) -> list[str]:
    return [edit.text.splitlines()[0] for edit in card_edits(h)]


def statuses(store: Store) -> dict[str, JobStatus]:
    found: dict[str, JobStatus] = {}
    for status in JobStatus:
        for job in store.jobs_with_status(status):
            found[job.portal_job_id] = status
    return found


# ---- search and scoring ----------------------------------------------------------------------


async def test_a_job_asking_for_a_fee_is_skipped_before_claude(app_config: AppConfig) -> None:
    job_card = card("1")
    description = "Pay a registration fee of Rs 499 before the interview."
    portal = FakePortal(cards=[job_card], details={"1": detail(job_card, description=description)})
    h = harness(app_config, portal)

    await h.daemon.search_and_score()

    assert statuses(h.store) == {"1": JobStatus.SKIPPED_FILTERED}
    assert h.store.get_job(1).status_reason == "asks for a fee"
    assert h.claude.requests == []


async def test_a_job_asking_far_more_experience_is_skipped_from_its_card(
    app_config: AppConfig,
) -> None:
    far = replace(card("1"), experience_text="9-14 Yrs")
    portal = FakePortal(cards=[far], details={"1": detail(far)})
    h = harness(app_config, portal)

    await h.daemon.search_and_score()

    assert statuses(h.store) == {"1": JobStatus.SKIPPED_FILTERED}
    assert h.store.get_job(1).status_reason == "asks 9+ years (you have 5)"
    assert portal.opened == []


async def test_search_opens_the_url_with_the_salary_range(app_config: AppConfig) -> None:
    portal = FakePortal()
    h = harness(app_config, portal)

    await h.daemon.search_and_score()

    assert portal.searched_urls == ["https://www.naukri.com/python-jobs-in-hyderabad?salary=15-50"]


async def test_search_filters_scores_and_asks_for_approval(app_config: AppConfig) -> None:
    good, junior, external, weak = card("1"), card("2", "Junior Developer"), card("3"), card("4")
    portal = FakePortal(
        cards=[good, junior, external, weak],
        details={"1": detail(good), "3": detail(external, ApplyType.EXTERNAL), "4": detail(weak)},
    )
    h = harness(app_config, portal)
    h.claude.queue(fit(80), fit(85), fit(40))

    await h.daemon.search_and_score()

    assert portal.opened == ["1", "3", "4"]
    assert statuses(h.store) == {
        "1": JobStatus.PENDING_APPROVAL,
        "2": JobStatus.SKIPPED_FILTERED,
        "3": JobStatus.SKIPPED_EXTERNAL,
        "4": JobStatus.SKIPPED_LOW_FIT,
    }
    assert [request.model for request in h.claude.requests] == [
        "claude-haiku-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
    ]
    card_message = h.sender.sent[0]
    assert "Senior Backend Engineer" in card_message.text
    assert "\nPython role that matches your stack\n" in card_message.text
    assert "• Stack: Python, on your profile" in card_message.text
    assert card_message.rows[0][0].data.startswith("approve:")
    assert card_message.html
    counter = h.sender.sent[1]
    assert "🟡 1 waiting for you" in counter.text
    assert counter.silent
    assert h.sender.pins == [counter.message_id]


FEE_DESCRIPTION = "Build Python APIs. Candidates must deposit Rs 5000 before onboarding."
FEE_RULES = eligibility(fee_requested={"quote": "must deposit Rs 5000"})


def one_job_portal(description: str) -> FakePortal:
    job_card = card("1")
    return FakePortal(cards=[job_card], details={"1": detail(job_card, description=description)})


async def test_eligibility_skip_comes_from_the_final_scoring_call(app_config: AppConfig) -> None:
    portal = one_job_portal("Build Python APIs. No active backlogs allowed.")
    h = harness(with_facts(app_config, active_backlogs=2), portal)
    no_backlogs = eligibility(
        max_active_backlogs={"quote": "No active backlogs allowed", "value": 0}
    )
    h.claude.queue(fit(80), fit(85, no_backlogs))

    await h.daemon.search_and_score()

    job = h.store.get_job(1)
    assert job.status is JobStatus.SKIPPED_FILTERED
    assert job.status_reason == "allows 0 active backlogs (you have 2)"
    assert job.final_score is None


async def test_a_shortlisted_job_ignores_the_first_pass_eligibility(
    app_config: AppConfig,
) -> None:
    h = harness(app_config, one_job_portal(FEE_DESCRIPTION))
    h.claude.queue(fit(80, FEE_RULES), fit(85))

    await h.daemon.search_and_score()

    assert statuses(h.store) == {"1": JobStatus.PENDING_APPROVAL}


async def test_a_first_pass_only_job_uses_its_own_eligibility(app_config: AppConfig) -> None:
    h = harness(app_config, one_job_portal(FEE_DESCRIPTION))
    h.claude.queue(fit(40, FEE_RULES))

    await h.daemon.search_and_score()

    job = h.store.get_job(1)
    assert job.status is JobStatus.SKIPPED_FILTERED
    assert job.status_reason == "asks for a fee"


async def test_an_eligibility_item_not_quoted_from_the_job_is_ignored(
    app_config: AppConfig,
) -> None:
    h = harness(app_config, one_job_portal("Build Python APIs."))
    h.claude.queue(fit(80), fit(85, FEE_RULES))

    await h.daemon.search_and_score()

    assert statuses(h.store) == {"1": JobStatus.PENDING_APPROVAL}


async def test_eligibility_checks_are_stored_and_shown_on_the_card(app_config: AppConfig) -> None:
    h = harness(app_config, one_job_portal("Build Python APIs. A 24-month service bond applies."))
    bond = eligibility(bond={"quote": "24-month service bond", "months": 24, "penalty_text": None})
    h.claude.queue(fit(80), fit(85, bond))

    await h.daemon.search_and_score()

    job = h.store.get_job(1)
    assert job.status is JobStatus.PENDING_APPROVAL
    assert job.eligibility_checks == ("⚠️ Bond: 24 months",)
    assert "\nCheck: ⚠️ Bond: 24 months\n" in h.sender.sent[0].text


async def test_known_jobs_are_not_opened_or_scored_again(app_config: AppConfig) -> None:
    job_card = card("1")
    portal = FakePortal(cards=[job_card], details={"1": detail(job_card)})
    h = harness(app_config, portal)
    h.claude.queue(fit(30))
    await h.daemon.search_and_score()
    await h.daemon.search_and_score()
    assert portal.opened == ["1"]
    assert len(h.claude.requests) == 1


async def test_layout_change_on_one_job_page_skips_it_for_now(app_config: AppConfig) -> None:
    portal = FakePortal(cards=[card("1")], get_job_error=PageLayoutChanged("no description"))
    h = harness(app_config, portal)
    await h.daemon.search_and_score()
    assert statuses(h.store) == {}


async def test_off_site_job_is_stored_as_external_and_never_reopened(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(
        cards=[card("1")], get_job_error=OffSiteNavigation("left Naukri for host example.org")
    )
    h = harness(app_config, portal)
    await h.daemon.search_and_score()
    await h.daemon.search_and_score()
    assert statuses(h.store) == {"1": JobStatus.SKIPPED_EXTERNAL}
    assert h.store.get_job(1).status_reason == "redirects off Naukri"
    assert portal.opened == ["1"]


async def test_block_during_search_pauses(app_config: AppConfig) -> None:
    portal = FakePortal(
        cards=[card("1")], search_error=PortalBlocked(BlockKind.CAPTCHA, f"{BASE}-1")
    )
    h = harness(app_config, portal)
    await h.daemon.search_and_score()
    assert "captcha" in (h.daemon.paused_reason() or "")


async def test_invalid_scoring_output_skips_the_job(app_config: AppConfig) -> None:
    job_card = card("1")
    portal = FakePortal(cards=[job_card], details={"1": detail(job_card)})
    h = harness(app_config, portal)
    h.claude.queue(ClaudeInvalidOutput("truncated"))
    await h.daemon.search_and_score()
    assert statuses(h.store) == {"1": JobStatus.SKIPPED_LOW_FIT}


async def test_scoring_errors(app_config: AppConfig) -> None:
    cards = [card("1"), card("2"), card("3")]
    portal = FakePortal(cards=cards, details={c.portal_job_id: detail(c) for c in cards})
    h = harness(app_config, portal)
    h.claude.queue(ClaudeRefused("no"), ClaudeTransient("slow"), ClaudeUsageLimited("limit"))

    await h.daemon.search_and_score()

    assert statuses(h.store) == {
        "1": JobStatus.SKIPPED_LOW_FIT,
        "2": JobStatus.DISCOVERED,
        "3": JobStatus.DISCOVERED,
    }
    assert sum("usage limit" in text for text in sent_texts(h)) == 1
    h.claude.queue(ClaudeUsageLimited("limit"))
    await h.daemon.search_and_score()
    assert sum("usage limit" in text for text in sent_texts(h)) == 1


async def test_auth_error_pauses(app_config: AppConfig) -> None:
    job_card = card("1")
    portal = FakePortal(cards=[job_card], details={"1": detail(job_card)})
    h = harness(app_config, portal)
    h.claude.queue(ClaudeAuthError("token expired"))
    await h.daemon.search_and_score()
    assert "Claude did not accept" in (h.daemon.paused_reason() or "")


async def test_auto_mode_approves_without_asking(app_config: AppConfig) -> None:
    job_card = card("1")
    portal = FakePortal(cards=[job_card], details={"1": detail(job_card)})
    h = harness(tweak(app_config, "behaviour", approval_mode="auto_when_confident"), portal)
    h.claude.queue(fit(80), fit(90))
    await h.daemon.search_and_score()
    assert statuses(h.store) == {"1": JobStatus.APPROVED}
    assert h.sender.sent == []


async def test_telegram_down_keeps_job_scored(app_config: AppConfig) -> None:
    job_card = card("1")
    portal = FakePortal(cards=[job_card], details={"1": detail(job_card)})
    h = harness(app_config, portal)
    h.claude.queue(fit(80), fit(90))
    h.sender.fail = True
    await h.daemon.search_and_score()
    assert statuses(h.store) == {"1": JobStatus.SCORED}
    h.sender.fail = False
    await h.daemon.search_and_score()
    assert statuses(h.store) == {"1": JobStatus.PENDING_APPROVAL}


async def test_dry_run_never_approves(app_config: AppConfig) -> None:
    job_card = card("1")
    portal = FakePortal(cards=[job_card], details={"1": detail(job_card)})
    h = harness(tweak(app_config, "behaviour", approval_mode="auto_when_confident"), portal)
    h.claude.queue(fit(80), fit(90))
    await h.daemon.dry_run()
    assert statuses(h.store) == {"1": JobStatus.SCORED}
    assert "🧪 Practice run — preview only" in h.sender.sent[0].text
    assert [button.label for row in h.sender.sent[0].rows for button in row] == ["Open on Naukri"]
    assert h.sender.sent[-1].text == (
        "🧪 Practice run finished. I checked 1 new job: 1 strong match. Nothing was applied."
    )
    assert h.sender.pins == []


async def test_pause_alert_says_what_happened_and_gives_the_commands_in_code_tags(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(cards=[card("1")], logged_in=False)
    h = harness(app_config, portal)
    await h.daemon.check_logins()
    alert = alerts(h)[0]
    assert alert.html
    assert alert.text == (
        "⏸ I paused because you are logged out of Naukri.\n"
        "Log in again in the apply-sathi Chrome window, then resume: "
        "<code>uv run apply-sathi resume</code>"
    )


async def test_pause_alert_escapes_the_reason(app_config: AppConfig) -> None:
    h = harness(app_config, FakePortal())
    await h.daemon.pause("<oops> & more")
    assert "I paused because &lt;oops&gt; &amp; more." in alerts(h)[0].text


async def test_dry_run_stops_when_logged_out(app_config: AppConfig) -> None:
    portal = FakePortal(cards=[card("1")], logged_in=False)
    h = harness(app_config, portal)
    await h.daemon.dry_run()
    assert portal.searches == 0
    assert h.daemon.paused_reason() is None
    assert h.store.get_setting(Setting.PAUSED_REASON) is None
    assert "logged out of Naukri" in alerts(h)[0].text


async def test_logout_mid_run_pauses_before_the_next_search(app_config: AppConfig) -> None:
    portal = FakePortal()
    h = harness(app_config, portal, at=ist(10, 5))
    await h.daemon.tick()
    assert portal.searches == 1

    portal.logged_in = False
    h.clock.moment = ist(16, 5)
    await h.daemon.tick()

    assert portal.searches == 1
    assert "logged out of Naukri" in (h.daemon.paused_reason() or "")
    assert not h.store.search_ran(ist(16).date(), "16:00")


async def test_logout_before_an_apply_pauses_and_keeps_the_job_queued(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(
        details={"101": detail(card("101"))}, start=ApplyStartOutcome.SUBMITTED, logged_in=False
    )
    h = harness(app_config, portal)
    job_id = approved_job(h.store)

    assert not await h.daemon.apply_next()

    assert portal.opened == []
    assert h.store.get_job(job_id).status is JobStatus.APPROVED
    assert "logged out of Naukri" in (h.daemon.paused_reason() or "")


# ---- applying --------------------------------------------------------------------------------

NOTICE = Question(
    "What is your notice period?", QuestionKind.SINGLE_CHOICE, ("15 Days or less", "1 Month")
)


async def test_apply_answers_questions_and_records_success(app_config: AppConfig) -> None:
    portal = FakePortal(details={"101": detail(card("101"))}, questions=[NOTICE])
    h = harness(app_config, portal)
    job_id = approved_job(h.store)

    assert await h.daemon.apply_next()

    assert h.store.get_job(job_id).status is JobStatus.APPLIED
    assert portal.answers == [("What is your notice period?", "1 Month")]
    assert h.store.applied_count(ist(11).date()) == 1
    assert any(text.startswith("✅ Applied to") for text in sent_texts(h))


async def test_the_form_is_submitted_after_the_answers_and_before_the_success_check(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(details={"101": detail(card("101"))}, questions=[NOTICE])
    h = harness(app_config, portal)
    job_id = approved_job(h.store)

    assert await h.daemon.apply_next()

    assert portal.steps == ["answer", "submit", "confirm"]
    assert h.store.get_job(job_id).status is JobStatus.APPLIED


async def test_a_form_without_questions_is_submitted_too(app_config: AppConfig) -> None:
    portal = FakePortal(details={"101": detail(card("101"))})
    h = harness(app_config, portal)
    job_id = approved_job(h.store)

    assert await h.daemon.apply_next()

    assert portal.steps == ["submit", "confirm"]
    assert h.store.get_job(job_id).status is JobStatus.APPLIED


async def test_an_apply_the_portal_sent_at_once_is_not_submitted_again(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(details={"101": detail(card("101"))}, start=ApplyStartOutcome.SUBMITTED)
    h = harness(app_config, portal)
    approved_job(h.store)

    assert await h.daemon.apply_next()

    assert portal.steps == ["confirm"]


@pytest.mark.parametrize(
    ("shows_applied", "status"), [(True, JobStatus.APPLIED), (False, JobStatus.FAILED)]
)
async def test_a_failed_submit_checks_whether_the_application_went_through(
    app_config: AppConfig, shows_applied: bool, status: JobStatus
) -> None:
    portal = FakePortal(
        details={"101": detail(card("101"))},
        questions=[NOTICE],
        submit_error=PageLayoutChanged("the form stayed open after Submit"),
        confirm=shows_applied,
    )
    h = harness(app_config, portal)
    job_id = approved_job(h.store)

    assert await h.daemon.apply_next()

    assert portal.steps == ["answer", "submit", "confirm"]
    assert h.store.get_job(job_id).status is status


async def test_nothing_is_submitted_when_a_question_goes_unanswered(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(details={"101": detail(card("101"))}, questions=[ASKED])
    h = harness(app_config, portal)
    h.claude.queue(CLAUDE_NEEDS_HUMAN)
    job_id = approved_job(h.store)

    assert await h.daemon.apply_next()

    assert portal.steps == []
    assert portal.abandoned
    assert h.store.get_job(job_id).status is JobStatus.NEEDS_HUMAN


def logged_answers(store: Store) -> list[tuple[str, str, str]]:
    rows = store._db.execute(
        "SELECT question_text, source, answer_text FROM answers_log ORDER BY id"
    )
    return [tuple(row) for row in rows]


async def test_a_resume_upload_question_sends_the_profile_resume_and_logs_a_marker(
    app_config: AppConfig, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    upload = Question("Please upload your resume.", QuestionKind.FILE_UPLOAD)
    portal = FakePortal(details={"101": detail(card("101"))}, questions=[upload])
    h = harness(app_config, portal)
    job_id = approved_job(h.store)

    assert await h.daemon.apply_next()

    resume = app_config.path(app_config.profile.resume_path)
    assert portal.uploads == [resume]
    assert portal.answers == []
    assert logged_answers(h.store) == [
        ("Please upload your resume.", "profile", "resume from profile")
    ]
    assert h.store.get_job(job_id).status is JobStatus.APPLIED
    assert h.claude.requests == []
    assert not any(text.startswith("❓") for text in sent_texts(h))
    everything_said = "\n".join([caplog.text, *sent_texts(h)])
    assert resume.name not in everything_said


async def test_applying_edits_the_card_and_replies_silently(app_config: AppConfig) -> None:
    portal = FakePortal(details={"101": detail(card("101"))}, start=ApplyStartOutcome.SUBMITTED)
    h = harness(app_config, portal)
    approved_job_with_card(h.store)

    assert await h.daemon.apply_next()

    assert card_headers(h) == ["<b>⏳ Applying now</b>", "<b>✅ Applied at 11:30</b>"]
    assert card_edits(h)[-1].rows == [[Button("Open on Naukri", url=f"{BASE}-101")]]
    reply = alerts(h)[0]
    assert reply.text == "✅ Applied to Senior Backend Engineer at Acme Corp."
    assert (reply.reply_to, reply.silent) == (CARD_ID, True)
    assert len(alerts(h)) == 1
    assert "✅ 1 applied" in h.sender.edits[-1].text


async def test_needs_you_edits_the_card_and_replies_with_a_notification(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(
        details={"101": detail(card("101"))}, start_error=OffSiteNavigation("left Naukri")
    )
    h = harness(app_config, portal)
    approved_job_with_card(h.store)

    await h.daemon.apply_next()

    assert card_headers(h)[-1] == "<b>🙋 Needs you — the apply page took me off Naukri</b>"
    reply = alerts(h)[0]
    assert reply.text.startswith("🙋 I need you for Senior Backend Engineer at Acme Corp")
    assert (reply.reply_to, reply.silent) == (CARD_ID, False)


async def test_failure_edits_the_card_and_replies_with_a_notification(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(
        details={"101": detail(card("101"))},
        questions=[NOTICE],
        answer_error=PageLayoutChanged("panel changed"),
        confirm=False,
    )
    h = harness(app_config, portal)
    approved_job_with_card(h.store)

    await h.daemon.apply_next()

    assert (
        card_headers(h)[-1] == "<b>❌ Failed — the Naukri page looked different than expected</b>"
    )
    assert all("PageLayoutChanged" not in edit.text for edit in card_edits(h))
    failed = h.store.jobs_with_status(JobStatus.FAILED)[0]
    assert failed.status_reason == "PageLayoutChanged: panel changed"
    reply = alerts(h)[0]
    assert reply.text.startswith("❌ I couldn't apply to Senior Backend Engineer at Acme Corp")
    assert (reply.reply_to, reply.silent) == (CARD_ID, False)


async def test_card_edit_failures_never_stop_applying(app_config: AppConfig) -> None:
    portal = FakePortal(details={"101": detail(card("101"))}, start=ApplyStartOutcome.SUBMITTED)
    h = harness(app_config, portal)
    job_id = approved_job_with_card(h.store)
    h.sender.fail_edits = True
    h.sender.fail_pins = True

    assert await h.daemon.apply_next()

    assert h.store.get_job(job_id).status is JobStatus.APPLIED
    assert alerts(h)[0].text.startswith("✅ Applied to")


async def test_apply_waits_for_active_hours(app_config: AppConfig) -> None:
    h = harness(app_config, FakePortal(details={"101": detail(card("101"))}), at=ist(8))
    approved_job(h.store)
    assert not await h.daemon.apply_next()


async def test_apply_respects_daily_cap(app_config: AppConfig) -> None:
    portal = FakePortal(
        details={c: detail(card(c)) for c in ("101", "102")}, start=ApplyStartOutcome.SUBMITTED
    )
    h = harness(tweak(app_config, "limits", daily_apply_cap=1), portal)
    approved_job(h.store, "101")
    approved_job(h.store, "102")
    assert await h.daemon.apply_next()
    h.clock.advance(minutes=5)
    assert not await h.daemon.apply_next()


async def test_apply_keeps_a_random_gap(app_config: AppConfig) -> None:
    portal = FakePortal(
        details={c: detail(card(c)) for c in ("101", "102")}, start=ApplyStartOutcome.SUBMITTED
    )
    h = harness(app_config, portal)
    approved_job(h.store, "101")
    approved_job(h.store, "102")
    assert await h.daemon.apply_next()
    assert not await h.daemon.apply_next()
    h.clock.advance(seconds=121)
    assert await h.daemon.apply_next()


async def test_already_applied_job_uses_no_cap_and_no_gap(app_config: AppConfig) -> None:
    portal = FakePortal(
        details={
            "101": detail(card("101"), ApplyType.ALREADY_APPLIED),
            "102": detail(card("102")),
        },
        start=ApplyStartOutcome.SUBMITTED,
    )
    h = harness(tweak(app_config, "limits", daily_apply_cap=1), portal)
    already = approved_job(h.store, "101")
    fresh = approved_job(h.store, "102")

    assert await h.daemon.apply_next()
    assert await h.daemon.apply_next()

    assert portal.opened == ["101", "102"]
    assert h.store.get_job(already).status is JobStatus.APPLIED
    assert h.store.get_job(already).status_reason == "already applied on the portal"
    assert h.store.get_job(fresh).status is JobStatus.APPLIED
    assert h.store.applied_count(ist(11).date()) == 1


async def test_unanswered_question_abandons_without_submitting(app_config: AppConfig) -> None:
    question = Question("Why do you want to join us?", QuestionKind.TEXT)
    portal = FakePortal(details={"101": detail(card("101"))}, questions=[question])
    h = harness(app_config, portal)
    h.claude.queue(
        {"answer": "", "choices": [], "fact_keys": [], "confidence": 0, "needs_human": True}
    )
    job_id = approved_job(h.store)

    await h.daemon.apply_next()

    assert portal.abandoned
    assert portal.answers == []
    assert h.store.get_job(job_id).status is JobStatus.NEEDS_HUMAN


ASKED = Question("Why do you want to join us?", QuestionKind.TEXT)
CLAUDE_NEEDS_HUMAN = {
    "answer": "",
    "choices": [],
    "fact_keys": [],
    "confidence": 0,
    "needs_human": True,
}
TAKEOVER_REASON = "you took over in Chrome and I saw no success message"


async def asked_on_telegram(h: Harness) -> asyncio.Task[bool]:
    """Start applying and return once the bot is waiting for a Telegram answer."""
    applying = asyncio.create_task(h.daemon.apply_next())
    await asyncio.wait_for(h.sender.question_sent.wait(), 5)
    assert h.gateway.waiting_for_answer()
    return applying


async def test_a_multi_choice_question_answered_on_telegram_is_applied_and_logged_as_its_picks(
    app_config: AppConfig,
) -> None:
    question = Question(
        "Which Python frameworks have you used in production?",
        QuestionKind.MULTI_CHOICE,
        ("FastAPI", "Flask", "Django", "None"),
    )
    portal = FakePortal(details={"101": detail(card("101"))}, questions=[question])
    h = harness(app_config, portal, reply_timeout_seconds=30)
    h.claude.queue(CLAUDE_NEEDS_HUMAN)
    job_id = approved_job(h.store)
    applying = await asked_on_telegram(h)
    asked = next(m for m in h.sender.sent if m.text.startswith("❓"))
    token = asked.rows[0][0].data.split(":")[1]

    await h.gateway.handle_callback(f"opt:{token}:2")
    await h.gateway.handle_callback(f"opt:{token}:0")
    await h.gateway.handle_callback(f"done:{token}")

    assert await applying
    picks = encode_choices(["FastAPI", "Django"])
    assert portal.answers == [(question.text, picks)]
    assert logged_answers(h.store) == [(question.text, "human", picks)]
    assert h.store.get_job(job_id).status is JobStatus.APPLIED


def no_tasks_left() -> bool:
    return asyncio.all_tasks() == {asyncio.current_task()}


@pytest.mark.parametrize("success_shown", [True, False])
async def test_answering_in_chrome_while_the_bot_waits_hands_the_job_to_the_owner(
    app_config: AppConfig, success_shown: bool
) -> None:
    portal = FakePortal(
        details={"101": detail(card("101"))},
        questions=[ASKED, NOTICE],
        takeover_result=success_shown,
    )
    h = harness(app_config, portal, reply_timeout_seconds=30)
    h.claude.queue(CLAUDE_NEEDS_HUMAN)
    h.store.set_setting(Setting.CONSECUTIVE_FAILURES, "2")
    job_id = approved_job(h.store)
    applying = await asked_on_telegram(h)

    portal.moved_on_in_browser.set()

    assert await applying
    question_message = next(m for m in h.sender.sent if m.text.startswith("❓"))
    edits = [e.text for e in h.sender.edits if e.message_id == question_message.message_id]
    assert edits == [f"{question_message.text}\n\n🖐 You answered this one in Chrome."]
    assert not h.gateway.waiting_for_answer()
    assert portal.reads == 1
    assert portal.questions == [NOTICE]
    assert portal.answers == []
    assert logged_answers(h.store) == []
    assert portal.takeover_waits == [30]
    assert not portal.abandoned
    assert portal.watches == 1
    job = h.store.get_job(job_id)
    if success_shown:
        assert job.status is JobStatus.APPLIED
        assert h.store.applied_count(ist(11).date()) == 1
    else:
        assert (job.status, job.status_reason) == (JobStatus.NEEDS_HUMAN, TAKEOVER_REASON)
        assert h.store.get_setting(Setting.CONSECUTIVE_FAILURES) == "2"
        assert h.daemon.paused_reason() is None
        assert h.store.applied_count(ist(11).date()) == 0
    assert no_tasks_left()


@pytest.mark.parametrize("success_shown", [True, False])
async def test_a_takeover_found_just_before_the_bot_acts_hands_the_job_to_the_owner(
    app_config: AppConfig, success_shown: bool
) -> None:
    upload = Question("Please upload your resume.", QuestionKind.FILE_UPLOAD)
    portal = FakePortal(
        details={"101": detail(card("101"))},
        questions=[upload, NOTICE],
        taken_over_before_acting={upload.text},
        takeover_result=success_shown,
    )
    h = harness(app_config, portal, reply_timeout_seconds=30)
    h.store.set_setting(Setting.CONSECUTIVE_FAILURES, "2")
    job_id = approved_job(h.store)

    assert await h.daemon.apply_next()

    job = h.store.get_job(job_id)
    assert portal.reads == 1
    assert portal.uploads == []
    assert portal.answers == []
    assert portal.steps == []
    assert logged_answers(h.store) == []
    assert portal.takeover_waits == [30]
    assert not portal.abandoned
    if success_shown:
        assert job.status is JobStatus.APPLIED
        assert h.store.applied_count(ist(11).date()) == 1
    else:
        assert (job.status, job.status_reason) == (JobStatus.NEEDS_HUMAN, TAKEOVER_REASON)
        assert h.store.get_setting(Setting.CONSECUTIVE_FAILURES) == "2"
        assert h.daemon.paused_reason() is None
    assert no_tasks_left()


@pytest.mark.parametrize("success_shown", [True, False])
async def test_a_takeover_found_when_reading_the_next_question_hands_the_job_to_the_owner(
    app_config: AppConfig, success_shown: bool
) -> None:
    portal = FakePortal(
        details={"101": detail(card("101"))},
        questions=[NOTICE, ASKED],
        taken_over_on_read=2,
        takeover_result=success_shown,
    )
    h = harness(app_config, portal, reply_timeout_seconds=30)
    h.store.set_setting(Setting.CONSECUTIVE_FAILURES, "2")
    job_id = approved_job(h.store)

    assert await h.daemon.apply_next()

    job = h.store.get_job(job_id)
    assert portal.reads == 2
    assert portal.steps == ["answer"]
    assert portal.takeover_waits == [30]
    assert not portal.abandoned
    assert h.daemon.paused_reason() is None
    if success_shown:
        assert job.status is JobStatus.APPLIED
        assert h.store.applied_count(ist(11).date()) == 1
    else:
        assert (job.status, job.status_reason) == (JobStatus.NEEDS_HUMAN, TAKEOVER_REASON)
        assert h.store.get_setting(Setting.CONSECUTIVE_FAILURES) == "2"
    assert no_tasks_left()


@pytest.mark.parametrize("success_shown", [True, False])
async def test_a_takeover_found_just_before_submit_hands_the_job_to_the_owner(
    app_config: AppConfig, success_shown: bool
) -> None:
    portal = FakePortal(
        details={"101": detail(card("101"))},
        questions=[NOTICE],
        submit_error=TakenOverInBrowser("the owner changed the form in the browser"),
        takeover_result=success_shown,
    )
    h = harness(app_config, portal, reply_timeout_seconds=30)
    h.store.set_setting(Setting.CONSECUTIVE_FAILURES, "2")
    job_id = approved_job(h.store)

    assert await h.daemon.apply_next()

    job = h.store.get_job(job_id)
    assert portal.steps == ["answer", "submit"]
    assert portal.takeover_waits == [30]
    assert not portal.abandoned
    assert h.daemon.paused_reason() is None
    if success_shown:
        assert job.status is JobStatus.APPLIED
        assert h.store.applied_count(ist(11).date()) == 1
    else:
        assert (job.status, job.status_reason) == (JobStatus.NEEDS_HUMAN, TAKEOVER_REASON)
        assert h.store.get_setting(Setting.CONSECUTIVE_FAILURES) == "2"
    assert no_tasks_left()


async def test_a_question_that_changed_while_the_bot_waited_needs_the_owner(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(
        details={"101": detail(card("101"))},
        questions=[NOTICE],
        changed_before_acting={NOTICE.text},
    )
    h = harness(app_config, portal)
    h.store.set_setting(Setting.CONSECUTIVE_FAILURES, "2")
    job_id = approved_job(h.store)

    assert await h.daemon.apply_next()

    job = h.store.get_job(job_id)
    assert (job.status, job.status_reason) == (
        JobStatus.NEEDS_HUMAN,
        "Naukri's question changed while I was waiting",
    )
    assert portal.abandoned
    assert portal.answers == []
    assert logged_answers(h.store) == []
    assert portal.takeover_waits == []
    assert h.store.get_setting(Setting.CONSECUTIVE_FAILURES) == "2"
    assert no_tasks_left()


async def test_a_challenge_while_waiting_after_a_takeover_pauses(app_config: AppConfig) -> None:
    portal = FakePortal(
        details={"101": detail(card("101"))},
        questions=[NOTICE],
        taken_over_before_acting={NOTICE.text},
        takeover_result_error=PortalBlocked(BlockKind.LIMIT, f"{BASE}-101"),
    )
    h = harness(app_config, portal)
    job_id = approved_job(h.store)

    assert await h.daemon.apply_next()

    job = h.store.get_job(job_id)
    assert job.status is JobStatus.NEEDS_HUMAN
    assert job.status_reason != TAKEOVER_REASON
    assert h.daemon.paused_reason() is not None


async def test_a_challenge_seen_by_the_page_watch_pauses_instead_of_a_takeover(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(details={"101": detail(card("101"))}, questions=[ASKED])
    portal.watch_error = PortalBlocked(BlockKind.LIMIT, f"{BASE}-101")
    h = harness(app_config, portal, reply_timeout_seconds=30)
    h.claude.queue(CLAUDE_NEEDS_HUMAN)
    job_id = approved_job(h.store)

    assert await h.daemon.apply_next()

    job = h.store.get_job(job_id)
    assert job.status is JobStatus.NEEDS_HUMAN
    assert job.status_reason != TAKEOVER_REASON
    assert h.daemon.paused_reason() is not None
    assert not any("in Chrome" in e.text for e in h.sender.edits)
    assert no_tasks_left()


async def test_an_answer_found_first_cancels_the_page_watch(app_config: AppConfig) -> None:
    portal = FakePortal(details={"101": detail(card("101"))}, questions=[NOTICE])
    h = harness(app_config, portal)
    job_id = approved_job(h.store)

    assert await h.daemon.apply_next()

    assert portal.answers == [("What is your notice period?", "1 Month")]
    assert h.store.get_job(job_id).status is JobStatus.APPLIED
    assert portal.watches == 1
    assert portal.watches_cancelled == 1
    assert not any("in Chrome" in e.text for e in h.sender.edits)
    assert no_tasks_left()


async def test_a_question_the_owner_answers_on_telegram_cancels_the_page_watch(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(details={"101": detail(card("101"))}, questions=[ASKED])
    h = harness(app_config, portal, reply_timeout_seconds=30)
    h.claude.queue(CLAUDE_NEEDS_HUMAN)
    job_id = approved_job(h.store)
    applying = await asked_on_telegram(h)

    assert h.gateway.handle_text("I like the product.")

    assert await applying
    assert portal.answers == [("Why do you want to join us?", "I like the product.")]
    assert h.store.get_job(job_id).status is JobStatus.APPLIED
    assert portal.watches_cancelled == 1
    assert no_tasks_left()


async def test_the_browser_closing_during_the_wait_cancels_the_question(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(details={"101": detail(card("101"))}, questions=[ASKED])
    portal.watch_error = TargetClosedError("Target page, context or browser has been closed")
    h = harness(app_config, portal, reply_timeout_seconds=30)
    h.claude.queue(CLAUDE_NEEDS_HUMAN)
    job_id = approved_job(h.store)

    with pytest.raises(TargetClosedError):
        await h.daemon.apply_next()

    assert h.store.get_job(job_id).status is JobStatus.APPROVED
    assert not h.gateway.waiting_for_answer()
    assert no_tasks_left()


async def test_stopping_while_the_bot_waits_cancels_both_waits(app_config: AppConfig) -> None:
    portal = FakePortal(details={"101": detail(card("101"))}, questions=[ASKED])
    h = harness(app_config, portal, reply_timeout_seconds=30)
    h.claude.queue(CLAUDE_NEEDS_HUMAN)
    approved_job(h.store)
    applying = await asked_on_telegram(h)

    applying.cancel()

    with pytest.raises(asyncio.CancelledError):
        await applying
    assert portal.watches_cancelled == 1
    assert not h.gateway.waiting_for_answer()
    assert not any("in Chrome" in e.text for e in h.sender.edits)
    assert no_tasks_left()


async def test_external_apply_at_apply_time_needs_human(app_config: AppConfig) -> None:
    portal = FakePortal(details={"101": detail(card("101"), ApplyType.EXTERNAL)})
    h = harness(app_config, portal)
    job_id = approved_job(h.store)
    await h.daemon.apply_next()
    assert h.store.get_job(job_id).status is JobStatus.NEEDS_HUMAN


async def test_block_pauses_everything(app_config: AppConfig) -> None:
    url = f"{BASE}-101"
    portal = FakePortal(get_job_error=PortalBlocked(BlockKind.CAPTCHA, url))
    h = harness(app_config, portal)
    job_id = approved_job(h.store)
    approved_job(h.store, "102")

    await h.daemon.apply_next()
    h.clock.advance(minutes=5)

    assert h.store.get_job(job_id).status is JobStatus.NEEDS_HUMAN
    assert "captcha" in (h.daemon.paused_reason() or "")
    assert not await h.daemon.apply_next()
    assert sum("paused" in text for text in sent_texts(h)) == 1


async def test_block_with_retry_waits_for_next_search(app_config: AppConfig) -> None:
    portal = FakePortal(get_job_error=PortalBlocked(BlockKind.OTP, f"{BASE}-101"))
    h = harness(tweak(app_config, "behaviour", on_block="retry_next_schedule"), portal)
    approved_job(h.store)
    approved_job(h.store, "102")
    await h.daemon.apply_next()
    h.clock.advance(minutes=5)
    assert h.daemon.paused_reason() is None
    assert not await h.daemon.apply_next()
    portal.get_job_error = None
    portal.details = {"102": detail(card("102"))}
    portal.start = ApplyStartOutcome.SUBMITTED
    h.clock.moment = ist(16, 0)
    await h.daemon.tick()
    assert h.store.get_job(2).status is JobStatus.APPLIED


async def test_three_failures_in_a_row_pause(app_config: AppConfig) -> None:
    ids = ("101", "102", "103")
    portal = FakePortal(
        details={c: detail(card(c)) for c in ids}, start=ApplyStartOutcome.SUBMITTED, confirm=False
    )
    h = harness(app_config, portal)
    for job_id in ids:
        approved_job(h.store, job_id)
    for _ in ids:
        assert await h.daemon.apply_next()
        h.clock.advance(minutes=5)
    assert [job.portal_job_id for job in h.store.jobs_with_status(JobStatus.FAILED)] == list(ids)
    assert h.screenshots == ["job-1", "job-2", "job-3"]
    assert "3 applications failed in a row" in (h.daemon.paused_reason() or "")


async def test_portal_cap_blocks_a_second_apply(app_config: AppConfig) -> None:
    portal = FakePortal(
        details={c: detail(card(c)) for c in ("101", "102")}, start=ApplyStartOutcome.SUBMITTED
    )
    h = harness(with_portal_cap(app_config, 1), portal)
    approved_job(h.store, "101")
    second = approved_job(h.store, "102")
    assert await h.daemon.apply_next()
    h.clock.advance(minutes=5)
    assert not await h.daemon.apply_next()
    assert h.store.get_job(second).status is JobStatus.APPROVED


async def test_a_success_resets_the_failure_streak(app_config: AppConfig) -> None:
    ids = ("101", "102", "103", "104")
    portal = FakePortal(
        details={c: detail(card(c)) for c in ids}, start=ApplyStartOutcome.SUBMITTED
    )
    h = harness(app_config, portal)
    for job_id in ids:
        approved_job(h.store, job_id)
    for confirmed in (False, False, True, False):
        portal.confirm = confirmed
        assert await h.daemon.apply_next()
        h.clock.advance(minutes=5)
    assert h.daemon.paused_reason() is None
    assert h.store.get_setting(Setting.CONSECUTIVE_FAILURES) == "1"


async def test_repeated_question_fails_and_abandons(app_config: AppConfig) -> None:
    portal = FakePortal(
        details={"101": detail(card("101"))}, questions=[NOTICE, NOTICE], confirm=False
    )
    h = harness(app_config, portal)
    job_id = approved_job(h.store)
    await h.daemon.apply_next()
    assert h.store.get_job(job_id).status is JobStatus.FAILED
    assert len(portal.answers) == 1
    assert portal.abandoned


async def test_too_many_questions_fail_and_abandon(app_config: AppConfig) -> None:
    questions = [
        Question(f"Describe project number {n}", QuestionKind.TEXT)
        for n in range(MAX_QUESTIONS_PER_APPLY + 1)
    ]
    portal = FakePortal(
        details={"101": detail(card("101"))}, questions=list(questions), confirm=False
    )
    h = harness(app_config, portal)
    for question in questions:
        h.store.save_answer(question_key(question), question.text, "Yes", "human")
    job_id = approved_job(h.store)
    await h.daemon.apply_next()
    assert h.store.get_job(job_id).status is JobStatus.FAILED
    assert len(portal.answers) == MAX_QUESTIONS_PER_APPLY
    assert portal.abandoned


async def test_layout_change_while_answering_fails_and_abandons(app_config: AppConfig) -> None:
    portal = FakePortal(
        details={"101": detail(card("101"))},
        questions=[NOTICE],
        answer_error=PageLayoutChanged("panel changed"),
        confirm=False,
    )
    h = harness(app_config, portal)
    job_id = approved_job(h.store)
    await h.daemon.apply_next()
    assert h.store.get_job(job_id).status is JobStatus.FAILED
    assert h.screenshots == [f"job-{job_id}"]
    assert portal.abandoned


async def test_unexpected_apply_error_needs_human_abandons_and_propagates(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(details={"101": detail(card("101"))}, start_error=RuntimeError("boom"))
    h = harness(app_config, portal)
    job_id = approved_job(h.store)
    with pytest.raises(RuntimeError, match="boom"):
        await h.daemon.apply_next()
    assert h.store.get_job(job_id).status is JobStatus.NEEDS_HUMAN
    assert portal.abandoned
    assert any(text.startswith("🙋 I need you for") for text in sent_texts(h))


async def test_leaving_the_portal_during_apply_needs_human_without_a_failure(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(
        details={"101": detail(card("101"))},
        start_error=OffSiteNavigation("left Naukri for host example.org"),
        abandon_error=RuntimeError("page already closed"),
    )
    h = harness(app_config, portal)
    h.store.set_setting(Setting.CONSECUTIVE_FAILURES, "2")
    job_id = approved_job(h.store)

    await h.daemon.apply_next()

    job = h.store.get_job(job_id)
    assert job.status is JobStatus.NEEDS_HUMAN
    assert job.status_reason == "the apply page took me off Naukri"
    assert portal.abandoned
    assert h.store.get_setting(Setting.CONSECUTIVE_FAILURES) == "2"
    assert h.daemon.paused_reason() is None
    assert h.screenshots == []
    assert [text for text in sent_texts(h) if "the apply page took me off Naukri" in text] != []
    assert len(alerts(h)) == 1


async def test_unsupported_question_hands_the_job_to_the_human_not_failed(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(
        details={"101": detail(card("101"))}, question_error=UnsupportedQuestion("checkbox")
    )
    h = harness(app_config, portal)
    h.store.set_setting(Setting.CONSECUTIVE_FAILURES, "2")
    job_id = approved_job(h.store)

    assert await h.daemon.apply_next()

    job = h.store.get_job(job_id)
    assert job.status is JobStatus.NEEDS_HUMAN
    assert job.status_reason == (
        "a question has an input I cannot fill in (like a dropdown, or unclear tick-boxes)"
    )
    assert portal.abandoned
    assert h.store.get_setting(Setting.CONSECUTIVE_FAILURES) == "2"
    assert h.daemon.paused_reason() is None
    assert h.screenshots == []
    assert any("like a dropdown, or unclear tick-boxes" in text for text in sent_texts(h))


# ---- a raw page error after the apply started is not proof that it failed ---------------


@pytest.mark.parametrize(
    "error", [PageLayoutChanged("panel changed"), PlaywrightError("Execution context destroyed")]
)
async def test_an_error_while_answering_is_applied_when_the_portal_shows_the_apply_went_through(
    app_config: AppConfig, error: Exception
) -> None:
    portal = FakePortal(
        details={"101": detail(card("101"))}, questions=[NOTICE], answer_error=error, confirm=True
    )
    h = harness(app_config, portal)
    job_id = approved_job(h.store)

    await h.daemon.apply_next()

    assert h.store.get_job(job_id).status is JobStatus.APPLIED
    assert h.store.get_setting(Setting.CONSECUTIVE_FAILURES) == "0"
    assert h.screenshots == []


async def test_an_error_after_a_takeover_is_applied_when_the_portal_shows_it_went_through(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(
        details={"101": detail(card("101"))},
        questions=[NOTICE],
        takeover_result_error=PlaywrightError("Execution context was destroyed"),
        confirm=True,
    )
    portal.moved_on_in_browser.set()
    h = harness(app_config, portal)
    job_id = approved_job(h.store)

    await h.daemon.apply_next()

    assert h.store.get_job(job_id).status is JobStatus.APPLIED


async def test_an_error_stays_failed_when_the_portal_does_not_show_the_apply_went_through(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(
        details={"101": detail(card("101"))},
        questions=[NOTICE],
        answer_error=PlaywrightError("Execution context was destroyed"),
        confirm=False,
    )
    h = harness(app_config, portal)
    job_id = approved_job(h.store)

    await h.daemon.apply_next()

    assert h.store.get_job(job_id).status is JobStatus.FAILED
    assert portal.confirm_calls == 1
    assert h.screenshots == [f"job-{job_id}"]


@pytest.mark.parametrize(
    "confirm_error",
    [PlaywrightError("page closed"), PageLayoutChanged("odd"), OffSiteNavigation("left")],
)
async def test_a_failing_success_check_leaves_the_job_failed(
    app_config: AppConfig, confirm_error: Exception
) -> None:
    portal = FakePortal(
        details={"101": detail(card("101"))},
        questions=[NOTICE],
        answer_error=PageLayoutChanged("panel changed"),
        confirm_error=confirm_error,
    )
    h = harness(app_config, portal)
    job_id = approved_job(h.store)

    await h.daemon.apply_next()

    failed = h.store.get_job(job_id)
    assert failed.status is JobStatus.FAILED
    assert failed.status_reason == "PageLayoutChanged: panel changed"


async def test_an_error_before_the_apply_started_is_never_checked_for_success(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(
        details={"101": detail(card("101"))},
        get_job_error=PlaywrightError("page crashed"),
        confirm=True,
    )
    h = harness(app_config, portal)
    job_id = approved_job(h.store)

    await h.daemon.apply_next()

    assert h.store.get_job(job_id).status is JobStatus.FAILED
    assert portal.confirm_calls == 0


async def test_a_missing_success_message_is_checked_once(app_config: AppConfig) -> None:
    portal = FakePortal(
        details={"101": detail(card("101"))}, start=ApplyStartOutcome.SUBMITTED, confirm=False
    )
    h = harness(app_config, portal)
    job_id = approved_job(h.store)

    await h.daemon.apply_next()

    assert h.store.get_job(job_id).status is JobStatus.FAILED
    assert portal.confirm_calls == 1


async def test_a_covered_save_button_goes_to_the_owner_with_a_screenshot(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(
        details={"101": detail(card("101"))},
        questions=[NOTICE],
        answer_error=SaveCovered("something covers Save"),
        confirm=True,
    )
    h = harness(app_config, portal)
    h.store.set_setting(Setting.CONSECUTIVE_FAILURES, "2")
    job_id = approved_job(h.store)

    await h.daemon.apply_next()

    job = h.store.get_job(job_id)
    assert job.status is JobStatus.NEEDS_HUMAN
    assert job.status_reason == "something covers the Save button"
    assert h.screenshots == [f"job-{job_id}"]
    assert portal.abandoned
    assert portal.confirm_calls == 0
    assert h.store.get_setting(Setting.CONSECUTIVE_FAILURES) == "2"
    assert any("something covers the Save button" in text for text in sent_texts(h))


async def test_browser_closed_mid_apply_keeps_the_job_queued_and_stops(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(details={"101": detail(card("101"))}, start_error=TargetClosedError())
    h = harness(app_config, portal)
    job_id = approved_job_with_card(h.store)

    with pytest.raises(TargetClosedError):
        await h.daemon.apply_next()

    assert h.store.get_job(job_id).status is JobStatus.APPROVED
    assert h.store.jobs_with_status(JobStatus.FAILED) == []
    assert h.store.get_setting(Setting.CONSECUTIVE_FAILURES) is None
    assert h.screenshots == []
    assert h.daemon.paused_reason() is None
    assert card_headers(h)[-1].startswith("<b>👍 Queued")


async def test_a_job_that_closes_the_browser_every_time_is_failed_after_three_attempts(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    portal = FakePortal(details={"101": detail(card("101"))}, start_error=TargetClosedError())
    h = harness(app_config, portal)
    job_id = approved_job_with_card(h.store)
    for _ in range(MAX_APPLY_ATTEMPTS):
        with pytest.raises(TargetClosedError):
            await h.daemon.apply_next()
        assert h.store.get_job(job_id).status is JobStatus.APPROVED
        h.clock.advance(minutes=5)
    assert h.store.get_job(job_id).apply_attempts == MAX_APPLY_ATTEMPTS

    async def must_not_apply(*_args: object) -> bool:
        raise AssertionError("the exhausted job was applied to")

    monkeypatch.setattr(h.daemon, "_apply", must_not_apply)
    assert await h.daemon.apply_next()

    job = h.store.get_job(job_id)
    assert job.status is JobStatus.FAILED
    assert job.status_reason == "apply stopped 3 times (browser closed)"
    assert h.store.get_setting(Setting.CONSECUTIVE_FAILURES) is None
    assert h.daemon.paused_reason() is None
    assert "apply stopped 3 times (browser closed)" in alerts(h)[-1].text
    assert card_headers(h)[-1].startswith("<b>❌")


async def test_a_job_with_attempts_left_is_applied_normally(app_config: AppConfig) -> None:
    portal = FakePortal(details={"101": detail(card("101"))}, start=ApplyStartOutcome.SUBMITTED)
    h = harness(app_config, portal)
    job_id = approved_job(h.store)
    for _ in range(MAX_APPLY_ATTEMPTS - 1):
        h.store.transition(job_id, JobStatus.APPLYING)
        h.store.transition(job_id, JobStatus.APPROVED, "the browser closed while applying")

    assert await h.daemon.apply_next()

    assert h.store.get_job(job_id).status is JobStatus.APPLIED


class ClosedBrowserPortal(FakePortal):
    async def is_logged_in(self, page: Page) -> bool:
        raise TargetClosedError()


async def test_browser_closed_before_an_apply_touches_no_job(app_config: AppConfig) -> None:
    portal = ClosedBrowserPortal(details={"101": detail(card("101"))})
    h = harness(app_config, portal)
    job_id = approved_job(h.store)

    with pytest.raises(TargetClosedError):
        await h.daemon.apply_next()

    assert portal.opened == []
    assert h.store.get_job(job_id).status is JobStatus.APPROVED
    assert h.daemon.paused_reason() is None


async def test_browser_closed_during_a_search_is_not_reported_as_a_page_change(
    app_config: AppConfig,
) -> None:
    h = harness(app_config, FakePortal(search_error=TargetClosedError()))
    with pytest.raises(TargetClosedError):
        await h.daemon.search_and_score()
    assert alerts(h) == []


async def test_browser_closed_ends_the_loop_without_pausing(app_config: AppConfig) -> None:
    portal = ClosedBrowserPortal()
    h = harness(app_config, portal, at=ist(10, 5))
    with pytest.raises(TargetClosedError):
        await h.daemon.run_forever(asyncio.Event(), tick_seconds=0.01)
    assert h.daemon.paused_reason() is None
    assert alerts(h) == []


# ---- tick, digest, expiry and the main loop --------------------------------------------------


async def test_stop_during_a_tick_ends_the_loop_and_hands_an_interrupted_job_to_the_human(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = harness(app_config, FakePortal())
    job_id = approved_job_with_card(h.store)
    h.store.transition(job_id, JobStatus.APPLYING)
    started = asyncio.Event()

    async def tick_waiting_for_a_reply() -> None:
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(h.daemon, "tick", tick_waiting_for_a_reply)
    stop = asyncio.Event()
    run = asyncio.create_task(h.daemon.run_forever(stop, tick_seconds=60))
    await asyncio.wait_for(started.wait(), timeout=1)

    stop.set()
    await asyncio.wait_for(run, timeout=1)

    job = h.store.get_job(job_id)
    assert job.status is JobStatus.NEEDS_HUMAN
    assert job.status_reason == "interrupted while applying; check the portal"
    assert h.daemon.paused_reason() is None
    assert "🙋 Needs you" in card_edits(h)[-1].text
    notice = next(m for m in h.sender.sent if m.text.startswith("🔄 I restarted while applying"))
    assert (notice.reply_to, notice.silent) == (CARD_ID, False)
    assert "Please check it on the portal" in notice.text


async def test_cancelling_the_loop_cancels_and_awaits_the_running_tick(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = harness(app_config, FakePortal())
    started = asyncio.Event()
    cleaned_up = False

    async def tick_with_slow_cleanup() -> None:
        nonlocal cleaned_up
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            cleaned_up = True

    monkeypatch.setattr(h.daemon, "tick", tick_with_slow_cleanup)
    run = asyncio.create_task(h.daemon.run_forever(asyncio.Event(), tick_seconds=60))
    await asyncio.wait_for(started.wait(), timeout=1)

    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    assert cleaned_up


async def test_tick_runs_missed_searches_once_and_sends_one_digest(app_config: AppConfig) -> None:
    portal = FakePortal()
    h = harness(app_config, portal, at=ist(19, 5))
    await h.daemon.tick()
    await h.daemon.tick()
    assert portal.searches == 1
    assert sum("daily summary" in text for text in sent_texts(h)) == 1


async def test_tick_does_nothing_while_paused(app_config: AppConfig) -> None:
    portal = FakePortal()
    h = harness(app_config, portal)
    await h.daemon.pause("testing")
    await h.daemon.tick()
    assert portal.searches == 0


async def test_stale_approvals_expire(app_config: AppConfig) -> None:
    h = harness(app_config, FakePortal(), at=ist(9, 0))
    job_id = h.store.add_job(new_job())
    h.store.record_score(
        job_id, final_score=80, track="none", fits=[], mismatches=[], not_stated=[], verdict=""
    )
    h.store.mark_approval_sent(job_id, 77)
    h.clock.advance(hours=49)
    await h.daemon.tick()
    assert h.store.get_job(job_id).status is JobStatus.EXPIRED
    assert h.sender.edits[0].message_id == 77
    assert "⌛ No reply in time" in h.sender.edits[0].text


async def test_digest_is_silent_html_with_a_line_per_job_touched_today(
    app_config: AppConfig,
) -> None:
    h = harness(app_config, FakePortal(), at=ist(19, 5))
    applied = approved_job(h.store, "101")
    h.store.transition(applied, JobStatus.APPLYING)
    h.store.mark_applied(applied, ist(19).date())
    h.store.add_job(
        new_job(portal_job_id="102", title="Old <b>Role</b>"), JobStatus.SKIPPED_FILTERED
    )

    await h.daemon.tick()

    digest = next(m for m in h.sender.sent if "daily summary" in m.text)
    assert (digest.silent, digest.html) == (True, True)
    assert "✅ Senior Backend Engineer at Acme Corp" in digest.text
    assert "Old" not in digest.text


async def test_unexpected_error_pauses_but_keeps_running(app_config: AppConfig) -> None:
    portal = FakePortal(search_error=RuntimeError("boom"))
    h = harness(app_config, portal)
    interrupted = approved_job(h.store)
    h.store.transition(interrupted, JobStatus.APPLYING)
    pending = h.store.add_job(new_job(portal_job_id="202", url=f"{BASE}-202"))
    h.store.record_score(
        pending, final_score=80, track="none", fits=[], mismatches=[], not_stated=[], verdict=""
    )
    h.store.mark_approval_sent(pending, 77)
    stop = asyncio.Event()
    task = asyncio.create_task(h.daemon.run_forever(stop, tick_seconds=0.01))
    await asyncio.sleep(0.1)
    assert "something unexpected went wrong" in (h.daemon.paused_reason() or "")
    assert h.store.get_setting(Setting.PAUSED_REASON) is not None
    assert h.store.get_job(interrupted).status is JobStatus.NEEDS_HUMAN
    h.clock.advance(hours=49)
    await asyncio.sleep(0.1)
    stop.set()
    await task
    assert h.store.get_job(pending).status is JobStatus.EXPIRED


async def test_unexpected_error_keeps_the_existing_pause_and_logs_once(
    app_config: AppConfig, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    h = harness(app_config, FakePortal())
    await h.daemon.pause("not logged in to naukri")

    async def failing_tick() -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(h.daemon, "tick", failing_tick)
    caplog.set_level(logging.WARNING)
    stop = asyncio.Event()
    task = asyncio.create_task(h.daemon.run_forever(stop, tick_seconds=0.01))
    await asyncio.sleep(0.1)
    stop.set()
    await task
    assert h.daemon.paused_reason() == "not logged in to naukri"
    assert len(alerts(h)) == 1
    tracebacks = [record for record in caplog.records if record.exc_info]
    assert len(tracebacks) == 1


async def test_a_failed_job_requeued_by_the_owner_is_applied_like_any_approved_job(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(details={"101": detail(card("101"))}, start_error=TargetClosedError())
    h = harness(app_config, portal)
    job_id = approved_job_with_card(h.store)
    for _ in range(MAX_APPLY_ATTEMPTS):
        with pytest.raises(TargetClosedError):
            await h.daemon.apply_next()
        h.clock.advance(minutes=5)
    assert await h.daemon.apply_next()
    assert h.store.get_job(job_id).status is JobStatus.FAILED

    await h.gateway.handle_callback(f"retry:{job_id}")
    portal.start_error = None
    portal.start = ApplyStartOutcome.SUBMITTED
    h.clock.advance(minutes=5)

    assert await h.daemon.apply_next()
    assert h.store.get_job(job_id).status is JobStatus.APPLIED


# ---- portal names in messages ----------------------------------------------------------------


async def test_an_off_site_internshala_job_names_internshala(app_config: AppConfig) -> None:
    portal = FakePortal(
        name="internshala",
        cards=[card("1")],
        get_job_error=OffSiteNavigation("left Internshala for host example.org"),
    )
    h = harness(as_internshala(app_config), portal)

    await h.daemon.search_and_score()

    assert h.store.get_job(1).status_reason == "redirects off Internshala"


async def test_leaving_internshala_while_applying_names_internshala(
    app_config: AppConfig,
) -> None:
    portal = FakePortal(
        name="internshala",
        details={"101": detail(card("101"))},
        start_error=OffSiteNavigation("left Internshala for host example.org"),
    )
    h = harness(as_internshala(app_config), portal)
    job_id = approved_job(h.store, portal="internshala")

    await h.daemon.apply_next()

    assert h.store.get_job(job_id).status_reason == "the apply page took me off Internshala"


async def test_a_changed_internshala_question_names_internshala(app_config: AppConfig) -> None:
    portal = FakePortal(
        name="internshala",
        details={"101": detail(card("101"))},
        questions=[NOTICE],
        changed_before_acting={NOTICE.text},
    )
    h = harness(as_internshala(app_config), portal)
    job_id = approved_job(h.store, portal="internshala")

    await h.daemon.apply_next()

    assert h.store.get_job(job_id).status_reason == (
        "Internshala's question changed while I was waiting"
    )


async def test_three_internshala_failures_point_to_inspecting_internshala(
    app_config: AppConfig,
) -> None:
    ids = ("101", "102", "103")
    portal = FakePortal(
        name="internshala",
        details={c: detail(card(c)) for c in ids},
        start=ApplyStartOutcome.SUBMITTED,
        confirm=False,
    )
    h = harness(as_internshala(app_config), portal)
    for job_id in ids:
        approved_job(h.store, job_id, portal="internshala")
    for _ in ids:
        assert await h.daemon.apply_next()
        h.clock.advance(minutes=5)

    pause_notice = sent_texts(h)[-1]
    assert "The Internshala page may have changed" in pause_notice
    assert "<code>uv run apply-sathi inspect internshala</code>" in pause_notice
