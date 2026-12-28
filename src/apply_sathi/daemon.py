"""The always-on loop: search, filter, score, ask for approval, apply, report."""

import asyncio
import contextlib
import logging
import random
from collections.abc import Awaitable, Callable, Mapping
from datetime import date, datetime, timedelta
from enum import StrEnum
from html import escape
from pathlib import Path

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page

from apply_sathi.answering import AnswerResolver, ResolvedAnswer, question_key
from apply_sathi.browser import TargetClosedError
from apply_sathi.claude.backend import (
    ClaudeAuthError,
    ClaudeInvalidOutput,
    ClaudeRefused,
    ClaudeRequestRejected,
    ClaudeTransient,
    ClaudeUsageLimited,
)
from apply_sathi.config import AppConfig
from apply_sathi.eligibility import assess_eligibility
from apply_sathi.filtering import apply_filters
from apply_sathi.portals.base import (
    ApplyStartOutcome,
    ApplyType,
    JobCard,
    JobDetail,
    JobPortal,
    OffSiteNavigation,
    PageLayoutChanged,
    PortalBlocked,
    Question,
    QuestionChanged,
    SaveCovered,
    TakenOverInBrowser,
    UnsupportedQuestion,
)
from apply_sathi.scheduler import (
    digest_due,
    due_search_slots,
    next_gap,
    start_of_day,
    within_active_hours,
)
from apply_sathi.scoring import Scorer
from apply_sathi.store import JobRecord, JobStatus, NewJob, Setting, Store, utc_now
from apply_sathi.telegram_bot import (
    ANSWERED_IN_BROWSER,
    RESUME_COMMAND,
    TODAY_STATUSES,
    TelegramGateway,
    TelegramUnavailable,
    format_digest,
    format_practice_run_summary,
)

logger = logging.getLogger(__name__)

MAX_QUESTIONS_PER_APPLY = 25
FAILURES_BEFORE_PAUSE = 3
# A job that closes the browser on every apply is requeued; after this many starts it fails.
MAX_APPLY_ATTEMPTS = 3
TAKEOVER_WITHOUT_SUCCESS = "you took over in Chrome and I saw no success message"
QUESTION_CHANGED = "{portal}'s question changed while I was waiting"


class QuestionsOutcome(StrEnum):
    ANSWERED = "answered"
    # The owner answered a question in the browser; the rest of the panel is theirs.
    TAKEN_OVER = "taken over"
    UNANSWERED = "unanswered"
    # The portal showed a different question with no sign of the owner; nothing was entered.
    QUESTION_CHANGED = "question changed"


RESUME_WHEN_FIXED = f"Once that is sorted, resume: {RESUME_COMMAND}"
SaveScreenshot = Callable[[str], Awaitable[Path | None]]


def failure_name(exc: Exception) -> str:
    """The error's type for alerts; Playwright's base error reads better as "PlaywrightError"."""
    return "PlaywrightError" if type(exc) is PlaywrightError else type(exc).__name__


def interrupted_apply_notice(job: JobRecord) -> str:
    return (
        f"🔄 I restarted while applying to {job.title} at {job.company}. "
        f"Please check it on the portal: {job.url}"
    )


def _job_from_card(portal: str, card: JobCard) -> NewJob:
    return NewJob(
        portal=portal,
        portal_job_id=card.portal_job_id,
        url=card.url,
        title=card.title,
        company=card.company,
        location=card.location,
        experience_text=card.experience_text,
        salary_text=card.salary_text,
        employment_text="",
        description="",
        apply_type="not_checked",
    )


def _job_from_detail(portal: str, detail: JobDetail) -> NewJob:
    card = detail.card
    return NewJob(
        portal=portal,
        portal_job_id=card.portal_job_id,
        url=card.url,
        title=card.title,
        company=card.company,
        location=card.location,
        experience_text=card.experience_text,
        salary_text=card.salary_text,
        employment_text=detail.employment_text,
        description=detail.description,
        apply_type=detail.apply_type.value,
    )


def _card_from_record(job: JobRecord) -> JobCard:
    return JobCard(
        portal_job_id=job.portal_job_id,
        url=job.url,
        title=job.title,
        company=job.company,
        location=job.location,
        experience_text=job.experience_text,
        salary_text=job.salary_text,
    )


class Daemon:
    def __init__(
        self,
        *,
        config: AppConfig,
        store: Store,
        scorer: Scorer,
        resolver: AnswerResolver,
        gateway: TelegramGateway,
        portals: Mapping[str, JobPortal],
        page: Page,
        save_screenshot: SaveScreenshot,
        clock: Callable[[], datetime] = utc_now,
        rng: random.Random | None = None,
        on_scheduled_search: Callable[[], None] | None = None,
    ) -> None:
        self._config = config
        self._store = store
        self._scorer = scorer
        self._resolver = resolver
        self._gateway = gateway
        self._portals = dict(portals)
        self._page = page
        self._save_screenshot = save_screenshot
        self._clock = clock
        self._rng = rng or random.Random()
        self._on_scheduled_search = on_scheduled_search
        self._blocked_until_search = False
        self._next_apply_at: datetime | None = None
        self._last_logged_error: str | None = None

    # ---- time and pause ------------------------------------------------------------------

    def _local_now(self) -> datetime:
        return self._clock().astimezone(self._config.search.schedule.tz)

    def paused_reason(self) -> str | None:
        return self._store.get_setting(Setting.PAUSED_REASON)

    async def pause(self, reason: str, next_step: str = RESUME_WHEN_FIXED) -> None:
        """Pause for `reason` (a plain clause, "I paused because ...") and say what to do next.

        `next_step` is static HTML; the reason is escaped because it can carry error text.
        """
        if self.paused_reason() == reason:
            return
        self._store.set_setting(Setting.PAUSED_REASON, reason)
        logger.warning("paused: %s", reason)
        await self._gateway.notify(
            f"⏸ I paused because {escape(reason, quote=False)}.\n{next_step}", html=True
        )

    async def check_logins(self, *, dry_run: bool = False) -> bool:
        """True when every portal is logged in; a logout pauses, except in a dry run."""
        for name, portal in self._portals.items():
            if await portal.is_logged_in(self._page):
                continue
            reason = f"you are logged out of {name.capitalize()}"
            if dry_run:
                logger.warning("dry run stopped: %s", reason)
                await self._gateway.notify(
                    f"⏸ The practice run stopped because {reason}.\n"
                    "Log in again in the apply-sathi Chrome window, then run it again."
                )
            else:
                await self.pause(
                    reason,
                    f"Log in again in the apply-sathi Chrome window, then resume: {RESUME_COMMAND}",
                )
            return False
        return True

    async def logged_in(self) -> bool:
        """Check every portal login; a logout or a failed check pauses. True when not paused."""
        try:
            await self.check_logins()
        except TargetClosedError:
            raise
        except (PlaywrightError, PageLayoutChanged) as exc:
            await self.pause(f"I could not check your login ({failure_name(exc)})")
        return not self.paused_reason()

    async def _on_block(self, portal_name: str, exc: PortalBlocked) -> None:
        reason = f"{portal_name.capitalize()} showed a {exc.kind} check"
        if self._config.search.behaviour.on_block == "pause":
            await self.pause(
                reason,
                f"Clear it in the apply-sathi browser window, then resume: {RESUME_COMMAND}",
            )
            return
        self._blocked_until_search = True
        logger.warning("%s; waiting for the next search time", reason)
        await self._gateway.notify(
            f"⚠️ {reason}, so I'll stop for now and try again at the next search time."
        )

    # ---- search, filter, score, approve --------------------------------------------------

    async def search_and_score(self, *, dry_run: bool = False) -> None:
        for name, portal in self._portals.items():
            settings = self._config.search.portals[name]
            for url in settings.search_urls:
                try:
                    await self._discover(portal, str(url), settings.max_result_pages_per_search)
                except PortalBlocked as exc:
                    await self._on_block(name, exc)
                    return
                except TargetClosedError:
                    raise
                except (PageLayoutChanged, PlaywrightError) as exc:
                    logger.warning("search on %s failed: %s", name, exc)
                    await self._gateway.notify(
                        f"⚠️ Searching {escape(name.capitalize(), quote=False)} failed "
                        f"({type(exc).__name__}). The page may have changed. "
                        f"Check it: <code>uv run apply-sathi inspect {escape(name, quote=False)}"
                        "</code>",
                        html=True,
                    )
        scored = await self._score_discovered(dry_run=dry_run)
        await self._request_approvals(dry_run=dry_run, only=set(scored) if dry_run else None)

    async def _discover(self, portal: JobPortal, url: str, max_pages: int) -> None:
        filters = self._config.search.filters
        search_url = portal.search_url(url, filters.salary_lpa)
        logger.debug("searching %s at %s", portal.name, search_url)
        for card in await portal.search(self._page, search_url, max_pages):
            if self._store.has_job(portal.name, card.portal_job_id):
                continue
            early = apply_filters(
                title=card.title,
                company=card.company,
                experience_text=card.experience_text,
                salary_text=card.salary_text,
                employment_text="",
                description="",
                total_experience_years=self._config.profile.facts.total_experience_years,
                filters=filters,
            )
            if not early.passed:
                self._store.add_job(
                    _job_from_card(portal.name, card), JobStatus.SKIPPED_FILTERED, early.reason
                )
                continue
            try:
                detail = await portal.get_job(self._page, card)
            except OffSiteNavigation as exc:
                logger.warning(
                    "%s job %s skipped, it redirects: %s", portal.name, card.portal_job_id, exc
                )
                self._store.add_job(
                    _job_from_card(portal.name, card),
                    JobStatus.SKIPPED_EXTERNAL,
                    f"redirects off {portal.name.capitalize()}",
                )
                continue
            except PageLayoutChanged as exc:
                logger.warning(
                    "%s job %s skipped for now: %s", portal.name, card.portal_job_id, exc
                )
                continue
            status, reason = self._triage(detail)
            self._store.add_job(_job_from_detail(portal.name, detail), status, reason)

    def _triage(self, detail: JobDetail) -> tuple[JobStatus, str]:
        match detail.apply_type:
            case ApplyType.EXTERNAL:
                return JobStatus.SKIPPED_EXTERNAL, "apply on company site"
            case ApplyType.ALREADY_APPLIED:
                return JobStatus.SKIPPED_FILTERED, "already applied on the portal"
            case ApplyType.UNAVAILABLE:
                return JobStatus.SKIPPED_FILTERED, "no apply button"
        card = detail.card
        decision = apply_filters(
            title=card.title,
            company=card.company,
            experience_text=card.experience_text,
            salary_text=card.salary_text,
            employment_text=detail.employment_text,
            description=detail.description,
            total_experience_years=self._config.profile.facts.total_experience_years,
            filters=self._config.search.filters,
        )
        if not decision.passed:
            return JobStatus.SKIPPED_FILTERED, decision.reason
        return JobStatus.DISCOVERED, ""

    async def _score_discovered(self, *, dry_run: bool) -> list[int]:
        threshold = self._config.search.scoring.apply_threshold
        auto = self._config.search.behaviour.approval_mode == "auto_when_confident"
        scored: list[int] = []
        pending = self._store.jobs_with_status(JobStatus.DISCOVERED)
        if pending:
            logger.info("Scoring %d discovered jobs", len(pending))
        for index, job in enumerate(pending, start=1):
            logger.info("Scoring job %d/%d (id %d)", index, len(pending), job.id)
            try:
                assessment = await self._scorer.score(
                    job, lambda score, job_id=job.id: self._store.record_first_pass(job_id, score)
                )
            except (ClaudeRefused, ClaudeInvalidOutput) as exc:
                self._store.transition(
                    job.id, JobStatus.SKIPPED_LOW_FIT, f"could not be scored ({type(exc).__name__})"
                )
                continue
            except ClaudeTransient as exc:
                logger.warning("job %s: scoring deferred: %s", job.id, exc)
                continue
            except ClaudeUsageLimited as exc:
                await self._usage_limited(exc)
                break
            except ClaudeRequestRejected as exc:
                await self.pause(
                    str(exc),
                    f"Resume after correcting the AI request: {RESUME_COMMAND}",
                )
                break
            except ClaudeAuthError as exc:
                provider = "Claude" if self._config.ai.provider == "claude" else "The AI provider"
                await self.pause(
                    f"{provider} did not accept its sign-in ({exc})",
                    f"Fix the AI provider sign-in first, then resume: {RESUME_COMMAND}",
                )
                break
            eligibility = assess_eligibility(
                assessment.eligibility, job.description, self._config.profile.facts
            )
            if eligibility.skip_reasons:
                logger.info(
                    "job %s: skipped on %d eligibility rule(s)",
                    job.id,
                    len(eligibility.skip_reasons),
                )
                self._store.transition(
                    job.id, JobStatus.SKIPPED_FILTERED, "; ".join(eligibility.skip_reasons)
                )
                continue
            self._store.record_score(
                job.id,
                final_score=assessment.score,
                track=assessment.track,
                fits=assessment.fits,
                mismatches=assessment.mismatches,
                not_stated=assessment.not_stated,
                verdict=assessment.verdict,
                eligibility_checks=eligibility.checks,
            )
            scored.append(job.id)
            if assessment.score < threshold:
                self._store.transition(
                    job.id, JobStatus.SKIPPED_LOW_FIT, f"score {assessment.score} below {threshold}"
                )
            elif auto and not dry_run:
                self._store.transition(job.id, JobStatus.APPROVED, "auto-approved above threshold")
        return scored

    async def _usage_limited(self, exc: ClaudeUsageLimited) -> None:
        today = self._local_now().date().isoformat()
        logger.warning("AI usage limited: %s", exc)
        if self._store.get_setting(Setting.USAGE_LIMIT_ALERT_DAY) == today:
            return
        self._store.set_setting(Setting.USAGE_LIMIT_ALERT_DAY, today)
        await self._gateway.notify(
            f"⏳ The AI provider reached a usage limit ({exc}). "
            "I'll score the rest at the next search time."
        )

    async def _request_approvals(self, *, dry_run: bool, only: set[int] | None) -> None:
        sent = False
        for job in self._store.jobs_with_status(JobStatus.SCORED):
            if only is not None and job.id not in only:
                continue
            try:
                message_id = await self._gateway.request_approval(job, dry_run=dry_run)
            except TelegramUnavailable as exc:
                logger.warning("approval requests deferred, Telegram unavailable: %s", exc)
                break
            if not dry_run:
                self._store.mark_approval_sent(job.id, message_id)
                sent = True
        if sent:
            await self._gateway.refresh_counter()

    async def dry_run(self) -> None:
        started = self._clock()
        if self.paused_reason():
            logger.warning("dry run skipped: %s", self.paused_reason())
            return
        if not await self.check_logins(dry_run=True):
            return
        await self.search_and_score(dry_run=True)
        if self.paused_reason():
            return
        summary = format_practice_run_summary(self._store.status_counts_since(started))
        await self._gateway.notify(summary)

    # ---- applying ------------------------------------------------------------------------

    async def apply_next(self) -> bool:
        if self.paused_reason() or self._blocked_until_search:
            return False
        local = self._local_now()
        if not within_active_hours(local, self._config.search.schedule.active_hours):
            return False
        if self._next_apply_at is not None and self._clock() < self._next_apply_at:
            return False
        today = local.date()
        if self._store.applied_count(today) >= self._config.search.limits.daily_apply_cap:
            return False
        job = self._next_approved(today)
        if job is None:
            return False
        if job.apply_attempts >= MAX_APPLY_ATTEMPTS:
            await self._give_up(job)
            return True
        if not await self.logged_in():
            return False
        attempted = True
        try:
            attempted = await self._apply(job, today)
        finally:
            if attempted:
                gap = next_gap(self._rng, self._config.search.limits.gap_seconds)
                self._next_apply_at = self._clock() + gap
        return True

    def _next_approved(self, today: date) -> JobRecord | None:
        enabled = self._config.enabled_portals()
        for job in self._store.jobs_with_status(JobStatus.APPROVED):
            settings = enabled.get(job.portal)
            if settings is None or job.portal not in self._portals:
                continue
            if self._store.applied_count(today, job.portal) < settings.daily_apply_cap:
                return job
        return None

    async def _apply(self, job: JobRecord, today: date) -> bool:
        """Apply to one approved job.

        Returns False only when the portal shows an earlier application: nothing was attempted,
        so no apply cap is used and no gap is needed before the next job.
        """
        portal = self._portals[job.portal]
        self._store.transition(job.id, JobStatus.APPLYING)
        logger.info("job %s: applying", job.id)
        await self._show_status(job.id)
        may_have_applied = False
        try:
            detail = await portal.get_job(self._page, _card_from_record(job))
            if detail.apply_type is ApplyType.ALREADY_APPLIED:
                self._store.mark_already_applied(job.id)
                logger.info("job %s: already applied on the portal", job.id)
                await self._show_status(job.id)
                return False
            if detail.apply_type is not ApplyType.EASY:
                await self._needs_human(job, "the apply option on this job changed")
                return True
            may_have_applied = True
            outcome = await portal.start_apply(self._page)
            questions = QuestionsOutcome.ANSWERED
            if outcome is ApplyStartOutcome.QUESTIONS:
                questions = await self._answer_questions(portal, job)
            if questions is QuestionsOutcome.UNANSWERED:
                await self._abandon(portal)
                await self._needs_human(job, "a question needs your answer")
                return True
            if questions is QuestionsOutcome.QUESTION_CHANGED:
                await self._abandon(portal)
                await self._needs_human(
                    job, QUESTION_CHANGED.format(portal=job.portal.capitalize())
                )
                return True
            if questions is QuestionsOutcome.ANSWERED and outcome is ApplyStartOutcome.QUESTIONS:
                try:
                    await portal.submit_application(self._page)
                except TakenOverInBrowser:
                    logger.info("job %s: you changed the form in the browser before Submit", job.id)
                    questions = QuestionsOutcome.TAKEN_OVER
            if questions is QuestionsOutcome.TAKEN_OVER:
                # The page is the owner's now: it stays open, and only the result is watched.
                if not await portal.wait_for_takeover_result(
                    self._page, self._resolver.reply_timeout_seconds
                ):
                    await self._needs_human(job, TAKEOVER_WITHOUT_SUCCESS)
                    return True
            elif not await portal.confirm_applied(self._page):
                may_have_applied = False
                raise PageLayoutChanged("no success message after applying")
        except PortalBlocked as exc:
            await self._needs_human(job, f"{job.portal.capitalize()} showed a {exc.kind} check")
            await self._on_block(job.portal, exc)
            return True
        except OffSiteNavigation as exc:
            logger.warning("job %s: %s", job.id, exc)
            await self._abandon(portal)
            await self._needs_human(job, f"the apply page took me off {job.portal.capitalize()}")
            return True
        except UnsupportedQuestion as exc:
            logger.warning("job %s: %s", job.id, exc)
            await self._abandon(portal)
            await self._needs_human(
                job,
                "a question has an input I cannot fill in (like a dropdown, or unclear tick-boxes)",
            )
            return True
        except TargetClosedError:
            self._store.transition(job.id, JobStatus.APPROVED, "the browser closed while applying")
            logger.warning("job %s: the browser closed while applying; it stays queued", job.id)
            await self._show_status(job.id)
            raise
        except SaveCovered as exc:
            logger.warning("job %s: %s", job.id, exc)
            await self._hand_over_covered_save(portal, job)
            return True
        except (PageLayoutChanged, PlaywrightError) as exc:
            if not (may_have_applied and await self._shows_applied(portal, job)):
                await self._failed(portal, job, exc)
                return True
            logger.info("job %s: %s, but the portal shows the apply went through", job.id, exc)
        except Exception as exc:
            logger.warning(
                "job %s: unexpected error while applying (%s)", job.id, type(exc).__name__
            )
            await self._abandon(portal)
            await self._needs_human(job, "something unexpected happened while applying")
            raise
        self._store.mark_applied(job.id, today)
        self._store.set_setting(Setting.CONSECUTIVE_FAILURES, "0")
        logger.info("job %s: applied", job.id)
        await self._show_status(job.id, f"✅ Applied to {job.title} at {job.company}.", silent=True)
        return True

    async def _give_up(self, job: JobRecord) -> None:
        reason = f"apply stopped {MAX_APPLY_ATTEMPTS} times (browser closed)"
        self._store.transition(job.id, JobStatus.FAILED, reason)
        logger.warning("job %s failed: %s", job.id, reason)
        await self._show_status(
            job.id,
            f"❌ I gave up on {job.title} at {job.company}: {reason}.\nOpen it: {job.url}",
        )

    async def _answer_questions(self, portal: JobPortal, job: JobRecord) -> QuestionsOutcome:
        seen: set[str] = set()
        for _ in range(MAX_QUESTIONS_PER_APPLY):
            try:
                question = await portal.read_question(self._page)
            except TakenOverInBrowser:
                logger.info("job %s: you changed the form in the browser", job.id)
                return QuestionsOutcome.TAKEN_OVER
            if question is None:
                return QuestionsOutcome.ANSWERED
            key = question_key(question)
            if key in seen:
                raise PageLayoutChanged("the same question appeared twice")
            seen.add(key)
            answered_in_browser, answer = await self._resolve_unless_taken_over(
                portal, job, question
            )
            if answered_in_browser:
                logger.info("job %s: you answered a question in the browser", job.id)
                return QuestionsOutcome.TAKEN_OVER
            if answer is None:
                return QuestionsOutcome.UNANSWERED
            try:
                if answer.file is not None:
                    await portal.upload_file(self._page, question, answer.file)
                else:
                    await portal.answer_question(self._page, question, answer.text)
            except TakenOverInBrowser:
                logger.info("job %s: you answered a question in the browser", job.id)
                return QuestionsOutcome.TAKEN_OVER
            except QuestionChanged:
                logger.info("job %s: the question changed before I answered it", job.id)
                return QuestionsOutcome.QUESTION_CHANGED
            self._store.log_answer(job.id, question.text, answer.source, answer.text)
            logger.info("job %s: answered a question (%s)", job.id, answer.source)
        raise PageLayoutChanged(f"more than {MAX_QUESTIONS_PER_APPLY} questions")

    async def _resolve_unless_taken_over(
        self, portal: JobPortal, job: JobRecord, question: Question
    ) -> tuple[bool, ResolvedAnswer | None]:
        """Find the answer while watching the page for the owner answering it in the browser.

        Returns (True, None) when the page moved on first; any answer found by then is dropped,
        since it would land on the next question. Neither wait outlives this call.
        """
        resolving = asyncio.create_task(self._resolver.resolve(job, question))
        watching = asyncio.create_task(portal.watch_for_takeover(self._page))
        try:
            await asyncio.wait({resolving, watching}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            resolving.cancel()
            watching.cancel()
            await asyncio.gather(resolving, watching, return_exceptions=True)
            raise
        if watching.done():
            taken_over = watching.exception() is None
            resolving.cancel(ANSWERED_IN_BROWSER if taken_over else None)
            await asyncio.gather(resolving, return_exceptions=True)
            watching.result()  # re-raises a failed watch, e.g. a closed browser
            return True, None
        watching.cancel()
        await asyncio.gather(watching, return_exceptions=True)
        return False, resolving.result()

    async def _needs_human(self, job: JobRecord, reason: str) -> None:
        self._store.transition(job.id, JobStatus.NEEDS_HUMAN, reason)
        logger.info("job %s: needs a human: %s", job.id, reason)
        await self._show_status(
            job.id, f"🙋 I need you for {job.title} at {job.company}: {reason}.\nOpen it: {job.url}"
        )

    async def _show_status(
        self, job_id: int, announcement: str | None = None, *, silent: bool = False
    ) -> None:
        """Edit the job's Telegram card to its stored status, with an optional reply to it."""
        await self._gateway.update_card(self._store.get_job(job_id), announcement, silent=silent)

    async def _abandon(self, portal: JobPortal) -> None:
        """Leave the apply page without submitting; a failure here must not hide the real error."""
        try:
            await portal.abandon_apply(self._page)
        except Exception as exc:
            logger.warning("could not abandon the apply page: %s", exc)

    async def _shows_applied(self, portal: JobPortal, job: JobRecord) -> bool:
        """After an error once the apply started: does the portal show it went through?

        A raw page error (a page replaced by the confirmation page, say) is not proof that the
        application failed. The check is bounded; any error from it means "not shown".
        """
        try:
            return await portal.confirm_applied(self._page)
        except (PlaywrightError, PageLayoutChanged, PortalBlocked, OffSiteNavigation) as exc:
            logger.warning("job %s: could not check whether it was applied (%s)", job.id, exc)
            return False

    async def _hand_over_covered_save(self, portal: JobPortal, job: JobRecord) -> None:
        """Something covers Save and no known block explains it: the owner must look at the page."""
        screenshot = await self._save_screenshot(f"job-{job.id}")
        await self._abandon(portal)
        where = f" (screenshot: {screenshot})" if screenshot else ""
        await self._needs_human(job, f"something covers the Save button{where}")

    async def _failed(self, portal: JobPortal, job: JobRecord, exc: Exception) -> None:
        reason = f"{type(exc).__name__}: {exc}"[:300]
        self._store.transition(job.id, JobStatus.FAILED, reason)
        screenshot = await self._save_screenshot(f"job-{job.id}")
        await self._abandon(portal)
        failures = int(self._store.get_setting(Setting.CONSECUTIVE_FAILURES) or 0) + 1
        self._store.set_setting(Setting.CONSECUTIVE_FAILURES, str(failures))
        logger.warning("job %s failed (%d in a row): %s", job.id, failures, reason)
        where = f" I saved a screenshot: {screenshot}" if screenshot else ""
        await self._show_status(
            job.id, f"❌ I couldn't apply to {job.title} at {job.company}.{where}"
        )
        if failures >= FAILURES_BEFORE_PAUSE:
            await self.pause(
                f"{failures} applications failed in a row",
                f"The {job.portal.capitalize()} page may have changed. Check it: "
                f"<code>uv run apply-sathi inspect {job.portal}</code>, "
                f"then resume: {RESUME_COMMAND}",
            )

    # ---- tick and loop -------------------------------------------------------------------

    async def tick(self) -> None:
        await self._expire_approvals()
        if not self.paused_reason():
            local = self._local_now()
            today = local.date()
            slots = due_search_slots(
                local,
                self._config.search.schedule.search_times,
                lambda slot: self._store.search_ran(today, slot),
            )
            if slots and await self.logged_in():
                self._blocked_until_search = False
                if self._on_scheduled_search is not None:
                    self._on_scheduled_search()
                await self.search_and_score()
                for slot in slots:
                    self._store.mark_search_ran(today, slot)
            await self.apply_next()
        await self._send_digest_if_due()

    async def _expire_approvals(self) -> None:
        hours = self._config.search.limits.approval_expiry_hours
        for job in self._store.expire_stale_approvals(self._clock() - timedelta(hours=hours)):
            await self._gateway.update_card(job)

    async def _send_digest_if_due(self) -> None:
        local = self._local_now()
        last = self._store.get_setting(Setting.LAST_DIGEST_DAY)
        if not digest_due(local, self._config.search.schedule.digest_time, last):
            return
        since = start_of_day(local)
        text = format_digest(
            local.date(),
            self._store.status_counts_since(since),
            touched=self._store.jobs_updated_since(since, TODAY_STATUSES),
            external=self._store.jobs_updated_since(since, [JobStatus.SKIPPED_EXTERNAL]),
            needs_human=self._store.jobs_updated_since(since, [JobStatus.NEEDS_HUMAN]),
            paused_reason=self.paused_reason(),
        )
        if await self._gateway.notify(text, silent=True, html=True):
            self._store.set_setting(Setting.LAST_DIGEST_DAY, local.date().isoformat())

    async def run_forever(self, stop: asyncio.Event, tick_seconds: float = 30.0) -> None:
        """Tick until stopped. A closed browser ends the run: only a restart recovers it."""
        while not stop.is_set():
            try:
                await self._tick_until_stopped(stop)
            except TargetClosedError:
                raise
            except Exception as exc:
                await self._on_unexpected_error(exc)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), tick_seconds)

    async def _tick_until_stopped(self, stop: asyncio.Event) -> None:
        """Run one tick, but give up promptly when told to stop, even during a Telegram question."""
        tick = asyncio.create_task(self.tick())
        stopped = asyncio.create_task(stop.wait())
        try:
            await asyncio.wait({tick, stopped}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            # run_forever itself was cancelled: never leave the tick running un-awaited.
            tick.cancel()
            await asyncio.gather(tick, return_exceptions=True)
            raise
        finally:
            stopped.cancel()
        tick.cancel()  # does nothing when the tick already finished
        try:
            await tick  # a finished tick re-raises its own error here
        except asyncio.CancelledError:
            logger.info("stopped in the middle of a tick")
            await self._recover_interrupted("the service stopped", notify=True)

    async def _recover_interrupted(self, cause: str, *, notify: bool = False) -> None:
        """Move jobs left mid-apply to needs_human; `notify` also pings the owner to check them."""
        for job in self._store.recover_interrupted():
            logger.warning("job %s moved to needs_human: %s", job.id, cause)
            await self._gateway.update_card(job, interrupted_apply_notice(job) if notify else None)

    async def _on_unexpected_error(self, exc: Exception) -> None:
        already_paused = self.paused_reason() is not None
        summary = f"{type(exc).__name__}: {exc}"
        if not already_paused or summary != self._last_logged_error:
            logger.error("unexpected error in the main loop", exc_info=exc)
            self._last_logged_error = summary
        await self._recover_interrupted("an error interrupted it")
        if not already_paused:
            await self.pause(
                "something unexpected went wrong (details are in data/logs/apply-sathi.log)"
            )
