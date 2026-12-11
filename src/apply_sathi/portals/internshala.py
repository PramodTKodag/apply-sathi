"""Everything Internshala-specific: selectors, URL helpers, block detection and page actions."""

import asyncio
import logging
import random
import re
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlunparse

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Locator, Page
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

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
    QuestionKind,
    TakenOverInBrowser,
    UnsupportedQuestion,
    decode_choices,
    is_https_url_on,
    options_are_distinct,
)
from apply_sathi.salary import SalaryRange

logger = logging.getLogger(__name__)

INTERNSHALA_HOSTS = frozenset({"internshala.com", "www.internshala.com"})
LOGIN_URL = "https://internshala.com/login/student"
# The first path segment of a search link; a listing slug must follow it.
SEARCH_SECTIONS = ("internships", "jobs", "fresher-jobs")
INTERNSHIP_PATH = "/internship/detail/"
JOB_PATH = "/job/detail/"
# Where a job's Apply now link goes; the last segment is the job's name, as in its page URL.
INTERSTITIAL_PATH = "/student/interstitial/application/"
# The student's own resume, where the interstitial leads and the Proceed button is.
RESUME_PATH = "/student/resume"
# The full-page application form of one job; the last segment is the job's name.
APPLICATION_FORM_PATH = "/application/form/"

# Listing pages
CARD = "div.individual_internship[internshipid][data-href]"
CARD_TITLE = "h2.job-internship-name"
CARD_COMPANY = "p.company-name"
CARD_LOCATION = ".row-1-item.locations"
CARD_STIPEND = "span.stipend"
# A job card shows its salary twice; only the narrow-screen copy (hidden on desktop) says /year.
CARD_JOB_SALARY = ".row-1-item span.mobile"
CARD_EXPERIENCE = ".row-1-item:has(.ic-16-briefcase)"
# Cards after this banner are filler that does not match the search.
NO_MORE_RESULTS_BANNER = ".no_opening_banner_container"
# Job page
DETAIL_VIEW = "#details_container .detail_view"
DESCRIPTION = f"{DETAIL_VIEW} .internship_details"
FACT_ITEM = f"{DETAIL_VIEW} .other_detail_item"
FACT_HEADING = ".item_heading"
FACT_BODY = ".item_body"
# Unverified: the "Part time" label on a job page.
JOB_TYPE_LABEL = f"{DETAIL_VIEW} div.status-li > span"
# A job page links to its application in several places (top, narrow screens, bottom).
APPLY_NOW_LINK = f'#details_container a[href^="{INTERSTITIAL_PATH}"]'
# The button of a job that needs a paid Internshala subscription.
PRO_LOCKED_BUTTON = "button.pro_locked_container"
# Unverified: the disabled apply control of a job applied to before.
ALREADY_APPLIED = (
    f'{DETAIL_VIEW} button:disabled:text-matches("already applied", "i"), '
    f'{DETAIL_VIEW} input:disabled[value*="already applied" i]'
)
# Unverified: a closed posting. Live pages carry #status "active"; the closed value is unknown.
CLOSED_MARKER = (
    f'{DETAIL_VIEW} input#status:not([value="active"]), '
    f'{DETAIL_VIEW} :text-matches("applications (are|for this (job|internship) have) closed", "i")'
)
# Unverified: apply controls other than Apply now (a multi-step or company-site apply).
OTHER_APPLY_CONTROL = f"{DETAIL_VIEW} a.proceed-cta, {DETAIL_VIEW} button.proceed-btn"
# Session and challenges
# Unverified: where a signed-in student lands; the login page sends a signed-out one away.
DASHBOARD_URL = "https://internshala.com/student/dashboard"
# Unverified: links only a signed-in student sees.
LOGGED_IN_MARKER = 'a[href*="/logout"], a[href*="/student/dashboard"]'
# Visible challenges only: the invisible reCAPTCHA Enterprise frames sit on most pages.
CAPTCHA_MARKER = (
    'iframe[src*="recaptcha"][title*="challenge"]:visible, '
    'iframe[src*="recaptcha"][src*="bframe"]:visible'
)
# Page regions with third-party job text; detect_block strips them before phrase matching.
CHALLENGE_TEXT_EXCLUDE = f"div.internship_details, {CARD}"

SEARCH_SELECTORS = {
    "card": CARD,
    "card title": f"{CARD} {CARD_TITLE}",
    "card company": f"{CARD} {CARD_COMPANY}",
    "card location": f"{CARD} {CARD_LOCATION}",
    "card stipend (only internship pages)": f"{CARD} {CARD_STIPEND}",
    "card salary (only job pages)": f"{CARD} {CARD_JOB_SALARY}",
    "card experience (only job pages)": f"{CARD} {CARD_EXPERIENCE}",
    "end-of-results banner (only some pages)": NO_MORE_RESULTS_BANNER,
    "logged-in marker": LOGGED_IN_MARKER,
}
JOB_SELECTORS = {
    "job details": DETAIL_VIEW,
    "job description": DESCRIPTION,
    "key facts": FACT_ITEM,
    "apply now link": APPLY_NOW_LINK,
    "pro-locked apply button (only locked jobs)": f"{APPLY_NOW_LINK} {PRO_LOCKED_BUTTON}",
    "already-applied button (only applied jobs)": ALREADY_APPLIED,
    "closed-posting marker (only closed jobs)": CLOSED_MARKER,
    "other apply control (only non-easy jobs)": OTHER_APPLY_CONTROL,
    "job type label (only some jobs)": JOB_TYPE_LABEL,
}

# Resume page
PROCEED_BUTTON = "button.proceed-btn"
# Apply form page
FORM = "form#application-form"
COVER_LETTER_HOLDER = "#cover_letter_holder"
AVAILABILITY = "#confirm_availability_container"
EMPLOYER_QUESTION = ".form-group.additional_question"
# The parts of the form that ask something, in page order.
FIELD = f"{COVER_LETTER_HOLDER}, {AVAILABILITY}, {EMPLOYER_QUESTION}"
COVER_LETTER_EDITOR = ".ql-editor"
# The hidden textarea the form sends; the editor's script copies the letter into it.
COVER_LETTER_TEXTAREA = 'textarea[name="cover_letter"]'
COVER_LETTER_MAX_CHARS = 2048
# The cover letter's question text sits beside the editor, in the same form group.
COVER_LETTER_LABEL = f".form-group:has({COVER_LETTER_HOLDER}) > .assessment_question label"
AVAILABILITY_OPTION = 'input[name="confirm_availability"]'
AVAILABILITY_LABEL = f"{AVAILABILITY} .question-heading"
# An employer question's text.
QUESTION_LABEL = ".assessment_question label"
RADIO_INPUT = 'input[type="radio"]'
CHECKBOX_INPUT = 'input[type="checkbox"]'
TEXT_ANSWER = "textarea"
# Employer-question inputs the bot cannot fill in: dropdowns, dates, files, one-line inputs.
UNSUPPORTED_INPUT = 'select, input:not([type="radio"]):not([type="checkbox"]):not([type="hidden"])'
# A further input a choice opened (a reason, a date, a notice period).
FURTHER_INPUT = (
    "textarea:visible, select:visible, "
    'input:not([type="radio"]):not([type="checkbox"]):not([type="hidden"]):visible'
)
SUBMIT_BUTTON = f"{FORM} #submit"
# What the owner can change in the form. The hidden cover_letter textarea only mirrors the editor.
FORM_STATE_INPUTS = (
    'input:not([type="hidden"]):not([type="submit"]):not([type="button"]), '
    'textarea:not([name="cover_letter"]), select, .ql-editor'
)

APPLY_FORM_SELECTORS = {
    "apply form": FORM,
    "cover letter editor (only some forms)": f"{FORM} {COVER_LETTER_HOLDER} {COVER_LETTER_EDITOR}",
    "cover letter label (only some forms)": f"{FORM} {COVER_LETTER_LABEL}",
    "availability options (only some forms)": f"{FORM} {AVAILABILITY_OPTION}",
    "availability question (only some forms)": f"{FORM} {AVAILABILITY_LABEL}",
    "employer question (only some forms)": f"{FORM} {EMPLOYER_QUESTION}",
    "employer question text (only some forms)": f"{FORM} {QUESTION_LABEL}",
    "submit button": SUBMIT_BUTTON,
}

_PAGE_SUFFIX = re.compile(r"/page-\d+/?$")
# Unverified: no limit notice was seen; these are the phrases such a notice would use.
_LIMIT_PHRASES = (
    "you cannot apply",
    "you can't apply",
    "application limit",
    "maximum number of applications",
)
_MAX_BODY_TEXT = 20_000
# Page text with third-party job content and non-visible markup removed, so job text that
# mentions limits can never be mistaken for a notice.
_TEXT_OUTSIDE_JOB_CONTENT = """(body, exclude) => {
    const copy = body.cloneNode(true);
    copy.querySelectorAll(exclude).forEach((node) => node.remove());
    return copy.textContent || "";
}"""
_NON_VISIBLE_MARKUP = "script, style, noscript, template"
# [cards before the end-of-results banner, whether the banner is there], in document order.
_CARDS_BEFORE_BANNER = """([card, banner]) => {
    let cards = 0;
    for (const element of document.querySelectorAll(`${card}, ${banner}`)) {
        if (element.matches(banner)) return [cards, true];
        cards += 1;
    }
    return [cards, false];
}"""
_POLL_MS = 50
# How often the bot checks the page while the owner works in the browser.
_TAKEOVER_POLL_MS = 1_000
# Each input's label text, so an option's index always matches its input.
_LABEL_TEXTS = """(inputs) => inputs.map(
    (input) => [...input.labels].map((label) => label.innerText).join(" ")
)"""
_FIRST_LABEL = "(input) => input.labels[0] ?? null"
_MATCHES = "(element, selector) => element.matches(selector)"
# What the owner could have changed in the open form, or null when no form is shown.
_FORM_STATE = """([formSelector, inputSelector]) => {
    const form = document.querySelector(formSelector);
    if (!form || !form.checkVisibility()) return null;
    return [...form.querySelectorAll(inputSelector)].map((element) =>
        element.isContentEditable ? element.innerText
            : element.type === "radio" || element.type === "checkbox" ? String(element.checked)
            : element.value
    );
}"""


def is_internshala_url(url: str) -> bool:
    """True only for an https URL whose host is exactly an Internshala host."""
    return is_https_url_on(url, INTERNSHALA_HOSTS)


def job_slug(url: str) -> str:
    """A job's name: the last segment of its page URL, which its apply links and form repeat."""
    return urlparse(url).path.rstrip("/").rpartition("/")[2]


def search_link_problem(url: str) -> str | None:
    """Why `url` is not a usable Internshala listing link, or None when it is."""
    if not is_internshala_url(url):
        return "must be an https://internshala.com link"
    parsed = urlparse(url)
    if parsed.query or "?" in url:
        return "must not have a ?… part; put filters in the path, like /stipend-10000/"
    segments = [segment for segment in parsed.path.split("/") if segment]
    if len(segments) < 2 or segments[0] not in SEARCH_SECTIONS:
        return "must be a listing under /internships/, /jobs/ or /fresher-jobs/"
    return None


def paged_url(url: str, page_number: int) -> str:
    """Internshala pages results with a path segment: /<listing>/page-2/."""
    if page_number < 1:
        raise ValueError("page numbers start at 1")
    if page_number == 1:
        return url
    parsed = urlparse(url)
    return urlunparse(parsed._replace(path=f"{parsed.path.rstrip('/')}/page-{page_number}/"))


def listing_path(url: str) -> str:
    """The listing a URL shows: its path without a page-N part or a trailing slash."""
    return _PAGE_SUFFIX.sub("", urlparse(url).path).rstrip("/")


def job_url(page_url: str, href: str) -> str | None:
    """The job page a card links to, without query or fragment; None unless on Internshala."""
    url = urlunparse(urlparse(urljoin(page_url, href))._replace(query="", fragment=""))
    path = urlparse(url).path
    if not is_internshala_url(url) or not path.startswith((INTERNSHIP_PATH, JOB_PATH)):
        return None
    return url


def classify_block(url: str, visible_text: str, *, captcha_present: bool) -> BlockKind | None:
    if captcha_present:
        return BlockKind.CAPTCHA
    segments = [segment for segment in urlparse(url).path.lower().split("/") if segment]
    if segments and segments[0] == "login":
        return BlockKind.LOGIN
    text = visible_text.lower()
    if any(phrase in text for phrase in _LIMIT_PHRASES):
        return BlockKind.LIMIT
    return None


async def _text(locator: Locator) -> str:
    if await locator.count() == 0:
        return ""
    return " ".join((await locator.first.inner_text()).split())


def _same_text(left: str, right: str) -> bool:
    return left.split() == right.split()


async def _form_open(page: Page) -> bool:
    return await page.locator(FORM).first.is_visible()


async def _form_closed(page: Page) -> bool:
    return not await _form_open(page)


async def _resume_page_ready(page: Page) -> bool:
    on_resume_page = urlparse(page.url).path.rstrip("/") == RESUME_PATH
    return on_resume_page and await page.locator(PROCEED_BUTTON).filter(visible=True).count() > 0


async def _apply_step_reached(page: Page) -> bool:
    return await _resume_page_ready(page) or await _form_open(page)


async def _is_pro_locked(link: Locator) -> bool:
    return await link.locator(PRO_LOCKED_BUTTON).count() > 0


async def _choice_inputs(field: Locator, question: Question) -> Locator:
    """The field's option inputs, by the selector its options were read with, so an unrelated
    input in the field can never shift which option is chosen or read back."""
    if await field.evaluate(_MATCHES, AVAILABILITY):
        return field.locator(AVAILABILITY_OPTION)
    multi = question.kind is QuestionKind.MULTI_CHOICE
    return field.locator(CHECKBOX_INPUT if multi else RADIO_INPUT)


class InternshalaPortal:
    name = "internshala"
    login_url = LOGIN_URL
    search_selectors = SEARCH_SELECTORS
    job_selectors = JOB_SELECTORS
    # Opening the form only runs Internshala's education check; it never sends an application.
    can_inspect_apply_form = True
    apply_form_selectors = APPLY_FORM_SELECTORS

    def __init__(
        self,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
        wait_timeout_ms: int = 15_000,
    ) -> None:
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._timeout_ms = wait_timeout_ms
        # The job page last opened: confirm_applied reloads it.
        self._job_url: str | None = None
        # Positions (among the form's fields) of the fields the bot has filled in.
        self._handled: set[int] = set()
        # The field read last, and the form as it was then: the takeover baseline.
        self._current: int | None = None
        self._state_at_read: list[str] | None = None

    def search_url(self, url: str, salary: SalaryRange) -> str:
        """The link as configured: the pay floors are applied by the filters, not the search."""
        return url

    def search_url_problems(self, urls: Sequence[str]) -> list[str]:
        problems = []
        for index, url in enumerate(urls):
            problem = search_link_problem(url)
            if problem is not None:
                problems.append(f"search.yaml: portals.{self.name}.search_urls[{index}] {problem}")
        return problems

    async def _pause(self, low: float = 1.5, high: float = 4.0) -> None:
        await self._sleep(self._rng.uniform(low, high))

    async def _goto(self, page: Page, url: str) -> None:
        if not is_internshala_url(url):
            raise OffSiteNavigation("refusing to open a non-Internshala URL")
        await page.goto(url, wait_until="domcontentloaded")
        await self._pause()
        await self._guard(page)

    async def _guard(self, page: Page) -> None:
        if not is_internshala_url(page.url):
            host = urlparse(page.url).hostname or "unknown"
            await page.goto("about:blank")
            raise OffSiteNavigation(f"left Internshala for host {host}")
        kind = await self.detect_block(page)
        if kind is not None:
            raise PortalBlocked(kind, page.url)

    async def detect_block(self, page: Page) -> BlockKind | None:
        body = page.locator("body")
        text = (
            await body.evaluate(
                _TEXT_OUTSIDE_JOB_CONTENT, f"{CHALLENGE_TEXT_EXCLUDE}, {_NON_VISIBLE_MARKUP}"
            )
            if await body.count()
            else ""
        )
        return classify_block(
            page.url,
            text[:_MAX_BODY_TEXT],
            captcha_present=await page.locator(CAPTCHA_MARKER).count() > 0,
        )

    async def is_logged_in(self, page: Page) -> bool:
        await page.goto(DASHBOARD_URL, wait_until="domcontentloaded")
        await self._pause()
        if not is_internshala_url(page.url):
            return False
        if await self.detect_block(page) is BlockKind.LOGIN:
            return False
        return await page.locator(LOGGED_IN_MARKER).count() > 0

    async def search(self, page: Page, url: str, max_pages: int) -> list[JobCard]:
        found: dict[str, JobCard] = {}
        for number in range(1, max_pages + 1):
            await self._goto(page, paged_url(url, number))
            if listing_path(page.url) != listing_path(url):
                # Internshala answers an unknown listing with a broader one; its jobs are not
                # what the link asked for.
                if number == 1:
                    logger.warning(
                        "search link %s opened %s instead; it gives no jobs until it is fixed",
                        url,
                        urlparse(page.url).path,
                    )
                    return []
                # The link works; it just has no page this far.
                logger.info(
                    "search link %s has no page %d (opened %s); paging stops",
                    url,
                    number,
                    urlparse(page.url).path,
                )
                break
            matching, banner_shown = await page.evaluate(
                _CARDS_BEFORE_BANNER, [CARD, NO_MORE_RESULTS_BANNER]
            )
            if not matching and not banner_shown:
                if number == 1:
                    raise PageLayoutChanged(f"neither job cards nor the end banner on {url}")
                # A page past the last one is empty.
                break
            cards = await self._read_cards(page, matching)
            fresh = [c for c in cards if c.portal_job_id not in found]
            found.update((c.portal_job_id, c) for c in fresh)
            if banner_shown or not fresh:
                break
            await self._pause(2.0, 5.0)
        return list(found.values())

    async def _read_cards(self, page: Page, count: int) -> list[JobCard]:
        """The first `count` cards: those before the end-of-results banner."""
        cards = []
        for index in range(count):
            element = page.locator(CARD).nth(index)
            job_id = await element.get_attribute("internshipid")
            href = await element.get_attribute("data-href")
            url = job_url(page.url, href) if href else None
            if not job_id or url is None:
                continue
            is_job = await element.get_attribute("employment_type") == "job"
            cards.append(
                JobCard(
                    portal_job_id=job_id,
                    url=url,
                    title=await _text(element.locator(CARD_TITLE)),
                    company=await _text(element.locator(CARD_COMPANY)),
                    location=await _text(element.locator(CARD_LOCATION)),
                    experience_text=(
                        await _text(element.locator(CARD_EXPERIENCE)) if is_job else ""
                    ),
                    salary_text=await _text(
                        element.locator(CARD_JOB_SALARY if is_job else CARD_STIPEND)
                    ),
                )
            )
        return cards

    async def get_job(self, page: Page, card: JobCard) -> JobDetail:
        self._job_url = card.url
        await self._goto(page, card.url)
        if await page.locator(DESCRIPTION).count() == 0:
            raise PageLayoutChanged(f"job details not found on {card.url}")
        return JobDetail(
            card=card,
            description=await self._description(page),
            employment_text=await self._employment_text(page),
            apply_type=await self._apply_type(page),
        )

    async def _description(self, page: Page) -> str:
        """The key facts (stipend or salary, duration, …) and the details, as plain text."""
        facts = []
        for item in await page.locator(FACT_ITEM).all():
            heading = await _text(item.locator(FACT_HEADING))
            body = await _text(item.locator(FACT_BODY))
            if heading and body:
                facts.append(f"{heading}: {body}")
        details = (await page.locator(DESCRIPTION).first.inner_text()).strip()
        return "\n".join([*facts, details])

    async def _employment_text(self, page: Page) -> str:
        if urlparse(page.url).path.startswith(INTERNSHIP_PATH):
            return "Internship"
        return await _text(page.locator(JOB_TYPE_LABEL)) or "Full Time"

    async def _apply_type(self, page: Page) -> ApplyType:
        if await page.locator(ALREADY_APPLIED).count():
            return ApplyType.ALREADY_APPLIED
        if await page.locator(CLOSED_MARKER).count():
            return ApplyType.UNAVAILABLE
        links = await self._apply_now_links(page)
        if any([await _is_pro_locked(link) for link in links]):
            return ApplyType.UNAVAILABLE
        if any([await link.is_visible() for link in links]):
            return ApplyType.EASY
        if await page.locator(OTHER_APPLY_CONTROL).count():
            return ApplyType.EXTERNAL
        return ApplyType.UNAVAILABLE

    def _job_slug(self) -> str:
        if self._job_url is None:
            raise PageLayoutChanged("no job page was opened before applying")
        return job_slug(self._job_url)

    async def _apply_now_links(self, page: Page) -> list[Locator]:
        """The job page's Apply now links that lead to this job's application, and no other's."""
        wanted = f"{INTERSTITIAL_PATH}{self._job_slug()}"
        links = await page.locator(APPLY_NOW_LINK).all()
        return [link for link in links if await link.get_attribute("href") == wanted]

    async def start_apply(self, page: Page) -> ApplyStartOutcome:
        """Open the job's application form the way Internshala does: Apply now on the job page,
        then Proceed to application on the student's resume page, which lands on the form page."""
        await self._guard(page)
        links = await self._apply_now_links(page)
        if any([await _is_pro_locked(link) for link in links]):
            raise PageLayoutChanged("the job is PRO-locked")
        links = [link for link in links if await link.is_visible()]
        if not links:
            raise PageLayoutChanged("Apply now link not found")
        self._handled = set()
        self._current = None
        self._state_at_read = None
        await self._pause(1.0, 2.5)
        await links[0].click(timeout=self._timeout_ms)
        if not await self._wait_until(page, lambda: _apply_step_reached(page)):
            await self._guard(page)
            if urlparse(page.url).path.rstrip("/") == RESUME_PATH:
                raise PageLayoutChanged("the resume page has no Proceed to application button")
            raise PageLayoutChanged("the application form did not open")
        await self._guard(page)
        if await _resume_page_ready(page):
            await self._pause(1.5, 3.0)
            # The page may have changed during the pause; only the resume page gets the click.
            await self._guard(page)
            if not await _resume_page_ready(page):
                raise PageLayoutChanged("the resume page changed before Proceed to application")
            await (
                page.locator(PROCEED_BUTTON)
                .filter(visible=True)
                .first.click(timeout=self._timeout_ms)
            )
            if not await self._wait_until(page, lambda: _form_open(page)):
                await self._guard(page)
                raise PageLayoutChanged("the application form did not open")
            await self._guard(page)
        wanted = f"{APPLICATION_FORM_PATH}{self._job_slug()}"
        if urlparse(page.url).path.rstrip("/") != wanted:
            raise PageLayoutChanged("the application form opened for a different job")
        return ApplyStartOutcome.QUESTIONS

    def _fields(self, page: Page) -> Locator:
        return page.locator(FORM).first.locator(FIELD).filter(visible=True)

    async def _form_state(self, page: Page) -> list[str] | None:
        return await page.evaluate(_FORM_STATE, [FORM, FORM_STATE_INPUTS])

    async def read_question(self, page: Page) -> Question | None:
        """The first field the bot has not filled in yet, in page order; None when none is left."""
        if not await _form_open(page):
            await self._guard(page)
            raise PageLayoutChanged("the application form is not open")
        await self._ensure_form_untouched(page)
        fields = self._fields(page)
        for index in range(await fields.count()):
            if index in self._handled:
                continue
            question = await self._question_at(page, fields.nth(index))
            self._current = index
            self._state_at_read = await self._form_state(page)
            return question
        return None

    async def _question_at(self, page: Page, field: Locator) -> Question:
        form = page.locator(FORM).first
        if await field.evaluate(_MATCHES, COVER_LETTER_HOLDER):
            text = await _text(form.locator(COVER_LETTER_LABEL))
            if not text:
                raise PageLayoutChanged("the cover letter has no question text")
            return Question(
                text, QuestionKind.TEXT, max_length=COVER_LETTER_MAX_CHARS, tailored=True
            )
        if await field.evaluate(_MATCHES, AVAILABILITY):
            label = form.locator(AVAILABILITY_LABEL)
            return await self._choice_question(page, label, field.locator(AVAILABILITY_OPTION))
        return await self._employer_question(page, field)

    async def _employer_question(self, page: Page, field: Locator) -> Question:
        radios = field.locator(RADIO_INPUT)
        boxes = field.locator(CHECKBOX_INPUT)
        text_answers = field.locator(TEXT_ANSWER)
        kinds = [await radios.count() > 0, await boxes.count() > 0, await text_answers.count() > 0]
        if await field.locator(UNSUPPORTED_INPUT).count() or kinds.count(True) != 1:
            await self._guard(page)
            raise UnsupportedQuestion("an employer question has an input the bot cannot fill in")
        label = field.locator(QUESTION_LABEL)
        if kinds[0]:
            return await self._choice_question(page, label, radios)
        if kinds[1]:
            return await self._choice_question(page, label, boxes, multi=True)
        text = await _text(label)
        if not text:
            raise PageLayoutChanged("an employer question has no question text")
        max_length = await text_answers.first.get_attribute("maxlength")
        return Question(
            text,
            QuestionKind.TEXT,
            max_length=int(max_length) if max_length and max_length.isdigit() else None,
        )

    async def _choice_question(
        self, page: Page, label: Locator, inputs: Locator, *, multi: bool = False
    ) -> Question:
        text = await _text(label)
        if not text:
            raise PageLayoutChanged("a choice question has no question text")
        labels = await inputs.evaluate_all(_LABEL_TEXTS)
        options = tuple(" ".join(label.split()) for label in labels)
        if not all(options) or not options_are_distinct(options):
            await self._guard(page)
            raise UnsupportedQuestion("the options are not all labelled and distinct")
        kind = QuestionKind.MULTI_CHOICE if multi else QuestionKind.SINGLE_CHOICE
        return Question(text, kind, options=options)

    async def answer_question(self, page: Page, question: Question, answer: str) -> None:
        if self._current is None:
            raise PageLayoutChanged("no question was read before answering")
        await self._pause(0.8, 2.0)
        await self._ensure_form_untouched(page)
        picks = decode_choices(answer) if question.kind is QuestionKind.MULTI_CHOICE else (answer,)
        is_choice = question.kind in (QuestionKind.SINGLE_CHOICE, QuestionKind.MULTI_CHOICE)
        if is_choice and not set(picks) <= set(question.options):
            raise ValueError("answer is not one of the offered options")
        field = self._fields(page).nth(self._current)
        entered = True
        try:
            if is_choice:
                await self._choose(field, question, frozenset(picks))
            else:
                await self._type_text(field, answer)
        except PlaywrightError:
            # Playwright call logs can echo the typed value, so nothing from the error is kept
            # and the raise below happens outside this handler (no chained cause or context).
            entered = False
        if not entered:
            await self._guard(page)
            raise PageLayoutChanged("the form no longer matches the expected layout")
        if not await self._shows_answer(page, field, question, frozenset(picks), answer):
            await self._guard(page)
            raise PageLayoutChanged("the form does not show the answer that was entered")
        if is_choice and await field.locator(FURTHER_INPUT).count():
            await self._guard(page)
            raise UnsupportedQuestion("the chosen option asks for more details")
        self._handled.add(self._current)
        self._current = None
        # The form as the bot left it: anything the owner changes from here on is a takeover.
        self._state_at_read = await self._form_state(page)
        await self._pause(0.8, 2.0)
        await self._guard(page)

    async def upload_file(self, page: Page, question: Question, path: Path) -> None:
        """Never used: the bot asks no file question, and Internshala sends the profile resume."""
        raise UnsupportedQuestion("the bot uploads no files to Internshala")

    async def _ensure_form_untouched(self, page: Page) -> None:
        """Raise TakenOverInBrowser when the form differs from the bot's last snapshot of it (taken
        when a question was read or an answer entered): the owner is filling it in in the browser,
        so the bot enters and sends nothing. No snapshot yet means nothing to compare."""
        if self._state_at_read is None:
            return
        if await self._form_state(page) != self._state_at_read:
            await self._guard(page)
            raise TakenOverInBrowser("the owner changed the form in the browser")

    async def _choose(self, field: Locator, question: Question, picks: frozenset[str]) -> None:
        """Make exactly `picks` the selected options."""
        inputs = await _choice_inputs(field, question)
        for index, option in enumerate(question.options):
            choice = inputs.nth(index)
            if await choice.is_checked() != (option in picks):
                await self._click_choice(choice)

    async def _click_choice(self, choice: Locator) -> None:
        """Click an option like a person would: on its label when that is visible."""
        label = (await choice.evaluate_handle(_FIRST_LABEL, timeout=self._timeout_ms)).as_element()
        target = label if label is not None and await label.is_visible() else choice
        await target.click(timeout=self._timeout_ms)

    async def _type_text(self, field: Locator, answer: str) -> None:
        box = field.locator(f"{COVER_LETTER_EDITOR}, {TEXT_ANSWER}").first
        await box.fill(answer, timeout=self._timeout_ms)

    async def _shows_answer(
        self, page: Page, field: Locator, question: Question, picks: frozenset[str], answer: str
    ) -> bool:
        """Read the field back: True when it holds exactly the answer entered. A cover letter
        must also be in the hidden textarea, when the form has one: that is what it sends."""
        if question.kind is QuestionKind.TEXT:
            editor = field.locator(COVER_LETTER_EDITOR)
            if await editor.count():
                if not _same_text(await editor.first.inner_text(), answer):
                    return False
                sent = page.locator(FORM).first.locator(COVER_LETTER_TEXTAREA)
                return await sent.count() == 0 or _same_text(await sent.first.input_value(), answer)
            return await field.locator(TEXT_ANSWER).first.input_value() == answer
        inputs = await _choice_inputs(field, question)
        checked = [await inputs.nth(i).is_checked() for i in range(len(question.options))]
        return checked == [option in picks for option in question.options]

    async def _wait_until(self, page: Page, condition: Callable[[], Awaitable[bool]]) -> bool:
        """Poll `condition` until it holds (True) or the wait timeout passes (False)."""
        deadline = asyncio.get_running_loop().time() + self._timeout_ms / 1000
        while not await condition():
            if asyncio.get_running_loop().time() >= deadline:
                return False
            await page.wait_for_timeout(_POLL_MS)
        return True

    async def watch_for_takeover(self, page: Page) -> None:
        """Return once the form differs from when the last question was read: the owner typed,
        picked or submitted in the browser. Runs until cancelled."""
        while await self._form_state(page) == self._state_at_read:
            await page.wait_for_timeout(_TAKEOVER_POLL_MS)
        await self._guard(page)

    async def wait_for_takeover_result(self, page: Page, timeout_seconds: float) -> bool:
        """After a takeover, wait without touching the form until it closes; True once the job
        page then shows the application. False after `timeout_seconds` with the form open."""
        deadline = asyncio.get_running_loop().time() + timeout_seconds
        while await _form_open(page):
            if asyncio.get_running_loop().time() >= deadline:
                await self._guard(page)
                return False
            await page.wait_for_timeout(_TAKEOVER_POLL_MS)
        return await self.confirm_applied(page)

    async def submit_application(self, page: Page) -> None:
        """Click the form's Submit once, then wait for the form to leave the page as Internshala
        sends it.

        Nothing else is clicked: the "similar jobs" overlay that follows is left alone.
        """
        submit = page.locator(SUBMIT_BUTTON)
        if await submit.count() != 1:
            await self._guard(page)
            raise PageLayoutChanged("the form's Submit button was not found")
        await self._pause(1.0, 2.5)
        await self._ensure_form_untouched(page)
        try:
            await submit.click(timeout=self._timeout_ms)
        except PlaywrightTimeoutError:
            await self._guard(page)
            raise PageLayoutChanged("something covers the form's Submit button") from None
        if not await self._wait_until(page, lambda: _form_closed(page)):
            await self._guard(page)
            raise PageLayoutChanged("the form stayed open after Submit")
        await self._guard(page)

    async def confirm_applied(self, page: Page) -> bool:
        """Reload the job page: it shows the disabled "Already applied" control once sent."""
        if self._job_url is None:
            raise PageLayoutChanged("no job page was opened before confirming")
        await self._goto(page, self._job_url)
        # The control may be drawn by script after the page loads.
        try:
            await page.locator(ALREADY_APPLIED).first.wait_for(
                state="attached", timeout=self._timeout_ms
            )
        except PlaywrightTimeoutError:
            return False
        return True

    async def abandon_apply(self, page: Page) -> None:
        """Leave the page so the open form is never submitted."""
        await page.goto("about:blank")
