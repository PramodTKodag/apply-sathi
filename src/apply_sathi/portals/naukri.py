"""Everything Naukri-specific: selectors, URL helpers, block detection and page actions."""

import asyncio
import logging
import random
import re
from collections.abc import Awaitable, Callable, Sequence
from functools import partial
from pathlib import Path
from urllib.parse import parse_qsl, urljoin, urlparse, urlunparse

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
    QuestionChanged,
    QuestionKind,
    SaveCovered,
    TakenOverInBrowser,
    UnsupportedQuestion,
    decode_choices,
    is_https_url_on,
    options_are_distinct,
)
from apply_sathi.salary import SalaryRange

logger = logging.getLogger(__name__)

NAUKRI_HOSTS = frozenset({"www.naukri.com", "naukri.com"})
HOME_URL = "https://www.naukri.com/mnjuser/homepage"
LOGIN_URL = "https://www.naukri.com/nlogin/login"

SALARY_FILTER_PARAM = "ctcFilter"
# Naukri's salary bands in LPA, as (low, high, ctcFilter value), lowest first.
SALARY_BANDS = (
    (0, 3, "0to3"),
    (3, 6, "3to6"),
    (6, 10, "6to10"),
    (10, 15, "10to15"),
    (15, 25, "15to25"),
    (25, 50, "25to50"),
    (50, 75, "50to75"),
    (75, 100, "75to100"),
    (100, 500, "100to500"),
)

# Search results
CARD = "div.srp-jobtuple-wrapper[data-job-id]"
# Job page
APPLY_BUTTON = "button#apply-button"
COMPANY_SITE_BUTTON = "button#company-site-button"
ALREADY_APPLIED = "#already-applied"
JOB_DESCRIPTION = '[class*="job-desc-container"]'
# TopTier job page. One apply button stacks its labels; the shown one carries translate-y-0.
TOPTIER_JD_BOX = '[class*="components_jd__"]'
TOPTIER_JOB_DESCRIPTION = f'{TOPTIER_JD_BOX}:has(p:text-is("Job Description"))'
TOPTIER_QUICK_APPLY_BUTTON = 'button:has-text("Quick apply")'
TOPTIER_APPLIED = 'button:disabled:has-text("Quick apply"):has(.translate-y-0:has-text("Applied"))'
TOPTIER_COMPANY_SITE_BUTTON = 'button:has-text("Apply on company site")'
# Apply chat panel
CHATBOT_DRAWER = 'div[class*="chatbot_Drawer"]'
BOT_MESSAGE = 'div[class*="botMsg"]'
# The echo of an answer sent in the panel, whether the bot or the owner sent it.
USER_MESSAGE = 'div[class*="userMsg"]'
# Options are real radio inputs, often hidden, each with a label[for] or a wrapping label.
RADIO_INPUT = 'input[type="radio"]'
# Tick-box options are real checkbox inputs, hidden and labelled the same way.
CHECKBOX_INPUT = 'input[type="checkbox"]'
TEXT_INPUT = 'div[class*="textArea"][contenteditable]'
# A file upload question (Naukri's is input.chatbot_Uploader). Hidden, so not matched on :visible.
FILE_INPUT = 'input[type="file"]'
# Only a question without options that names a resume or CV and asks for a file is answered with
# the resume; a file input alone (which may sit hidden in every panel) never is, nor is "resume"
# as a verb, nor a question that merely mentions a file ("uploaded", "share").
RESUME_REQUEST = re.compile(r"\b(?:r[eé]sum[eé]|cv)\b", re.IGNORECASE)
FILE_REQUEST = re.compile(r"\b(?:upload|attach)\b", re.IGNORECASE)
# Inputs the bot cannot fill in; a panel that shows one needs a person.
UNSUPPORTED_INPUT = (
    'input[type="checkbox"]:visible, select:visible, '
    '[role="listbox"]:visible, [role="combobox"]:visible'
)
SEND_BUTTON = 'div[class*="sendMsg"]'
# Save's wrapper (id "sendMsg__<id>") keeps the "disabled" class until Naukri registers the answer;
# a click on Save while it is disabled does nothing. The newest wrapper is the current question's.
SEND_WRAPPER = '[id^="sendMsg__"]'
SUCCESS_TEXT = "successfully applied|applied successfully"
# After a questionnaire Naukri opens this page, with a banner naming the job: Applied to "<title>".
SAVE_APPLY_PATH = "/myapply/saveApply"
APPLIED_BANNER = 'Applied to "{title}"'
# Session and challenges
# The header's menu icon: shown when logged in on classic Naukri and on TopTier, absent when not.
LOGGED_IN_MARKER = ".nI-gNb-drawer__icon"
# Visible challenges only: the invisible reCAPTCHA badge sits on most pages and must not match.
CAPTCHA_MARKER = (
    'iframe[src*="recaptcha"][src*="bframe"]:visible, '
    'iframe[src*="recaptcha"][src*="anchor"]:not([src*="size=invisible"]):visible, '
    'iframe[src*="hcaptcha"]:visible'
)
OTP_INPUT = (
    'input[autocomplete="one-time-code"]:visible, '
    'input[name*="otp" i]:visible, '
    'input[id*="otp" i]:visible'
)
# Page regions with third-party job text; detect_block strips them before phrase matching, so a
# description that mentions captcha/KYC/rate limits cannot halt the run.
CHALLENGE_TEXT_EXCLUDE = f"{JOB_DESCRIPTION}, {TOPTIER_JD_BOX}, {CARD}"
# The apply-success message, matched only outside those regions: a description that says
# "candidates who successfully applied will hear back" must never count as our own success.
SUCCESS_MARKER = (
    f":not(:is({CHALLENGE_TEXT_EXCLUDE})):not(:is({CHALLENGE_TEXT_EXCLUDE}) *)"
    f':text-matches("{SUCCESS_TEXT}", "i")'
)

SEARCH_SELECTORS = {
    # Results are read from the page's search data, not its markup; only the session shows here.
    "logged-in marker": LOGGED_IN_MARKER,
}
JOB_SELECTORS = {
    "classic apply button": APPLY_BUTTON,
    "classic company-site button": COMPANY_SITE_BUTTON,
    "classic already-applied marker": ALREADY_APPLIED,
    "classic job description": JOB_DESCRIPTION,
    "TopTier quick apply button": TOPTIER_QUICK_APPLY_BUTTON,
    "TopTier company-site button": TOPTIER_COMPANY_SITE_BUTTON,
    "TopTier applied marker": TOPTIER_APPLIED,
    "TopTier job description": TOPTIER_JOB_DESCRIPTION,
}
# Opening Naukri's apply can send the application at once, so `inspect` never opens it.
APPLY_FORM_SELECTORS: dict[str, str] = {}

_JOB_ID = re.compile(r"/job-listings-[^/]*?-(\d{6,})/?$")
# The search page loads its results from this API; the bot reads that response, never calls it.
SEARCH_DATA_PATH = "/jobapi/v3/search"
_EMPLOYMENT = re.compile(r"Employment Type\s*:?\s*([^\n]+)", re.I)
_CAPTCHA_PHRASES = (
    "verify you are human",
    "i'm not a robot",
    "i am not a robot",
    "complete the captcha",
)
_VERIFY_PHRASES = (
    "verify your account",
    "unusual activity",
    "suspicious activity",
    "verify it's you",
)
_LIMIT_PHRASES = (
    "reached the daily limit",
    "daily apply limit",
    "maximum number of applications",
    "apply limit for today",
)


def is_naukri_url(url: str) -> bool:
    """True only for an https URL whose host is exactly a Naukri host."""
    return is_https_url_on(url, NAUKRI_HOSTS)


def job_id_from_url(url: str) -> str | None:
    if not is_naukri_url(url):
        return None
    match = _JOB_ID.search(urlparse(url).path)
    return match.group(1) if match else None


def is_search_data_url(url: str) -> bool:
    """True only for Naukri's own search-results API, the request a results page makes as it
    loads."""
    return is_naukri_url(url) and urlparse(url).path == SEARCH_DATA_PATH


def job_cards_from_search_data(data: object, page_url: str) -> list[JobCard]:
    """Job cards from a search-results response; jobs without a usable Naukri link are dropped."""
    if isinstance(data, dict) and "jobDetails" not in data:
        # Naukri omits the list entirely when a search returns zero jobs.
        count = data.get("noOfJobs")
        if type(count) is int and count == 0:
            return []
    if not isinstance(data, dict) or not isinstance(data.get("jobDetails"), list):
        raise PageLayoutChanged("search data has no job list")
    cards = (_job_card_from_search_job(job, page_url) for job in data["jobDetails"])
    return [card for card in cards if card is not None]


def _job_card_from_search_job(job: object, page_url: str) -> JobCard | None:
    if not isinstance(job, dict):
        logger.debug("search data: skipped an entry that is not a job")
        return None
    job_id = _clean_text(job.get("jobId"))
    path = job.get("jdURL")
    title = _clean_text(job.get("title"))
    if not job_id or not title or not isinstance(path, str):
        logger.debug("search data: skipped a job without an id, title or link")
        return None
    url = urljoin(page_url, path.strip())
    # job_id_from_url is None off Naukri, so this also refuses foreign links.
    if job_id_from_url(url) != job_id:
        logger.debug(
            "search data: skipped job %s; its link is off Naukri or names another job", job_id
        )
        return None
    labels = _placeholder_labels(job.get("placeholders"))
    return JobCard(
        portal_job_id=job_id,
        url=url,
        title=title,
        company=_clean_text(job.get("companyName")),
        location=labels.get("location", ""),
        experience_text=labels.get("experience", ""),
        salary_text=labels.get("salary", ""),
    )


def _placeholder_labels(placeholders: object) -> dict[str, str]:
    """The typed card labels (experience, salary, location), first label of each type."""
    if not isinstance(placeholders, list):
        return {}
    labels: dict[str, str] = {}
    for item in placeholders:
        if isinstance(item, dict) and isinstance(item.get("type"), str):
            labels.setdefault(item["type"], _clean_text(item.get("label")))
    return labels


def _clean_text(value: object) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def paged_url(url: str, page_number: int) -> str:
    """Naukri pages results by suffixing the path slug: /python-jobs-2, /python-jobs-3."""
    if page_number < 1:
        raise ValueError("page numbers start at 1")
    if page_number == 1:
        return url
    parsed = urlparse(url)
    return urlunparse(parsed._replace(path=f"{parsed.path.rstrip('/')}-{page_number}"))


def with_salary_bands(url: str, salary: SalaryRange) -> str:
    """Add one ctcFilter parameter per Naukri salary band that overlaps the range."""
    bands = [
        f"{SALARY_FILTER_PARAM}={value}"
        for low, high, value in SALARY_BANDS
        if low < salary.max and high > salary.min
    ]
    parsed = urlparse(url)
    query = "&".join(part for part in (parsed.query, *bands) if part)
    return urlunparse(parsed._replace(query=query))


def has_salary_filter(url: str) -> bool:
    keys = (key.lower() for key, _ in parse_qsl(urlparse(url).query, keep_blank_values=True))
    return SALARY_FILTER_PARAM.lower() in keys


def employment_text_from(text: str) -> str:
    match = _EMPLOYMENT.search(text)
    return match.group(1).strip() if match else ""


def classify_block(
    url: str, visible_text: str, *, captcha_present: bool, otp_input_present: bool
) -> BlockKind | None:
    segments = [segment for segment in urlparse(url).path.lower().split("/") if segment]
    text = visible_text.lower()
    if captcha_present or "captcha" in segments or any(p in text for p in _CAPTCHA_PHRASES):
        return BlockKind.CAPTCHA
    if otp_input_present:
        return BlockKind.OTP
    if segments and segments[0] in ("nlogin", "login"):
        return BlockKind.LOGIN
    if any(phrase in text for phrase in _VERIFY_PHRASES):
        return BlockKind.VERIFY
    if any(phrase in text for phrase in _LIMIT_PHRASES):
        return BlockKind.LIMIT
    return None


_PANEL_POLL_MS = 50
# How often the bot checks the page while the owner answers in the browser: first for the
# takeover itself, then for the result.
_TAKEOVER_POLL_MS = 1_000
_MAX_BODY_TEXT = 20_000
# Page text with third-party job content removed (description, search cards) and with
# non-visible markup dropped, so job text that mentions captchas, KYC or rate limits
# can never be mistaken for a challenge.
_TEXT_OUTSIDE_JOB_CONTENT = """(body, exclude) => {
    const copy = body.cloneNode(true);
    copy.querySelectorAll(exclude).forEach((node) => node.remove());
    return copy.textContent || "";
}"""
_NON_VISIBLE_MARKUP = "script, style, noscript, template"
# Text of the newest visible bot message in the first chat drawer, or "" while it is unpainted.
# "Visible" matches Playwright: a non-empty box and not visibility:hidden.
# Function body that finds `newest`, the newest visible bot message in a visible drawer (or
# undefined), visible as Playwright's :visible means it. Needs drawerSelector, messageSelector.
_FIND_NEWEST_BOT_MESSAGE = """
    const isVisible = (element) => {
        const box = element.getBoundingClientRect();
        return box.width > 0 && box.height > 0
            && getComputedStyle(element).visibility !== "hidden";
    };
    const drawer = document.querySelector(drawerSelector);
    const newest = drawer && isVisible(drawer)
        ? [...drawer.querySelectorAll(messageSelector)].filter(isVisible).at(-1)
        : undefined;
"""
_NEWEST_BOT_MESSAGE_TEXT = (
    "([drawerSelector, messageSelector]) => {"
    + _FIND_NEWEST_BOT_MESSAGE
    + """    return newest ? newest.innerText.trim() : "";
}"""
)
# Each radio input's label text, so an option's index always matches its input.
_RADIO_LABEL_TEXTS = """(inputs) => inputs.map(
    (input) => [...input.labels].map((label) => label.innerText).join(" ")
)"""
# (index among the drawer's checkboxes, label text) of each checkbox after the newest bot message:
# the current question's. An older question's boxes left in the chat history sit before it.
# One read with no waiting: a hidden drawer or no visible bot message gives none.
_CURRENT_CHECKBOXES = (
    "([drawerSelector, messageSelector, checkboxSelector]) => {"
    + _FIND_NEWEST_BOT_MESSAGE
    + """    if (!newest) return [];
    return [...drawer.querySelectorAll(checkboxSelector)].flatMap((input, index) =>
        newest.compareDocumentPosition(input) & Node.DOCUMENT_POSITION_FOLLOWING
            ? [[index, [...input.labels].map((label) => label.innerText).join(" ")]]
            : []
    );
}"""
)
_FIRST_LABEL = "(input) => input.labels[0] ?? null"
_NEWEST_IS_ENABLED = (
    "(wrappers) => wrappers.length > 0 && !wrappers.at(-1).classList.contains('disabled')"
)


def _visible_bot_messages(panel: Locator) -> Locator:
    return panel.locator(f"{BOT_MESSAGE}:visible")


def _visible_user_messages(panel: Locator) -> Locator:
    return panel.locator(f"{USER_MESSAGE}:visible")


async def _send_enabled(panel: Locator) -> bool:
    return bool(await panel.locator(SEND_WRAPPER).evaluate_all(_NEWEST_IS_ENABLED))


# Quote characters written as hex escapes: Playwright's selector parser reads a bare quote in a
# regex as the start of a quoted string, so a title next to a quote would break the selector.
_REGEX_QUOTES = str.maketrans({'"': r"\x22", "'": r"\x27", "`": r"\x60"})


def _applied_banner(job_title: str) -> re.Pattern[str]:
    """The confirmation banner for `job_title`: its whole text, any case or spacing.

    Non-word characters around it (a check mark, a full stop) are allowed; other text is not, so
    a card that merely mentions the banner's words does not match.
    """
    words = APPLIED_BANNER.format(title=job_title).split()
    pattern = r"\s+".join(re.escape(word).translate(_REGEX_QUOTES) for word in words)
    return re.compile(rf"^\W*{pattern}\W*$", re.IGNORECASE)


async def _apply_confirmed(page: Page, job_title: str | None) -> bool:
    """True when Naukri shows the apply went through: its success message, or the confirmation
    page whose banner names the job being applied to (`job_title`, if one is known)."""
    if await page.locator(SUCCESS_MARKER).first.is_visible():
        return True
    if job_title is None or urlparse(page.url).path != SAVE_APPLY_PATH:
        return False
    banner = page.get_by_text(_applied_banner(job_title)).filter(visible=True)
    return await banner.first.is_visible()


async def _has_moved_on(
    page: Page, panel: Locator, messages: Locator, count_before: int, job_title: str | None
) -> bool:
    """True when the panel closed, `messages` grew past `count_before`, or the apply shows done."""
    if not await panel.is_visible():
        return True
    if await messages.count() > count_before:
        return True
    return await _apply_confirmed(page, job_title)


async def _owner_took_over(
    page: Page, panel: Locator, replies_before: int, job_title: str | None
) -> bool:
    """The takeover evidence: the owner's reply echoed in the panel (more replies than
    `replies_before`), the panel closing, or the apply showing done. A new bot message alone (a
    nudge or a hint) is not."""
    return await _has_moved_on(
        page, panel, _visible_user_messages(panel), replies_before, job_title
    )


async def _is_checked_as(box: Locator, ticked: bool) -> bool:
    return await box.is_checked() == ticked


class NaukriPortal:
    name = "naukri"
    login_url = LOGIN_URL
    search_selectors = SEARCH_SELECTORS
    job_selectors = JOB_SELECTORS
    can_inspect_apply_form = False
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
        # Echoed replies in the panel when the last question was read: the takeover baseline.
        self._replies_at_read: int | None = None
        # The job being applied to, as the card names it: the confirmation page must name it too.
        self._job_title: str | None = None

    def search_url(self, url: str, salary: SalaryRange) -> str:
        return with_salary_bands(url, salary)

    def search_url_problems(self, urls: Sequence[str]) -> list[str]:
        return [
            f"search.yaml: remove {SALARY_FILTER_PARAM} from "
            f"portals.{self.name}.search_urls[{index}]; "
            "the salary range comes from filters.salary_lpa"
            for index, url in enumerate(urls)
            if has_salary_filter(url)
        ]

    async def _pause(self, low: float = 1.5, high: float = 4.0) -> None:
        await self._sleep(self._rng.uniform(low, high))

    async def _goto(self, page: Page, url: str) -> None:
        if not is_naukri_url(url):
            raise OffSiteNavigation("refusing to open a non-Naukri URL")
        await page.goto(url, wait_until="domcontentloaded")
        await self._pause()
        await self._guard(page)

    async def _guard(self, page: Page) -> None:
        if not is_naukri_url(page.url):
            host = urlparse(page.url).hostname or "unknown"
            await page.goto("about:blank")
            raise OffSiteNavigation(f"left Naukri for host {host}")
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
            otp_input_present=await page.locator(OTP_INPUT).count() > 0,
        )

    async def is_logged_in(self, page: Page) -> bool:
        await page.goto(HOME_URL, wait_until="domcontentloaded")
        await self._pause()
        if not is_naukri_url(page.url):
            return False
        if await self.detect_block(page) is BlockKind.LOGIN:
            return False
        return await page.locator(LOGGED_IN_MARKER).count() > 0

    async def search(self, page: Page, url: str, max_pages: int) -> list[JobCard]:
        found: dict[str, JobCard] = {}
        for number in range(1, max_pages + 1):
            page_url = paged_url(url, number)
            try:
                cards = await self._read_search_page(page, page_url)
            except PlaywrightTimeoutError:
                if number == 1:
                    raise PageLayoutChanged(f"search data not found on {page_url}") from None
                logger.debug("search data: none on page %d; paging ends", number)
                break
            fresh = [c for c in cards if c.portal_job_id not in found]
            if not fresh:
                break
            found.update((c.portal_job_id, c) for c in fresh)
            await self._pause(2.0, 5.0)
        return list(found.values())

    async def _read_search_page(self, page: Page, url: str) -> list[JobCard]:
        """Open a results page and read its jobs from the search data the page itself loads."""
        async with page.expect_response(
            lambda response: is_search_data_url(response.url), timeout=self._timeout_ms
        ) as search_data:
            await self._goto(page, url)
        response = await search_data.value
        if response.status != 200:
            raise PageLayoutChanged(f"search data request failed with status {response.status}")
        try:
            data = await response.json()
        except (PlaywrightError, ValueError) as exc:
            raise PageLayoutChanged("search data is not readable JSON") from exc
        return job_cards_from_search_data(data, page.url)

    async def get_job(self, page: Page, card: JobCard) -> JobDetail:
        self._job_title = card.title
        await self._goto(page, card.url)
        description_box = page.locator(f"{JOB_DESCRIPTION}, {TOPTIER_JOB_DESCRIPTION}")
        if await description_box.count() == 0:
            raise PageLayoutChanged(f"job description not found on {card.url}")
        description = (await description_box.first.inner_text()).strip()
        return JobDetail(
            card=card,
            description=description,
            employment_text=employment_text_from(description),
            apply_type=await self._apply_type(page),
        )

    async def _apply_type(self, page: Page) -> ApplyType:
        if await page.locator(ALREADY_APPLIED).count():
            return ApplyType.ALREADY_APPLIED
        if await page.locator(COMPANY_SITE_BUTTON).count():
            return ApplyType.EXTERNAL
        if await page.locator(APPLY_BUTTON).count():
            return ApplyType.EASY
        return await self._toptier_apply_type(page)

    async def _toptier_apply_type(self, page: Page) -> ApplyType:
        if await page.locator(TOPTIER_APPLIED).count():
            return ApplyType.ALREADY_APPLIED
        if await page.locator(TOPTIER_COMPANY_SITE_BUTTON).count():
            return ApplyType.EXTERNAL
        quick_apply = page.locator(TOPTIER_QUICK_APPLY_BUTTON)
        if await quick_apply.count() and await quick_apply.first.is_enabled():
            return ApplyType.EASY
        return ApplyType.UNAVAILABLE

    async def start_apply(self, page: Page) -> ApplyStartOutcome:
        button = page.locator(APPLY_BUTTON)
        if await button.count() == 0:
            if await page.locator(TOPTIER_QUICK_APPLY_BUTTON).count():
                # What a TopTier Quick apply click does is not yet known; never click it blind.
                raise PageLayoutChanged("TopTier Quick apply is not supported yet")
            raise PageLayoutChanged("apply button not found")
        await self._pause(1.0, 2.5)
        await button.first.click()
        drawer = page.locator(CHATBOT_DRAWER).first

        async def panel_or_confirmation_shown() -> bool:
            return await drawer.is_visible() or await _apply_confirmed(page, self._job_title)

        if not await self._wait_until(page, panel_or_confirmation_shown):
            await self._guard(page)
            raise PageLayoutChanged(
                "neither a success message, a confirmation page nor a question panel appeared"
            )
        await self._guard(page)
        if await drawer.is_visible():
            return ApplyStartOutcome.QUESTIONS
        return ApplyStartOutcome.SUBMITTED

    async def _wait_for_question_text(self, page: Page) -> str | None:
        """Return the newest visible bot message's text once painted, or None if it never is.

        Naukri shows the drawer and appends the bot message before it paints the question, so
        reading at once returns an empty placeholder (or, after an answer, the previous question).
        One browser-side poll re-queries the messages every time, so a placeholder that React
        replaces with a new node is still followed, and the text it returns is the text read.
        """
        try:
            painted = await page.wait_for_function(
                _NEWEST_BOT_MESSAGE_TEXT,
                arg=[CHATBOT_DRAWER, BOT_MESSAGE],
                timeout=self._timeout_ms,
            )
        except PlaywrightTimeoutError:
            return None
        return " ".join(str(await painted.json_value()).split())

    async def read_question(self, page: Page) -> Question | None:
        drawer = page.locator(CHATBOT_DRAWER)
        if await drawer.count() == 0 or not await drawer.first.is_visible():
            return None
        panel = drawer.first
        text = await self._wait_for_question_text(page)
        if not text:
            await self._guard(page)
            if await _apply_confirmed(page, self._job_title):
                # The last Save went through; the panel is only still there while the page moves.
                return None
            raise PageLayoutChanged("the question text never appeared in the question panel")
        self._replies_at_read = await _visible_user_messages(panel).count()
        radios = panel.locator(RADIO_INPUT)
        if await radios.count():
            labels = await radios.evaluate_all(_RADIO_LABEL_TEXTS)
            options = tuple(" ".join(label.split()) for label in labels)
            return Question(text=text, kind=QuestionKind.SINGLE_CHOICE, options=options)
        options = tuple(label for _, label in await self._current_checkboxes(page))
        # Boxes none of which has a label are no question shown to a person; see below.
        if any(options):
            if not all(options) or not options_are_distinct(options):
                await self._guard(page)
                raise UnsupportedQuestion("the tick-box options are not all labelled and distinct")
            return Question(text=text, kind=QuestionKind.MULTI_CHOICE, options=options)
        has_file_input = await panel.locator(FILE_INPUT).count() > 0
        if has_file_input and RESUME_REQUEST.search(text) and FILE_REQUEST.search(text):
            return Question(text=text, kind=QuestionKind.FILE_UPLOAD)
        if await panel.locator(TEXT_INPUT).count():
            return Question(text=text, kind=QuestionKind.TEXT)
        if has_file_input or await panel.locator(UNSUPPORTED_INPUT).count():
            await self._guard(page)
            raise UnsupportedQuestion("the question panel has an input type the bot cannot fill in")
        return None

    async def answer_question(self, page: Page, question: Question, answer: str) -> None:
        panel = page.locator(CHATBOT_DRAWER).first
        await self._pause(0.8, 2.0)
        await self._ensure_bot_may_act(page, panel, question)
        messages_before = await _visible_bot_messages(panel).count()
        picks = decode_choices(answer) if question.kind is QuestionKind.MULTI_CHOICE else (answer,)
        is_choice = question.kind in (QuestionKind.SINGLE_CHOICE, QuestionKind.MULTI_CHOICE)
        if is_choice and not set(picks) <= set(question.options):
            raise ValueError("answer is not one of the offered options")
        entered = True
        selected = True
        try:
            if question.kind is QuestionKind.SINGLE_CHOICE:
                selected = await self._select_option(page, panel, question.options.index(answer))
            elif question.kind is QuestionKind.MULTI_CHOICE:
                selected = await self._tick_options(page, panel, question, frozenset(picks))
            else:
                await self._type_text(panel, answer)
        except PlaywrightError:
            # Playwright call logs can echo the typed value, so nothing from the error is kept
            # and the raise below happens outside this handler (no chained cause or context).
            entered = False
        if not entered:
            await self._guard(page)
            raise PageLayoutChanged("question panel no longer matches the expected layout")
        if not selected:
            await self._guard(page)
            raise PageLayoutChanged("the chosen option did not get selected")
        await self._send(page, panel, messages_before)

    async def upload_file(self, page: Page, question: Question, path: Path) -> None:
        panel = page.locator(CHATBOT_DRAWER).first
        await self._pause(0.8, 2.0)
        await self._ensure_bot_may_act(page, panel, question)
        messages_before = await _visible_bot_messages(panel).count()
        uploaded = True
        try:
            await panel.locator(FILE_INPUT).first.set_input_files(path, timeout=self._timeout_ms)
        except PlaywrightError, OSError:
            # These errors can name the file, so nothing from them is kept and the raise below
            # happens outside this handler (no chained cause or context).
            uploaded = False
        if not uploaded:
            await self._guard(page)
            raise PageLayoutChanged("the file upload question did not take the file")
        await self._send(page, panel, messages_before)

    async def _ensure_bot_may_act(self, page: Page, panel: Locator, question: Question) -> None:
        """Raise unless `question`, still unanswered, is the newest message in an open panel.

        TakenOverInBrowser when the owner answered it in the browser since it was read: anything
        entered now would land on the next question or a closed panel. QuestionChanged when
        Naukri shows a different message with no sign of the owner (a nudge, say): the inputs
        on screen may still belong to the question read, so nothing is entered either. A
        challenge or an off-site page is raised as such first.
        """
        replies_before = await self._replies_baseline(panel)
        if await _owner_took_over(page, panel, replies_before, self._job_title):
            await self._guard(page)
            raise TakenOverInBrowser("the owner answered the question in the browser")
        newest = await page.evaluate(_NEWEST_BOT_MESSAGE_TEXT, [CHATBOT_DRAWER, BOT_MESSAGE])
        if " ".join(str(newest).split()) == question.text:
            return
        await self._guard(page)
        raise QuestionChanged("Naukri changed the question before it was answered")

    async def _replies_baseline(self, panel: Locator) -> int:
        """How many replies the panel showed when the question was read (now, if none was)."""
        if self._replies_at_read is not None:
            return self._replies_at_read
        return await _visible_user_messages(panel).count()

    async def _select_option(self, page: Page, panel: Locator, index: int) -> bool:
        """Select the radio input at `index` like a person would; True once it is checked."""
        radio = panel.locator(RADIO_INPUT).nth(index)
        await self._click_choice(radio)
        return await self._wait_until(page, radio.is_checked)

    async def _tick_options(
        self, page: Page, panel: Locator, question: Question, picks: frozenset[str]
    ) -> bool:
        """Tick exactly the `picks` among the current question's boxes; True once they show it.

        A box already ticked but not picked is unticked. Boxes are clicked like radios.
        """
        checkboxes = await self._current_checkboxes(page)
        if tuple(label for _, label in checkboxes) != question.options:
            await self._guard(page)
            raise PageLayoutChanged("question panel no longer matches the expected layout")
        inputs = panel.locator(CHECKBOX_INPUT)
        wanted = [(inputs.nth(index), label in picks) for index, label in checkboxes]
        for box, ticked in wanted:
            if await box.is_checked() != ticked:
                await self._click_choice(box)
                if not await self._wait_until(page, partial(_is_checked_as, box, ticked)):
                    return False
        return all([await box.is_checked() == ticked for box, ticked in wanted])

    async def _click_choice(self, choice: Locator) -> None:
        """Click a radio or checkbox input like a person would.

        The input is usually hidden behind its label, so the label is clicked when it is visible
        and the input itself otherwise.
        """
        label = (await choice.evaluate_handle(_FIRST_LABEL, timeout=self._timeout_ms)).as_element()
        target = label if label is not None and await label.is_visible() else choice
        await target.click(timeout=self._timeout_ms)

    async def _current_checkboxes(self, page: Page) -> list[tuple[int, str]]:
        """The current question's checkboxes, as (index among the panel's checkboxes, label).

        Only boxes after the newest visible bot message count, so an older question's boxes
        left in the chat history never do. Read at once without waiting: a panel that has just
        closed has none.
        """
        found = await page.evaluate(
            _CURRENT_CHECKBOXES, [CHATBOT_DRAWER, BOT_MESSAGE, CHECKBOX_INPUT]
        )
        return [(int(index), " ".join(str(label).split())) for index, label in found]

    async def _type_text(self, panel: Locator, answer: str) -> None:
        """Clear the field, then type the answer key by key.

        Typing sends the keyboard events a person sends; `fill` alone may not make the page
        register the value, which leaves Save disabled.
        """
        field = panel.locator(TEXT_INPUT).first
        await field.fill("", timeout=self._timeout_ms)
        await field.press_sequentially(answer, timeout=self._timeout_ms)

    async def _send(self, page: Page, panel: Locator, messages_before: int) -> None:
        """Click Save once Naukri has registered the answer, then wait for the panel to move on."""
        if not await self._wait_until(page, lambda: _send_enabled(panel)):
            await self._guard(page)
            raise PageLayoutChanged("Naukri did not accept the answer")
        if not await self._click_send(page, panel):
            await self._guard(page)
            raise PageLayoutChanged("question panel no longer matches the expected layout")
        if not await self._panel_moved_on(page, panel, messages_before):
            await self._guard(page)
            raise PageLayoutChanged("the question panel did not move on after the answer")
        await self._pause(1.5, 3.0)
        await self._guard(page)

    async def _click_send(self, page: Page, panel: Locator) -> bool:
        """Click the current question's Save; True once the click was delivered.

        Only called after Save's wrapper is verified enabled. If something covers Save, the
        normal click times out. A challenge or limit notice then raises PortalBlocked; any other
        cover raises SaveCovered. Nothing is sent either way: the click is never forced or
        dispatched on Save, since that would go past whatever covers it, possibly a check.
        """
        save = panel.locator(SEND_WRAPPER).last.locator(SEND_BUTTON)
        try:
            await save.click(timeout=self._timeout_ms)
        except PlaywrightTimeoutError:
            await self._guard(page)
            if not await save.count():
                return False
            raise SaveCovered("something covers the Save button") from None
        except PlaywrightError:
            return False
        return True

    async def _wait_until(self, page: Page, condition: Callable[[], Awaitable[bool]]) -> bool:
        """Poll `condition` until it holds (True) or the wait timeout passes (False)."""
        deadline = asyncio.get_running_loop().time() + self._timeout_ms / 1000
        while not await condition():
            if asyncio.get_running_loop().time() >= deadline:
                return False
            await page.wait_for_timeout(_PANEL_POLL_MS)
        return True

    async def _panel_moved_on(self, page: Page, panel: Locator, messages_before: int) -> bool:
        """Poll until a new bot message is added, the panel closes or the success message shows.

        Bounded by the wait timeout. The success message and the confirmation page count so that
        a submitted application is never reported as failed, even if Naukri leaves the panel open.
        """
        bot_messages = _visible_bot_messages(panel)
        return await self._wait_until(
            page,
            lambda: _has_moved_on(page, panel, bot_messages, messages_before, self._job_title),
        )

    async def watch_for_takeover(self, page: Page) -> None:
        """Return once the owner answered the question read last in the browser.

        See `_owner_took_over` for the evidence. A challenge or an off-site page then raises as
        usual. There is no timeout: the caller cancels the watch once it has an answer of its own.
        """
        panel = page.locator(CHATBOT_DRAWER).first
        replies_before = await self._replies_baseline(panel)
        while not await _owner_took_over(page, panel, replies_before, self._job_title):
            await page.wait_for_timeout(_TAKEOVER_POLL_MS)
        await self._guard(page)

    async def wait_for_takeover_result(self, page: Page, timeout_seconds: float) -> bool:
        """After a takeover, wait without touching the panel; True once the apply shows done.

        Returns once the success message or the confirmation page shows, or the panel closes
        (False unless one of them then follows within the wait timeout), or `timeout_seconds`
        pass (False). A challenge or an off-site page then raises as usual.
        """
        panel = page.locator(CHATBOT_DRAWER).first
        deadline = asyncio.get_running_loop().time() + timeout_seconds
        while await panel.is_visible() and not await _apply_confirmed(page, self._job_title):
            if asyncio.get_running_loop().time() >= deadline:
                await self._guard(page)
                return False
            await page.wait_for_timeout(_TAKEOVER_POLL_MS)
        await self._let_page_load(page)
        await self._guard(page)
        return await self.confirm_applied(page)

    async def _let_page_load(self, page: Page) -> None:
        """Wait, bounded, for a navigation under way (Naukri's save page) to reach a document.

        Reading a page that is still being replaced fails with "execution context destroyed",
        which would hide an apply that went through.
        """
        try:
            await page.wait_for_load_state("domcontentloaded", timeout=self._timeout_ms)
        except PlaywrightTimeoutError:
            logger.info("the page did not finish loading within the wait; checking it anyway")

    async def submit_application(self, page: Page) -> None:
        """Nothing to do: Naukri's chat sends the application with the last answer."""

    async def confirm_applied(self, page: Page) -> bool:
        """Wait for the success message or the confirmation page, which can appear a moment after
        the last answer."""
        if await self._wait_until(page, lambda: _apply_confirmed(page, self._job_title)):
            return True
        await self._guard(page)
        return False

    async def abandon_apply(self, page: Page) -> None:
        """Leave the page so the open question panel is never submitted."""
        await page.goto("about:blank")
