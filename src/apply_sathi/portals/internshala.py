"""Everything Internshala-specific: selectors, URL helpers, block detection and page actions."""

import asyncio
import logging
import random
import re
from collections.abc import Awaitable, Callable, Sequence
from urllib.parse import urljoin, urlparse, urlunparse

from playwright.async_api import Locator, Page

from apply_sathi.portals.base import (
    ApplyType,
    BlockKind,
    JobCard,
    JobDetail,
    OffSiteNavigation,
    PageLayoutChanged,
    PortalBlocked,
)
from apply_sathi.salary import SalaryRange

logger = logging.getLogger(__name__)

INTERNSHALA_HOSTS = frozenset({"internshala.com", "www.internshala.com"})
LOGIN_URL = "https://internshala.com/login/student"
# The first path segment of a search link; a listing slug must follow it.
SEARCH_SECTIONS = ("internships", "jobs", "fresher-jobs")
INTERNSHIP_PATH = "/internship/detail/"
JOB_PATH = "/job/detail/"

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
EASY_APPLY_BUTTON = (
    "#top_easy_apply_button:not([disabled]):not(.disabled), "
    "#easy_apply_button:not([disabled]):not(.disabled)"
)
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
# Unverified: apply controls other than easy apply (a multi-step or company-site apply).
OTHER_APPLY_CONTROL = (
    f"{DETAIL_VIEW} a.proceed-cta, {DETAIL_VIEW} button.proceed-btn, "
    f"{DETAIL_VIEW} .buttons_container a[href]"
)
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
    "easy apply button": EASY_APPLY_BUTTON,
    "already-applied button (only applied jobs)": ALREADY_APPLIED,
    "closed-posting marker (only closed jobs)": CLOSED_MARKER,
    "other apply control (only non-easy jobs)": OTHER_APPLY_CONTROL,
    "job type label (only some jobs)": JOB_TYPE_LABEL,
}

_UNSAFE_URL_CHARS = re.compile(r"[\\\s\x00-\x1f\x7f]")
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


def is_internshala_url(url: str) -> bool:
    """True only for an https URL whose host is exactly an Internshala host.

    Backslashes, whitespace and control characters are rejected outright: browsers normalise
    them differently from urlparse, which is how a parser-differential host bypass works.
    """
    if _UNSAFE_URL_CHARS.search(url):
        return False
    try:
        parsed = urlparse(url)
        port = parsed.port
        hostname = parsed.hostname
    except ValueError:
        return False
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if port not in (None, 443):
        return False
    return hostname in INTERNSHALA_HOSTS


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


class InternshalaPortal:
    name = "internshala"
    login_url = LOGIN_URL
    search_selectors = SEARCH_SELECTORS
    job_selectors = JOB_SELECTORS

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
        if await page.locator(EASY_APPLY_BUTTON).count():
            return ApplyType.EASY
        if await page.locator(OTHER_APPLY_CONTROL).count():
            return ApplyType.EXTERNAL
        return ApplyType.UNAVAILABLE
