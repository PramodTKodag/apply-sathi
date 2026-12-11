"""Everything Internshala-specific: selectors, URL helpers, block detection and page actions."""

import re
from collections.abc import Sequence
from urllib.parse import urljoin, urlparse, urlunparse

from apply_sathi.portals.base import BlockKind
from apply_sathi.salary import SalaryRange

INTERNSHALA_HOSTS = frozenset({"internshala.com", "www.internshala.com"})
LOGIN_URL = "https://internshala.com/login/student"
# The first path segment of a search link; a listing slug must follow it.
SEARCH_SECTIONS = ("internships", "jobs", "fresher-jobs")
INTERNSHIP_PATH = "/internship/detail/"
JOB_PATH = "/job/detail/"

_UNSAFE_URL_CHARS = re.compile(r"[\\\s\x00-\x1f\x7f]")
_PAGE_SUFFIX = re.compile(r"/page-\d+/?$")
# Unverified: no limit notice was seen; these are the phrases such a notice would use.
_LIMIT_PHRASES = (
    "you cannot apply",
    "you can't apply",
    "application limit",
    "maximum number of applications",
)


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


class InternshalaPortal:
    name = "internshala"
    login_url = LOGIN_URL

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
