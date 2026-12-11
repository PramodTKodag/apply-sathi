"""What the daemon needs from any job portal, and the types portals return."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

from playwright.async_api import Page

from apply_sathi.salary import SalaryRange


class ApplyType(StrEnum):
    EASY = "easy"
    EXTERNAL = "external"
    ALREADY_APPLIED = "already_applied"
    UNAVAILABLE = "unavailable"


class BlockKind(StrEnum):
    CAPTCHA = "captcha"
    OTP = "otp"
    LOGIN = "login"
    LIMIT = "limit"
    VERIFY = "verify"


class QuestionKind(StrEnum):
    SINGLE_CHOICE = "single_choice"
    MULTI_CHOICE = "multi_choice"
    TEXT = "text"
    FILE_UPLOAD = "file_upload"


class ApplyStartOutcome(StrEnum):
    SUBMITTED = "submitted"
    QUESTIONS = "questions"


@dataclass(frozen=True, slots=True)
class JobCard:
    portal_job_id: str
    url: str
    title: str
    company: str
    location: str
    experience_text: str
    salary_text: str


@dataclass(frozen=True, slots=True)
class JobDetail:
    card: JobCard
    description: str
    employment_text: str
    apply_type: ApplyType


@dataclass(frozen=True, slots=True)
class Question:
    text: str
    kind: QuestionKind
    options: tuple[str, ...] = ()
    max_length: int | None = None
    # The answer depends on the job (a cover letter): it is written for each job, never saved.
    tailored: bool = False

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("question text must not be empty")
        if self.kind is QuestionKind.MULTI_CHOICE:
            _check_no_separator(self.options)
            if not options_are_distinct(self.options):
                raise ValueError("two options have the same label")


def normalise(text: str) -> str:
    """Text as questions, options and replies are compared: case, spacing, end marks ignored."""
    return " ".join(text.casefold().split()).rstrip("?:*. ")


def options_are_distinct(options: Sequence[str]) -> bool:
    """True when no two options would match the same reply, so a pick names exactly one."""
    return len({normalise(option) for option in options}) == len(options)


# A multi_choice answer is its picks joined by this, in option order: one string, like any other
# answer, wherever answers are passed, saved and logged. Options are read with their whitespace
# collapsed, so no option label can contain it.
CHOICE_SEPARATOR = "\n"


def _check_no_separator(labels: Sequence[str]) -> None:
    if any(CHOICE_SEPARATOR in label for label in labels):
        raise ValueError("an option label contains a line break")


def encode_choices(picks: Sequence[str]) -> str:
    """The answer string for a multi_choice question's `picks`."""
    if not picks:
        raise ValueError("a multi_choice answer needs at least one pick")
    _check_no_separator(picks)
    return CHOICE_SEPARATOR.join(picks)


def decode_choices(answer: str) -> tuple[str, ...]:
    """The picks in a multi_choice answer string made by `encode_choices`."""
    return tuple(answer.split(CHOICE_SEPARATOR))


_UNSAFE_URL_CHARS = re.compile(r"[\\\s\x00-\x1f\x7f]")


def is_https_url_on(url: str, hosts: frozenset[str]) -> bool:
    """True only for an https URL whose host is exactly one of `hosts`.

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
    return hostname in hosts


class PortalBlocked(Exception):
    """The portal showed a challenge or logged the user out. Everything stops."""

    def __init__(self, kind: BlockKind, url: str) -> None:
        super().__init__(f"portal blocked with {kind} at {url}")
        self.kind = kind
        self.url = url


class PageLayoutChanged(Exception):
    """An expected element was missing; the page code probably needs updating."""


class UnsupportedQuestion(Exception):
    """A question panel is showing an input this tool cannot fill in; a person must answer it."""


class SaveCovered(Exception):
    """Something covers the Save button and no known challenge or limit notice explains it.

    The bot never clicks past it; a person must look at the page.
    """


class TakenOverInBrowser(Exception):
    """The owner answered the question in the browser before the bot acted, so nothing was entered.

    From then on the apply panel is theirs; the bot only waits for the result.
    """


class QuestionChanged(Exception):
    """Naukri changed the question on screen without the owner answering it; nothing was entered."""


class OffSiteNavigation(PageLayoutChanged):
    """The browser left the allowed portal hosts."""


class JobPortal(Protocol):
    name: str
    login_url: str
    search_selectors: Mapping[str, str]
    job_selectors: Mapping[str, str]
    # Whether `inspect` may open the apply form to count apply_form_selectors: only when
    # opening it can never send an application.
    can_inspect_apply_form: bool
    apply_form_selectors: Mapping[str, str]

    def search_url(self, url: str, salary: SalaryRange) -> str:
        """The URL to open for a configured search URL, narrowed to the salary range."""
        ...

    def search_url_problems(self, urls: Sequence[str]) -> list[str]:
        """Why the configured search URLs cannot be used, as ready-to-print messages."""
        ...

    async def is_logged_in(self, page: Page) -> bool: ...

    async def detect_block(self, page: Page) -> BlockKind | None: ...

    async def search(self, page: Page, url: str, max_pages: int) -> list[JobCard]: ...

    async def get_job(self, page: Page, card: JobCard) -> JobDetail: ...

    async def start_apply(self, page: Page) -> ApplyStartOutcome: ...

    async def read_question(self, page: Page) -> Question | None: ...

    async def answer_question(self, page: Page, question: Question, answer: str) -> None:
        """Enter and send `answer`.

        Raises TakenOverInBrowser or QuestionChanged, with nothing entered, when `question` is no
        longer the bot's to answer.
        """
        ...

    async def upload_file(self, page: Page, question: Question, path: Path) -> None:
        """Answer the file-upload `question` with the file at `path`; raises as answer_question."""
        ...

    async def watch_for_takeover(self, page: Page) -> None:
        """Return once the owner answered the question read last; runs until cancelled."""
        ...

    async def wait_for_takeover_result(self, page: Page, timeout_seconds: float) -> bool:
        """After a takeover, wait without acting; True once the portal shows success."""
        ...

    async def submit_application(self, page: Page) -> None:
        """Send the application once every question is answered; a no-op where the last answer
        already sent it."""
        ...

    async def confirm_applied(self, page: Page) -> bool: ...

    async def abandon_apply(self, page: Page) -> None: ...
