import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from urllib.parse import urlparse

import pytest
from playwright.async_api import FileChooser, Page, Route, async_playwright

from apply_sathi.portals.base import (
    ApplyStartOutcome,
    ApplyType,
    BlockKind,
    JobCard,
    OffSiteNavigation,
    PageLayoutChanged,
    PortalBlocked,
    Question,
    QuestionKind,
    TakenOverInBrowser,
    UnsupportedQuestion,
    encode_choices,
)
from apply_sathi.portals.internshala import InternshalaPortal

FIXTURES = Path(__file__).parent / "fixtures" / "internshala"
BASE = "https://internshala.com"
LISTING = "/internships/data-analytics-internship-in-mumbai/"
INTERNSHIP = "/internship/detail/data-analytics-internship-in-mumbai-at-example-labs1800000001"
JOB = "/job/detail/fresher-data-analyst-job-in-mumbai-at-example-labs1800000101"
OTHER_INTERNSHIP = (
    "/internship/detail/business-analytics-internship-in-mumbai-at-sample-traders1800000002"
)
SUBMIT_PATH = "/application/submit/data-analytics-internship-in-mumbai-at-example-labs1800000001"
RESUME_PATH = "/student/resume"
RESUME_REDIRECT = f"{RESUME_PATH}?detail_source=resume_intermediate"
EDUCATION_CHECK_PATH = "/student/is_education_detail_filled"
FORM_SCRIPT_PATH = "/fixture-form-page.js"
COVER_LETTER = Question(
    "Why should you be hired for this role?", QuestionKind.TEXT, max_length=2048, tailored=True
)
LETTER = "I clean data in Excel and SQL every week.\nI would enjoy building your sales reports."


async def no_sleep(_seconds: float) -> None:
    return None


@pytest.fixture
async def page() -> AsyncIterator[Page]:
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        context = await browser.new_context()
        yield await context.new_page()
        await browser.close()


CONTENT_TYPES = {".json": "application/json", ".js": "text/javascript"}


class Site:
    """Fixture files served by path, and redirects; every request's method and path is recorded.

    `__SLUG__` in a fixture becomes the last segment of the path asked for, like a job's name.
    """

    def __init__(self, routes: dict[str, str], redirects: dict[str, str]) -> None:
        self.routes = routes
        self.redirects = redirects
        self.requests: list[tuple[str, str]] = []

    async def handle(self, route: Route) -> None:
        path = urlparse(route.request.url).path
        self.requests.append((route.request.method, path))
        if path in self.redirects:
            # A script redirect: the browser routes a fulfilled 302's target around this handler.
            await route.fulfill(
                content_type="text/html",
                body=f"<script>location.replace({json.dumps(self.redirects[path])})</script>",
            )
            return
        name = self.routes.get(path)
        if name is None:
            await route.fulfill(status=404, body="not found")
            return
        content_type = CONTENT_TYPES.get(Path(name).suffix, "text/html")
        body = (FIXTURES / name).read_text().replace("__SLUG__", slug_of(path))
        await route.fulfill(status=200, content_type=content_type, body=body)


async def serve(
    page: Page, routes: dict[str, str], redirects: dict[str, str] | None = None
) -> Site:
    site = Site(routes, redirects or {})
    await page.route("**/*", site.handle)
    return site


def slug_of(path: str) -> str:
    return path.rstrip("/").rpartition("/")[2]


def interstitial_path(job_path: str) -> str:
    return f"/student/interstitial/application/{slug_of(job_path)}"


def form_page_path(job_path: str) -> str:
    return f"/application/form/{slug_of(job_path)}"


def submit_path(job_path: str) -> str:
    return f"/application/submit/{slug_of(job_path)}"


async def serve_apply_flow(
    page: Page, form: str, job_path: str = INTERNSHIP, *, via_resume_page: bool = True
) -> Site:
    """The live apply flow of one job: its page, the interstitial that redirects to the student's
    resume page (or straight to the form page), the education check and the full-page form."""
    routes = {
        job_path: "internship_easy.html",
        form_page_path(job_path): form,
        FORM_SCRIPT_PATH: "form_page.js",
        submit_path(job_path): "submit_response.json",
    }
    redirects = {interstitial_path(job_path): form_page_path(job_path)}
    if via_resume_page:
        routes[RESUME_PATH] = "student_resume.html"
        routes[EDUCATION_CHECK_PATH] = "education_check_response.json"
        redirects = {interstitial_path(job_path): RESUME_REDIRECT}
    return await serve(page, routes, redirects)


def portal() -> InternshalaPortal:
    return InternshalaPortal(sleep=no_sleep, wait_timeout_ms=1_000)


def card(path: str = INTERNSHIP) -> JobCard:
    return JobCard(
        portal_job_id="4100001",
        url=f"{BASE}{path}",
        title="Data Analytics",
        company="Example Labs",
        location="Mumbai",
        experience_text="",
        salary_text="₹ 10,000 - 15,000 /month",
    )


# ---- search ------------------------------------------------------------------------------------


async def test_search_reads_only_the_cards_before_the_banner(page: Page) -> None:
    site = await serve(page, {LISTING: "listing_page_1.html"})

    cards = await portal().search(page, f"{BASE}{LISTING}", max_pages=3)

    assert cards == [
        JobCard(
            portal_job_id="4100001",
            url=f"{BASE}{INTERNSHIP}",
            title="Data Analytics",
            company="Example Labs",
            location="Mumbai, Thane",
            experience_text="",
            salary_text="₹ 10,000 - 15,000 /month",
        ),
        JobCard(
            portal_job_id="4100002",
            url=f"{BASE}/internship/detail/business-analytics-internship-in-mumbai-at-sample-traders1800000002",
            title="Business Analytics",
            company="Sample Traders",
            location="Mumbai",
            experience_text="",
            salary_text="Unpaid",
        ),
    ]
    assert ("GET", f"{LISTING}page-2/") not in site.requests


async def test_search_follows_pages_until_one_has_nothing_new(page: Page) -> None:
    listing = "/internships/python-internship-in-mumbai/"
    site = await serve(
        page,
        {
            listing: "listing_page_2.html",
            f"{listing}page-2/": "listing_next_page.html",
            f"{listing}page-3/": "listing_next_page.html",
            f"{listing}page-4/": "listing_empty.html",
        },
    )

    cards = await portal().search(page, f"{BASE}{listing}", max_pages=4)

    assert [c.portal_job_id for c in cards] == ["4100004", "4100001", "4100005"]
    assert ("GET", f"{listing}page-2/") in site.requests
    assert ("GET", f"{listing}page-3/") in site.requests
    assert ("GET", f"{listing}page-4/") not in site.requests


async def test_an_empty_later_page_ends_the_search(page: Page) -> None:
    listing = "/internships/python-internship-in-mumbai/"
    site = await serve(
        page, {listing: "listing_page_2.html", f"{listing}page-2/": "listing_empty.html"}
    )

    cards = await portal().search(page, f"{BASE}{listing}", max_pages=3)

    assert [c.portal_job_id for c in cards] == ["4100004", "4100001"]
    assert ("GET", f"{listing}page-2/") in site.requests


async def test_max_pages_caps_the_paging(page: Page) -> None:
    listing = "/internships/python-internship-in-mumbai/"
    site = await serve(
        page,
        {listing: "listing_page_2.html", f"{listing}page-2/": "listing_next_page.html"},
    )

    cards = await portal().search(page, f"{BASE}{listing}", max_pages=1)

    assert [c.portal_job_id for c in cards] == ["4100004", "4100001"]
    assert ("GET", f"{listing}page-2/") not in site.requests


async def test_a_banner_first_means_no_matching_jobs(page: Page) -> None:
    listing = "/internships/data-analytics-internship-in-thane/"
    await serve(page, {listing: "listing_no_matches.html"})

    assert await portal().search(page, f"{BASE}{listing}", max_pages=2) == []


async def test_a_first_page_with_neither_cards_nor_banner_is_a_layout_change(page: Page) -> None:
    await serve(page, {LISTING: "listing_empty.html"})

    with pytest.raises(PageLayoutChanged, match="neither job cards nor the end banner"):
        await portal().search(page, f"{BASE}{LISTING}", max_pages=2)


async def test_job_cards_read_the_yearly_salary_and_experience(page: Page) -> None:
    listing = "/fresher-jobs/data-analyst-jobs-in-mumbai/"
    await serve(page, {listing: "jobs_listing.html"})

    cards = await portal().search(page, f"{BASE}{listing}", max_pages=1)

    assert [(c.location, c.salary_text, c.experience_text) for c in cards] == [
        ("Mumbai, Pune", "₹ 3,44,000 - 4,20,000 /year", "No experience required"),
        ("Mumbai", "₹ 4,80,000 /year", "1 year(s)"),
    ]


async def test_a_redirected_search_link_gives_no_cards_and_a_warning(
    page: Page, caplog: pytest.LogCaptureFixture
) -> None:
    listing = "/internships/data-analytics-internship-in-atlantis/"
    await serve(page, {listing: "listing_redirected.html"})

    with caplog.at_level(logging.WARNING):
        cards = await portal().search(page, f"{BASE}{listing}", max_pages=2)

    assert cards == []
    assert f"search link {BASE}{listing} opened /internships/ instead" in caplog.text


async def test_a_later_page_redirect_keeps_the_cards_found_so_far(
    page: Page, caplog: pytest.LogCaptureFixture
) -> None:
    listing = "/internships/python-internship-in-mumbai/"
    site = await serve(
        page,
        {
            listing: "listing_page_2.html",
            f"{listing}page-2/": "listing_redirected.html",
            f"{listing}page-3/": "listing_next_page.html",
        },
    )

    with caplog.at_level(logging.WARNING):
        cards = await portal().search(page, f"{BASE}{listing}", max_pages=3)

    assert [c.portal_job_id for c in cards] == ["4100004", "4100001"]
    assert ("GET", f"{listing}page-2/") in site.requests
    assert ("GET", f"{listing}page-3/") not in site.requests
    assert "search link" not in caplog.text


# ---- job pages ---------------------------------------------------------------------------------


async def test_an_internship_page_reads_the_facts_and_details(page: Page) -> None:
    await serve(page, {INTERNSHIP: "internship_easy.html"})

    detail = await portal().get_job(page, card())

    assert detail.apply_type is ApplyType.EASY
    assert detail.employment_text == "Internship"
    assert detail.description.startswith(
        "Start Date: Immediately\nDuration: 3 Months\nStipend: ₹ 10,000 - 15,000 /month\n"
        "Apply By: 31 Dec' 26\nAbout the internship"
    )
    assert "Who can apply" in detail.description
    assert "Number of openings" in detail.description


async def test_an_unpaid_internship_says_so_in_its_facts(page: Page) -> None:
    path = "/internship/detail/business-analytics-internship-in-mumbai-at-sample-traders1800000002"
    await serve(page, {path: "internship_unpaid.html"})

    detail = await portal().get_job(page, card(path))

    assert "Stipend: Unpaid" in detail.description
    assert detail.apply_type is ApplyType.EASY


@pytest.mark.parametrize(
    ("fixture", "apply_type"),
    [
        ("internship_easy.html", ApplyType.EASY),
        ("internship_already_applied.html", ApplyType.ALREADY_APPLIED),
        ("internship_pro_locked.html", ApplyType.UNAVAILABLE),
        ("internship_other_job_link.html", ApplyType.UNAVAILABLE),
        ("job_external.html", ApplyType.EXTERNAL),
        ("job_closed.html", ApplyType.UNAVAILABLE),
    ],
)
async def test_apply_types(page: Page, fixture: str, apply_type: ApplyType) -> None:
    await serve(page, {JOB: fixture})

    assert (await portal().get_job(page, card(JOB))).apply_type is apply_type


async def test_a_job_page_reads_the_job_type_label(page: Page) -> None:
    await serve(page, {JOB: "job_external.html", f"{JOB}-2": "job_closed.html"})
    internshala = portal()

    assert (await internshala.get_job(page, card(JOB))).employment_text == "Part time"
    assert (await internshala.get_job(page, card(f"{JOB}-2"))).employment_text == "Full Time"


async def test_a_page_without_job_details_is_a_layout_change(page: Page) -> None:
    await serve(page, {INTERNSHIP: "login.html"})

    with pytest.raises(PageLayoutChanged, match="job details not found"):
        await portal().get_job(page, card())


async def test_an_off_site_job_link_is_never_opened(page: Page) -> None:
    site = await serve(page, {})
    off_site = JobCard("1", "https://jobs.example.org/apply/1", "Data Analytics", "X", "", "", "")

    with pytest.raises(OffSiteNavigation):
        await portal().get_job(page, off_site)
    assert site.requests == []


# ---- blocks and session ------------------------------------------------------------------------


async def test_a_visible_recaptcha_challenge_blocks(page: Page) -> None:
    await serve(page, {INTERNSHIP: "captcha_challenge.html"})

    with pytest.raises(PortalBlocked) as blocked:
        await portal().get_job(page, card())
    assert blocked.value.kind is BlockKind.CAPTCHA


async def test_the_invisible_recaptcha_and_job_text_are_not_blocks(page: Page) -> None:
    await serve(page, {INTERNSHIP: "internship_easy.html"})
    await page.goto(f"{BASE}{INTERNSHIP}")

    assert await portal().detect_block(page) is None


async def test_a_limit_notice_outside_the_job_text_blocks(page: Page) -> None:
    await serve(page, {INTERNSHIP: "internship_easy.html"})
    await page.goto(f"{BASE}{INTERNSHIP}")
    await page.evaluate(
        "document.body.insertAdjacentHTML('afterbegin', "
        "'<div class=\"alert\">Sorry, you cannot apply to more internships today.</div>')"
    )

    assert await portal().detect_block(page) is BlockKind.LIMIT


async def test_logged_in_on_the_dashboard(page: Page) -> None:
    await serve(page, {"/student/dashboard": "student_dashboard.html"})

    assert await portal().is_logged_in(page)


async def test_logged_out_when_the_dashboard_sends_to_the_login_page(page: Page) -> None:
    site = await serve(page, {"/login/student": "login.html"})

    async def to_login(route: Route) -> None:
        await route.fulfill(status=302, headers={"location": f"{BASE}/login/student"})

    await page.route(f"{BASE}/student/dashboard", to_login)

    assert not await portal().is_logged_in(page)
    assert ("POST", "/login/student") not in site.requests


# ---- the apply form ----------------------------------------------------------------------------


async def open_form(page: Page, form: str, job_path: str = INTERNSHIP) -> InternshalaPortal:
    """Serve the apply flow of the job with `form` as its form page, open the job and start
    applying."""
    await serve_apply_flow(page, form, job_path)
    internshala = portal()
    await internshala.get_job(page, card(job_path))
    assert await internshala.start_apply(page) is ApplyStartOutcome.QUESTIONS
    return internshala


async def record_events_outside_job_pages(page: Page) -> list[str]:
    """Every click, input and key press on any page but a job page, whatever its host."""
    events: list[str] = []

    def record(kind: str) -> None:
        events.append(kind)

    await page.expose_function("recordEvent", record)
    await page.add_init_script(
        """for (const type of ["click", "input", "keydown"]) {
            document.addEventListener(type, () => {
                if (!location.pathname.startsWith("/internship/detail/")) window.recordEvent(type);
            }, true);
        }"""
    )
    return events


async def test_apply_goes_from_the_job_page_through_the_resume_page_to_the_form(
    page: Page,
) -> None:
    site = await serve_apply_flow(page, "form_live.html")
    internshala = portal()
    await internshala.get_job(page, card())

    assert await internshala.start_apply(page) is ApplyStartOutcome.QUESTIONS

    assert page.url == f"{BASE}{form_page_path(INTERNSHIP)}"
    visited = [path for _, path in site.requests if not path.startswith("/recaptcha/")]
    assert visited == [
        INTERNSHIP,
        interstitial_path(INTERNSHIP),
        RESUME_PATH,
        EDUCATION_CHECK_PATH,
        form_page_path(INTERNSHIP),
        FORM_SCRIPT_PATH,
    ]
    assert not any(path.startswith("/application/submit/") for _, path in site.requests)
    assert [method for method, path in site.requests if path == EDUCATION_CHECK_PATH] == ["POST"]


async def test_the_resume_page_gets_one_click_on_proceed_and_nothing_typed(page: Page) -> None:
    await serve_apply_flow(page, "form_live.html")
    internshala = portal()
    await internshala.get_job(page, card())

    await internshala.start_apply(page)

    events = await page.evaluate("JSON.parse(sessionStorage.getItem('resumeEvents'))")
    assert events == ["click:btn btn-large education_incomplete proceed-btn"]


async def test_the_live_form_reads_its_cover_letter_availability_and_employer_questions(
    page: Page,
) -> None:
    internshala = await open_form(page, "form_live.html")
    expected = [
        COVER_LETTER,
        Question(
            "Confirm your availability",
            QuestionKind.SINGLE_CHOICE,
            options=(
                "Yes, I am available to join immediately",
                "No (Please specify your availability)",
            ),
        ),
        Question(
            "Have you completed your graduation?",
            QuestionKind.SINGLE_CHOICE,
            options=("Yes", "No"),
        ),
        Question("Are you proficient in either Python or SQL?", QuestionKind.TEXT),
    ]
    answers = [LETTER, expected[1].options[0], "Yes", "Yes, both"]

    for question, answer in zip(expected, answers, strict=True):
        assert await internshala.read_question(page) == question
        await internshala.answer_question(page, question, answer)

    assert await internshala.read_question(page) is None
    assert await page.locator("#Yes_7547492").is_checked()
    assert await page.locator("#custom_question_text_7547494").input_value() == "Yes, both"
    sent = await page.locator('textarea[name="cover_letter"]').input_value()
    assert sent.split() == LETTER.split()


async def test_an_interstitial_that_goes_straight_to_the_form_page_also_works(page: Page) -> None:
    site = await serve_apply_flow(page, "form_cover_letter.html", via_resume_page=False)
    internshala = portal()
    await internshala.get_job(page, card())

    assert await internshala.start_apply(page) is ApplyStartOutcome.QUESTIONS

    assert await internshala.read_question(page) == COVER_LETTER
    assert all(path != RESUME_PATH for _, path in site.requests)


async def test_a_form_page_url_with_a_trailing_slash_is_the_same_job(page: Page) -> None:
    site = await serve_apply_flow(page, "form_cover_letter.html", via_resume_page=False)
    site.redirects[interstitial_path(INTERNSHIP)] = f"{form_page_path(INTERNSHIP)}/"
    site.routes[f"{form_page_path(INTERNSHIP)}/"] = "form_cover_letter.html"
    internshala = portal()
    await internshala.get_job(page, card())

    assert await internshala.start_apply(page) is ApplyStartOutcome.QUESTIONS


async def test_a_visible_apply_link_is_clicked_when_an_earlier_one_is_hidden(page: Page) -> None:
    await serve_apply_flow(page, "form_cover_letter.html")
    internshala = portal()
    await internshala.get_job(page, card())
    await page.evaluate("document.querySelector('.top_apply_now_cta').style.display = 'none'")

    assert await internshala.start_apply(page) is ApplyStartOutcome.QUESTIONS


async def test_a_pro_locked_job_is_never_applied_to(page: Page) -> None:
    site = await serve(page, {INTERNSHIP: "internship_pro_locked.html"})
    internshala = portal()
    await internshala.get_job(page, card())

    with pytest.raises(PageLayoutChanged, match="PRO-locked"):
        await internshala.start_apply(page)
    assert site.requests == [("GET", INTERNSHIP)]


async def test_a_job_with_any_pro_locked_apply_link_is_never_applied_to(page: Page) -> None:
    site = await serve_apply_flow(page, "form_cover_letter.html")
    internshala = portal()
    await internshala.get_job(page, card())
    await page.evaluate(
        "document.querySelector('.apply_now_button button').classList.add('pro_locked_container')"
    )

    with pytest.raises(PageLayoutChanged, match="PRO-locked"):
        await internshala.start_apply(page)
    assert ("GET", interstitial_path(INTERNSHIP)) not in site.requests


async def test_a_resume_page_without_proceed_is_a_layout_change(page: Page) -> None:
    site = await serve_apply_flow(page, "form_cover_letter.html")
    await page.add_init_script(
        "document.addEventListener('DOMContentLoaded', () =>"
        " document.querySelector('.proceed-btn')?.remove())"
    )
    internshala = portal()
    await internshala.get_job(page, card())

    with pytest.raises(PageLayoutChanged, match="no Proceed to application button"):
        await internshala.start_apply(page)
    assert ("GET", form_page_path(INTERNSHIP)) not in site.requests


async def test_a_form_page_that_never_opens_is_a_layout_change(page: Page) -> None:
    site = await serve_apply_flow(page, "listing_empty.html")
    internshala = portal()
    await internshala.get_job(page, card())

    with pytest.raises(PageLayoutChanged, match="the application form did not open"):
        await internshala.start_apply(page)
    assert not any(path.startswith("/application/submit/") for _, path in site.requests)


async def test_a_form_page_for_another_job_is_a_layout_change(page: Page) -> None:
    site = await serve_apply_flow(page, "form_cover_letter.html", via_resume_page=False)
    site.redirects[interstitial_path(INTERNSHIP)] = form_page_path(OTHER_INTERNSHIP)
    site.routes[form_page_path(OTHER_INTERNSHIP)] = "form_cover_letter.html"
    internshala = portal()
    await internshala.get_job(page, card())

    with pytest.raises(PageLayoutChanged, match="form opened for a different job"):
        await internshala.start_apply(page)


async def test_an_apply_step_that_leaves_internshala_is_stopped(page: Page) -> None:
    site = await serve_apply_flow(page, "form_cover_letter.html", via_resume_page=False)
    site.redirects[interstitial_path(INTERNSHIP)] = "https://jobs.example.org/apply/1"
    internshala = portal()
    await internshala.get_job(page, card())

    with pytest.raises(OffSiteNavigation):
        await internshala.start_apply(page)
    assert page.url == "about:blank"


async def test_a_form_page_on_another_host_is_left_without_a_click_or_a_key(page: Page) -> None:
    site = await serve_apply_flow(page, "form_cover_letter.html", via_resume_page=False)
    site.redirects[interstitial_path(INTERNSHIP)] = (
        f"https://jobs.example.org{form_page_path(INTERNSHIP)}"
    )
    events = await record_events_outside_job_pages(page)
    internshala = portal()
    await internshala.get_job(page, card())

    with pytest.raises(OffSiteNavigation):
        await internshala.start_apply(page)

    assert page.url == "about:blank"
    assert events == []
    assert not any(path.startswith("/application/submit/") for _, path in site.requests)


async def test_a_resume_page_on_another_host_never_gets_its_proceed_clicked(page: Page) -> None:
    site = await serve_apply_flow(page, "form_cover_letter.html")
    site.redirects[interstitial_path(INTERNSHIP)] = f"https://jobs.example.org{RESUME_PATH}"
    events = await record_events_outside_job_pages(page)
    internshala = portal()
    await internshala.get_job(page, card())

    with pytest.raises(OffSiteNavigation):
        await internshala.start_apply(page)

    assert page.url == "about:blank"
    assert events == []
    assert ("POST", EDUCATION_CHECK_PATH) not in site.requests


@pytest.mark.parametrize(
    ("left_for", "problem"),
    [
        (f"https://jobs.example.org{RESUME_PATH}", OffSiteNavigation),
        (f"{BASE}/student/dashboard", PageLayoutChanged),
    ],
)
async def test_proceed_is_not_clicked_when_the_page_changed_during_the_pause(
    page: Page, left_for: str, problem: type[Exception]
) -> None:
    site = await serve_apply_flow(page, "form_cover_letter.html")
    site.routes["/student/dashboard"] = "student_resume.html"
    events = await record_events_outside_job_pages(page)

    async def leave_while_pausing_on_the_resume_page(_seconds: float) -> None:
        if urlparse(page.url).path == RESUME_PATH and page.url.startswith(BASE):
            await page.goto(left_for)

    internshala = InternshalaPortal(
        sleep=leave_while_pausing_on_the_resume_page, wait_timeout_ms=1_000
    )
    await internshala.get_job(page, card())

    with pytest.raises(problem):
        await internshala.start_apply(page)

    assert events == []
    assert ("POST", EDUCATION_CHECK_PATH) not in site.requests


async def test_the_cover_letter_is_a_tailored_text_question(page: Page) -> None:
    internshala = await open_form(page, "form_cover_letter.html")

    assert await internshala.read_question(page) == COVER_LETTER


async def test_the_cover_letter_is_read_back_from_the_textarea_the_form_sends(page: Page) -> None:
    internshala = await open_form(page, "form_cover_letter.html")
    await internshala.read_question(page)

    await internshala.answer_question(page, COVER_LETTER, LETTER)

    sent = await page.locator('textarea[name="cover_letter"]').input_value()
    assert sent.split() == LETTER.split()


async def test_a_cover_letter_the_form_would_not_send_is_a_layout_change(page: Page) -> None:
    internshala = await open_form(page, "form_cover_letter.html")
    await page.evaluate(
        """() => document.querySelector(".ql-editor").addEventListener(
            "input", (event) => event.stopPropagation()
        )"""
    )
    await internshala.read_question(page)

    with pytest.raises(PageLayoutChanged, match="does not show the answer"):
        await internshala.answer_question(page, COVER_LETTER, LETTER)
    assert await page.locator('textarea[name="cover_letter"]').input_value() == ""


async def test_questions_come_in_page_order_until_none_is_left(page: Page) -> None:
    internshala = await open_form(page, "form_questions.html")
    expected = [
        COVER_LETTER,
        Question("Which tools have you used to clean data?", QuestionKind.TEXT, max_length=500),
        Question(
            "Can you work from our Mumbai office?",
            QuestionKind.SINGLE_CHOICE,
            options=("Yes", "No"),
        ),
        Question(
            "Which of these have you used?",
            QuestionKind.MULTI_CHOICE,
            options=("Excel", "SQL", "Power BI"),
        ),
    ]
    answers = [LETTER, "Excel and SQL", "Yes", encode_choices(["Excel", "SQL"])]

    for question, answer in zip(expected, answers, strict=True):
        assert await internshala.read_question(page) == question
        await internshala.answer_question(page, question, answer)

    assert await internshala.read_question(page) is None
    form = page.locator("#application-form")
    assert " ".join((await form.locator(".ql-editor").inner_text()).split()) == " ".join(
        LETTER.split()
    )
    assert await form.locator("#question_1").input_value() == "Excel and SQL"
    assert await form.locator("#question_2_yes").is_checked()
    checked = [await form.locator(f"#question_3_{name}").is_checked() for name in ("excel", "sql")]
    assert checked == [True, True]
    assert not await form.locator("#question_3_power_bi").is_checked()


async def test_the_availability_choice_follows_the_cover_letter(page: Page) -> None:
    internshala = await open_form(page, "form_availability_cover_letter.html", job_path=JOB)
    availability = Question(
        "Confirm your availability",
        QuestionKind.SINGLE_CHOICE,
        options=(
            "Yes, I am available to join immediately",
            "No (Please specify your availability)",
        ),
    )

    assert await internshala.read_question(page) == COVER_LETTER
    await internshala.answer_question(page, COVER_LETTER, LETTER)
    assert await internshala.read_question(page) == availability
    await internshala.answer_question(page, availability, availability.options[0])

    assert await internshala.read_question(page) is None
    assert await page.locator("#radio1").is_checked()


async def test_an_unrelated_radio_in_the_availability_field_never_shifts_the_choice(
    page: Page,
) -> None:
    internshala = await open_form(page, "form_availability_cover_letter.html", job_path=JOB)
    await page.evaluate(
        """() => {
            const question = document.querySelector(
                "#confirm_availability_container .question-heading"
            );
            question.insertAdjacentHTML(
                "afterend", '<input type="radio" id="newsletter" name="newsletter" value="yes">'
            );
            document.querySelector("#radio1").checked = false;
        }"""
    )
    await internshala.read_question(page)
    await internshala.answer_question(page, COVER_LETTER, LETTER)
    availability = await internshala.read_question(page)
    assert availability is not None

    await internshala.answer_question(page, availability, availability.options[0])

    assert await page.locator("#radio1").is_checked()
    assert not await page.locator("#newsletter").is_checked()
    assert await internshala.read_question(page) is None


async def test_an_availability_choice_that_asks_for_more_is_unsupported(page: Page) -> None:
    internshala = await open_form(page, "form_availability_cover_letter.html", job_path=JOB)
    await internshala.read_question(page)
    await internshala.answer_question(page, COVER_LETTER, LETTER)
    availability = await internshala.read_question(page)
    assert availability is not None

    with pytest.raises(UnsupportedQuestion, match="asks for more details"):
        await internshala.answer_question(page, availability, availability.options[1])


async def test_an_employer_question_with_a_dropdown_is_unsupported(page: Page) -> None:
    internshala = await open_form(page, "form_select_question.html")
    await internshala.read_question(page)
    await internshala.answer_question(page, COVER_LETTER, LETTER)

    with pytest.raises(UnsupportedQuestion, match="cannot fill in"):
        await internshala.read_question(page)


async def test_an_employer_question_with_a_file_input_is_unsupported_and_left_alone(
    page: Page,
) -> None:
    file_choosers: list[FileChooser] = []

    def on_file_chooser(chooser: FileChooser) -> None:
        file_choosers.append(chooser)

    page.on("filechooser", on_file_chooser)
    internshala = await open_form(page, "form_file_question.html")
    await internshala.read_question(page)
    await internshala.answer_question(page, COVER_LETTER, LETTER)
    await page.evaluate("window.clicked = []")

    with pytest.raises(UnsupportedQuestion, match="cannot fill in"):
        await internshala.read_question(page)
    assert await page.evaluate("window.clicked") == []
    assert await page.locator("#question_1").input_value() == ""
    assert await page.evaluate("document.querySelector('#question_1_file').files.length") == 0
    assert file_choosers == []


async def test_owner_typing_in_the_form_is_a_takeover_with_nothing_entered(page: Page) -> None:
    internshala = await open_form(page, "form_questions.html")
    await internshala.read_question(page)
    await page.locator("#question_1").fill("The owner's own words")

    with pytest.raises(TakenOverInBrowser):
        await internshala.answer_question(page, COVER_LETTER, LETTER)
    assert (await page.locator(".ql-editor").inner_text()).strip() == ""


async def test_the_takeover_watch_returns_once_the_owner_changes_the_form(page: Page) -> None:
    internshala = await open_form(page, "form_questions.html")
    await internshala.read_question(page)
    await page.locator("#question_2_no").check()

    await internshala.watch_for_takeover(page)


async def test_a_choice_that_does_not_stick_is_a_layout_change(page: Page) -> None:
    internshala = await open_form(page, "form_questions.html")
    await internshala.read_question(page)
    await internshala.answer_question(page, COVER_LETTER, LETTER)
    await internshala.read_question(page)
    await internshala.answer_question(
        page, Question("Which tools have you used to clean data?", QuestionKind.TEXT), "Excel"
    )
    office = await internshala.read_question(page)
    assert office is not None
    await page.evaluate(
        "document.querySelector('#question_2_yes').addEventListener("
        "'click', (event) => event.preventDefault())"
    )

    with pytest.raises(PageLayoutChanged, match="does not show the answer"):
        await internshala.answer_question(page, office, "Yes")


async def test_submit_clicks_only_submit_and_never_the_similar_jobs_overlay(page: Page) -> None:
    internshala = await open_form(page, "form_cover_letter.html")
    await internshala.read_question(page)
    await internshala.answer_question(page, COVER_LETTER, LETTER)
    await page.evaluate("window.clicked = []")

    await internshala.submit_application(page)

    assert await page.evaluate("window.clicked") == ["submit"]
    assert await page.evaluate("window.submits") == 1
    assert await page.locator("#similar_jobs_modal").is_visible()
    assert await page.evaluate("window.similarClicked") is None


async def test_a_takeover_between_an_answer_and_the_next_read_keeps_the_owners_text(
    page: Page,
) -> None:
    internshala = await open_form(page, "form_questions.html")
    await internshala.read_question(page)
    await internshala.answer_question(page, COVER_LETTER, LETTER)
    await page.locator("#question_1").fill("The owner's own words")

    with pytest.raises(TakenOverInBrowser):
        await internshala.read_question(page)
    assert await page.locator("#question_1").input_value() == "The owner's own words"


async def test_a_takeover_after_the_last_answer_blocks_submit_without_a_click(page: Page) -> None:
    internshala = await open_form(page, "form_cover_letter.html")
    await internshala.read_question(page)
    await internshala.answer_question(page, COVER_LETTER, LETTER)
    await page.locator(".ql-editor").fill("The owner's edited letter for this job.")
    await page.evaluate("window.clicked = []")

    with pytest.raises(TakenOverInBrowser):
        await internshala.submit_application(page)

    assert await page.evaluate("window.clicked") == []
    assert await page.evaluate("window.submits") == 0


async def test_the_application_is_confirmed_by_reloading_the_job_page(page: Page) -> None:
    site = await serve_apply_flow(page, "form_cover_letter.html")
    internshala = portal()
    await internshala.get_job(page, card())
    await internshala.start_apply(page)
    await internshala.read_question(page)
    await internshala.answer_question(page, COVER_LETTER, LETTER)
    await internshala.submit_application(page)
    site.routes[INTERNSHIP] = "internship_already_applied.html"

    assert await internshala.confirm_applied(page)
    assert site.requests.count(("POST", SUBMIT_PATH)) == 1
    assert site.requests[-1] == ("GET", INTERNSHIP)


async def test_confirmed_when_the_applied_control_is_drawn_after_the_page_loads(
    page: Page,
) -> None:
    site = await serve(page, {INTERNSHIP: "internship_easy.html"})
    internshala = portal()
    await internshala.get_job(page, card())
    site.routes[INTERNSHIP] = "internship_applied_late.html"

    assert await internshala.confirm_applied(page)


async def test_not_confirmed_while_the_job_page_still_offers_easy_apply(page: Page) -> None:
    internshala = await open_form(page, "form_cover_letter.html")

    assert not await internshala.confirm_applied(page)


async def test_a_form_that_stays_open_after_submit_is_a_layout_change(page: Page) -> None:
    internshala = await open_form(page, "form_cover_letter.html")
    await page.evaluate(
        "document.querySelector('#application-form').addEventListener("
        "'submit', (event) => { event.preventDefault(); event.stopPropagation(); })"
    )

    with pytest.raises(PageLayoutChanged, match="stayed open after Submit"):
        await internshala.submit_application(page)


async def test_abandoning_leaves_the_form_unsent(page: Page) -> None:
    site = await serve_apply_flow(page, "form_cover_letter.html")
    internshala = portal()
    await internshala.get_job(page, card())
    await internshala.start_apply(page)
    await internshala.read_question(page)
    await internshala.answer_question(page, COVER_LETTER, LETTER)

    await internshala.abandon_apply(page)

    assert page.url == "about:blank"
    assert ("POST", SUBMIT_PATH) not in site.requests


async def test_the_owner_submitting_after_a_takeover_is_confirmed(page: Page) -> None:
    site = await serve_apply_flow(page, "form_cover_letter.html")
    internshala = portal()
    await internshala.get_job(page, card())
    await internshala.start_apply(page)
    await internshala.read_question(page)
    await page.locator(".ql-editor").fill("The owner's own letter for this job.")
    await page.locator("#submit").click()
    await page.locator("#similar_jobs_modal").wait_for()
    site.routes[INTERNSHIP] = "internship_already_applied.html"

    assert await internshala.wait_for_takeover_result(page, timeout_seconds=5)


async def test_a_takeover_with_the_form_still_open_times_out(page: Page) -> None:
    internshala = await open_form(page, "form_cover_letter.html")
    await internshala.read_question(page)

    assert not await internshala.wait_for_takeover_result(page, timeout_seconds=0)


@pytest.mark.parametrize(
    ("form", "job_path"),
    [
        ("form_cover_letter.html", INTERNSHIP),
        ("form_availability_cover_letter.html", JOB),
    ],
)
async def test_the_resume_upload_is_never_touched(page: Page, form: str, job_path: str) -> None:
    file_choosers: list[FileChooser] = []

    def on_file_chooser(chooser: FileChooser) -> None:
        file_choosers.append(chooser)

    page.on("filechooser", on_file_chooser)
    internshala = await open_form(page, form, job_path)
    while (question := await internshala.read_question(page)) is not None:
        answer = LETTER if question.tailored else question.options[0]
        await internshala.answer_question(page, question, answer)
    await internshala.submit_application(page)

    assert "custom_resume" not in await page.evaluate("window.clicked")
    assert await page.evaluate("document.querySelector('#custom_resume').files.length") == 0
    assert file_choosers == []
    with pytest.raises(UnsupportedQuestion):
        await internshala.upload_file(page, COVER_LETTER, Path("resume.pdf"))


# ---- a Submit that navigates away ---------------------------------------------------------------


async def open_form_whose_submit_navigates(page: Page, form: str) -> tuple[Site, InternshalaPortal]:
    """The form page as Internshala most likely sends it: Submit leaves for another page."""
    await page.add_init_script("window.submitNavigates = true")
    site = await serve_apply_flow(page, form)
    site.routes["/student/dashboard"] = "student_dashboard.html"
    internshala = portal()
    await internshala.get_job(page, card())
    await internshala.start_apply(page)
    return site, internshala


async def test_a_submit_that_navigates_away_is_sent_once_and_the_form_is_gone(page: Page) -> None:
    site, internshala = await open_form_whose_submit_navigates(page, "form_cover_letter.html")
    await internshala.read_question(page)
    await internshala.answer_question(page, COVER_LETTER, LETTER)

    await internshala.submit_application(page)

    assert site.requests.count(("POST", SUBMIT_PATH)) == 1
    assert urlparse(page.url).path == "/student/dashboard"
    assert await page.locator("#application-form").count() == 0


async def test_the_owner_submitting_with_a_page_that_navigates_away_is_confirmed(
    page: Page,
) -> None:
    site, internshala = await open_form_whose_submit_navigates(page, "form_cover_letter.html")
    await internshala.read_question(page)
    await page.locator(".ql-editor").fill("The owner's own letter for this job.")
    await page.locator("#submit").click()
    await page.wait_for_url(f"{BASE}/student/dashboard")
    site.routes[INTERNSHIP] = "internship_already_applied.html"

    assert await internshala.wait_for_takeover_result(page, timeout_seconds=5)
