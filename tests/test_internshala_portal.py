import logging
from collections.abc import AsyncIterator
from pathlib import Path
from urllib.parse import urlparse

import pytest
from playwright.async_api import Page, Route, async_playwright

from apply_sathi.portals.base import (
    ApplyType,
    BlockKind,
    JobCard,
    OffSiteNavigation,
    PageLayoutChanged,
    PortalBlocked,
)
from apply_sathi.portals.internshala import InternshalaPortal

FIXTURES = Path(__file__).parent / "fixtures" / "internshala"
BASE = "https://internshala.com"
LISTING = "/internships/data-analytics-internship-in-mumbai/"
INTERNSHIP = "/internship/detail/data-analytics-internship-in-mumbai-at-example-labs1800000001"
JOB = "/job/detail/fresher-data-analyst-job-in-mumbai-at-example-labs1800000101"


async def no_sleep(_seconds: float) -> None:
    return None


@pytest.fixture
async def page() -> AsyncIterator[Page]:
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        context = await browser.new_context()
        yield await context.new_page()
        await browser.close()


class Site:
    """Fixture files served by path; every request's method and path is recorded."""

    def __init__(self, routes: dict[str, str]) -> None:
        self.routes = routes
        self.requests: list[tuple[str, str]] = []

    async def handle(self, route: Route) -> None:
        path = urlparse(route.request.url).path
        self.requests.append((route.request.method, path))
        name = self.routes.get(path)
        if name is None:
            await route.fulfill(status=404, body="not found")
            return
        content_type = "application/json" if name.endswith(".json") else "text/html"
        body = (FIXTURES / name).read_text()
        await route.fulfill(status=200, content_type=content_type, body=body)


async def serve(page: Page, routes: dict[str, str]) -> Site:
    site = Site(routes)
    await page.route("**/*", site.handle)
    return site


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
        ("internship_already_applied.html", ApplyType.ALREADY_APPLIED),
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
