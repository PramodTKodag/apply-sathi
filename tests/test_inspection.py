import stat
from collections.abc import AsyncIterator
from pathlib import Path
from typing import ClassVar, cast

import pytest
from playwright.async_api import Page, async_playwright

from apply_sathi.inspection import count_selectors, inspect_portal, save_snapshot
from apply_sathi.portals.base import JobPortal, OffSiteNavigation
from apply_sathi.portals.internshala import InternshalaPortal
from apply_sathi.portals.naukri import NaukriPortal
from test_internshala_portal import serve as serve_internshala
from test_internshala_portal import serve_apply_flow
from test_naukri_portal import SEARCH_DATA_ROUTES, no_sleep, serve

BASE = "https://www.naukri.com"


@pytest.fixture
async def browser_page() -> AsyncIterator[Page]:
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        yield await (await browser.new_context()).new_page()
        await browser.close()


async def test_count_selectors(browser_page: Page) -> None:
    await serve(browser_page, {"/python-jobs": "search_page_1.html"})
    await browser_page.goto(f"{BASE}/python-jobs")
    counts = await count_selectors(
        browser_page, {"cards": "div.srp-jobtuple-wrapper", "nope": "#x"}
    )
    assert counts == {"cards": 3, "nope": 0}


async def test_inspect_reports_selectors_and_saves_private_snapshots(
    browser_page: Page, tmp_path: Path
) -> None:
    easy_path = (
        "/job-listings-senior-backend-engineer-acme-corp-hyderabad-5-to-10-years-081225000101"
    )
    direct_path = "/job-listings-lead-python-developer-globex-kolkata-8-to-12-years-081225000102"
    await serve(
        browser_page,
        {
            "/python-jobs": "search_page_1.html",
            easy_path: "job_easy.html",
            direct_path: "job_direct.html",
        }
        | SEARCH_DATA_ROUTES,
    )
    portal = NaukriPortal(sleep=no_sleep, wait_timeout_ms=1_000)
    lines = await inspect_portal(
        browser_page, portal, f"{BASE}/python-jobs", tmp_path / "snapshots"
    )
    report = "\n".join(lines)
    assert "ok      logged-in marker (1)" in report
    assert "job cards read: 2" in report
    assert (
        "card fields filled: title 2/2, company 2/2, location 2/2, experience 2/2, salary 2/2"
        in report
    )
    assert "ok      classic apply button (1)" in report
    assert "MISSING TopTier quick apply button (0)" in report
    assert "apply type: easy" in report
    snapshots = sorted((tmp_path / "snapshots").iterdir())
    assert [p.name.split("-", 2)[-1] for p in snapshots] == [
        "naukri-job.html",
        "naukri-search.html",
    ]
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in snapshots)


async def test_snapshots_are_private_even_in_an_existing_open_directory(
    browser_page: Page, tmp_path: Path
) -> None:
    directory = tmp_path / "snapshots"
    directory.mkdir(mode=0o755)
    directory.chmod(0o755)
    await browser_page.set_content("<p>hello</p>")
    path = await save_snapshot(browser_page, directory, "x")
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


async def test_inspect_reports_a_blocked_search_and_snapshots_the_challenge(
    browser_page: Page, tmp_path: Path
) -> None:
    await serve(browser_page, {"/python-jobs": "captcha.html"})
    portal = NaukriPortal(sleep=no_sleep, wait_timeout_ms=1_000)
    lines = await inspect_portal(browser_page, portal, f"{BASE}/python-jobs", tmp_path / "snap")
    assert lines[0].startswith("Search page blocked by a captcha check")
    assert not any("card" in line for line in lines)
    assert [p.name.split("-", 2)[-1] for p in (tmp_path / "snap").iterdir()] == [
        "naukri-search.html"
    ]


async def test_inspect_reports_a_missing_job_description_with_counts(
    browser_page: Page, tmp_path: Path
) -> None:
    easy_path = (
        "/job-listings-senior-backend-engineer-acme-corp-hyderabad-5-to-10-years-081225000101"
    )
    await serve(
        browser_page,
        {"/python-jobs": "search_page_1.html", "/missing": "search_empty.html"}
        | {easy_path: "search_empty.html"}
        | SEARCH_DATA_ROUTES,
    )
    portal = NaukriPortal(sleep=no_sleep, wait_timeout_ms=1_000)
    lines = await inspect_portal(browser_page, portal, f"{BASE}/python-jobs", tmp_path / "snap")
    report = "\n".join(lines)
    assert "Job page failed: PageLayoutChanged: job description not found" in report
    assert "MISSING classic apply button (0)" in report
    names = sorted(p.name.split("-", 2)[-1] for p in (tmp_path / "snap").iterdir())
    assert names == ["naukri-job.html", "naukri-search.html"]


async def test_inspect_reports_a_toptier_search_and_job_page(
    browser_page: Page, tmp_path: Path
) -> None:
    job_path = "/job-listings-principal-engineer-umbrella-labs-pune-10-to-15-years-171226000201"
    await serve(
        browser_page,
        {"/python-jobs": "toptier_search.html", job_path: "toptier_job_quick_apply.html"}
        | SEARCH_DATA_ROUTES,
    )
    portal = NaukriPortal(sleep=no_sleep, wait_timeout_ms=1_000)
    lines = await inspect_portal(browser_page, portal, f"{BASE}/python-jobs", tmp_path / "snap")
    report = "\n".join(lines)
    assert "job cards read: 2" in report
    assert (
        "card fields filled: title 2/2, company 2/2, location 2/2, experience 2/2, salary 1/2"
        in report
    )
    assert "ok      TopTier quick apply button (1)" in report
    assert "ok      TopTier job description (1)" in report
    assert "MISSING TopTier applied marker (0)" in report
    assert "apply type: easy" in report
    assert not any(line.startswith("Apply form") for line in lines)


class LeavingPortal:
    """Searches go off-site; the real portal resets the page to about:blank before raising."""

    name = "naukri"
    login_url = ""
    search_selectors: ClassVar[dict[str, str]] = {"card": "div"}
    job_selectors: ClassVar[dict[str, str]] = {"title": "h1"}

    async def search(self, page: Page, url: str, max_pages: int) -> list[object]:
        await page.goto("about:blank")
        raise OffSiteNavigation("left Naukri for host evil.example.com")


async def test_inspect_reports_off_site_without_counts_or_snapshot(
    browser_page: Page, tmp_path: Path
) -> None:
    portal = cast(JobPortal, LeavingPortal())
    lines = await inspect_portal(browser_page, portal, f"{BASE}/python-jobs", tmp_path / "snap")
    assert lines == ["Search page failed: OffSiteNavigation: left Naukri for host evil.example.com"]
    assert not (tmp_path / "snap").exists()


INTERNSHALA = "https://internshala.com"
INTERNSHALA_LISTING = "/internships/data-analytics-internship-in-mumbai/"
INTERNSHALA_JOB = "/internship/detail/data-analytics-internship-in-mumbai-at-example-labs1800000001"
INTERNSHALA_SUBMIT = (
    "/application/submit/data-analytics-internship-in-mumbai-at-example-labs1800000001"
)


async def test_inspect_opens_the_apply_form_counts_it_and_leaves_without_submitting(
    browser_page: Page, tmp_path: Path
) -> None:
    site = await serve_apply_flow(browser_page, "form_questions.html", INTERNSHALA_JOB)
    site.routes[INTERNSHALA_LISTING] = "listing_page_1.html"
    portal = InternshalaPortal(sleep=no_sleep, wait_timeout_ms=1_000)

    lines = await inspect_portal(
        browser_page, portal, f"{INTERNSHALA}{INTERNSHALA_LISTING}", tmp_path / "snap"
    )

    report = "\n".join(lines)
    assert "ok      apply now link (3)" in report
    assert "MISSING pro-locked apply button (only locked jobs) (0)" in report
    assert "Apply form\n  ok      apply form (1)" in report
    assert "ok      cover letter editor (only some forms) (1)" in report
    assert "MISSING availability options (only some forms) (0)" in report
    assert "ok      employer question (only some forms) (3)" in report
    assert "ok      submit button (1)" in report
    assert ("POST", INTERNSHALA_SUBMIT) not in site.requests
    assert ("POST", "/student/is_education_detail_filled") in site.requests
    assert browser_page.url == "about:blank"
    names = sorted(p.name.split("-", 2)[-1] for p in (tmp_path / "snap").iterdir())
    assert names == [
        "internshala-apply-form.html",
        "internshala-job.html",
        "internshala-search.html",
    ]


async def test_inspect_reports_an_apply_form_that_does_not_open(
    browser_page: Page, tmp_path: Path
) -> None:
    await serve_internshala(
        browser_page,
        {INTERNSHALA_LISTING: "listing_page_1.html", INTERNSHALA_JOB: "internship_easy.html"},
    )
    portal = InternshalaPortal(sleep=no_sleep, wait_timeout_ms=1_000)

    lines = await inspect_portal(
        browser_page, portal, f"{INTERNSHALA}{INTERNSHALA_LISTING}", tmp_path / "snap"
    )

    assert lines[-2] == "Apply form failed: PageLayoutChanged: the application form did not open"
    assert lines[-1].endswith("internshala-apply-form.html")
    assert browser_page.url == "about:blank"


async def test_inspect_skips_the_apply_form_when_the_first_job_is_not_easy_apply(
    browser_page: Page, tmp_path: Path
) -> None:
    site = await serve_internshala(
        browser_page,
        {INTERNSHALA_LISTING: "listing_page_1.html", INTERNSHALA_JOB: "job_external.html"},
    )
    portal = InternshalaPortal(sleep=no_sleep, wait_timeout_ms=1_000)

    lines = await inspect_portal(
        browser_page, portal, f"{INTERNSHALA}{INTERNSHALA_LISTING}", tmp_path / "snap"
    )

    assert lines[-1] == "Apply form: not checked; the first job is not an easy apply"
    assert not any(path.startswith("/student/interstitial/") for _, path in site.requests)


async def test_inspect_never_opens_naukris_apply(browser_page: Page, tmp_path: Path) -> None:
    easy_path = (
        "/job-listings-senior-backend-engineer-acme-corp-hyderabad-5-to-10-years-081225000101"
    )
    await serve(
        browser_page,
        {"/python-jobs": "search_page_1.html", easy_path: "job_easy.html"} | SEARCH_DATA_ROUTES,
    )
    clicks: list[str] = []

    def record_click(target_id: str) -> None:
        clicks.append(target_id)

    await browser_page.expose_function("recordClick", record_click)
    await browser_page.add_init_script(
        "document.addEventListener('click', (event) => window.recordClick(event.target.id))"
    )
    portal = NaukriPortal(sleep=no_sleep, wait_timeout_ms=1_000)

    lines = await inspect_portal(browser_page, portal, f"{BASE}/python-jobs", tmp_path / "snap")

    assert not any(line.startswith("Apply form") for line in lines)
    assert clicks == []
