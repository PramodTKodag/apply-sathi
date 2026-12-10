import stat
from collections.abc import AsyncIterator
from pathlib import Path
from typing import ClassVar, cast

import pytest
from playwright.async_api import Page, async_playwright

from apply_sathi.inspection import count_selectors, inspect_portal, save_snapshot
from apply_sathi.portals.base import JobPortal, OffSiteNavigation
from apply_sathi.portals.naukri import NaukriPortal
from test_naukri_portal import no_sleep, serve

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
        },
    )
    portal = NaukriPortal(sleep=no_sleep, wait_timeout_ms=1_000)
    lines = await inspect_portal(
        browser_page, portal, f"{BASE}/python-jobs", tmp_path / "snapshots"
    )
    report = "\n".join(lines)
    assert "ok      card (3)" in report
    assert "job cards read: 2" in report
    assert "ok      apply button (1)" in report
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
        | {easy_path: "search_empty.html"},
    )
    portal = NaukriPortal(sleep=no_sleep, wait_timeout_ms=1_000)
    lines = await inspect_portal(browser_page, portal, f"{BASE}/python-jobs", tmp_path / "snap")
    report = "\n".join(lines)
    assert "Job page failed: PageLayoutChanged: job description not found" in report
    assert "MISSING apply button (0)" in report
    names = sorted(p.name.split("-", 2)[-1] for p in (tmp_path / "snap").iterdir())
    assert names == ["naukri-job.html", "naukri-search.html"]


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
