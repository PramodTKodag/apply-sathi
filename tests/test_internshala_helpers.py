import pytest

from apply_sathi.portals.base import BlockKind
from apply_sathi.portals.internshala import (
    InternshalaPortal,
    classify_block,
    is_internshala_url,
    job_url,
    listing_path,
    paged_url,
)
from apply_sathi.salary import SalaryRange

LISTING = "https://internshala.com/internships/data-analytics-internship-in-mumbai/"


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("https://internshala.com/internships/", True),
        ("https://www.internshala.com/jobs/", True),
        ("https://internshala.com:443/jobs/", True),
        ("http://internshala.com/jobs/", False),
        ("https://internshala.com.example.org/jobs/", False),
        ("https://user@internshala.com/jobs/", False),
        ("https://internshala.com:8443/jobs/", False),
        ("https://internshala.com\\@example.org/jobs/", False),
        ("https://intern shala.com/jobs/", False),
        ("https://[bad/jobs/", False),
    ],
)
def test_only_https_internshala_hosts_are_allowed(url: str, allowed: bool) -> None:
    assert is_internshala_url(url) is allowed


@pytest.mark.parametrize(
    "url",
    [
        LISTING,
        "https://internshala.com/internships/work-from-home-python-django-internships/",
        "https://internshala.com/fresher-jobs/data-analyst-jobs-in-mumbai/",
        "https://internshala.com/jobs/python-django-jobs/work-from-home/",
        "https://internshala.com/internships/data-analytics-internship-in-mumbai/stipend-10000/",
        "https://www.internshala.com/jobs/data-analyst-jobs-in-mumbai/salary-2",
    ],
)
def test_listing_links_pass(url: str) -> None:
    assert InternshalaPortal().search_url_problems([url]) == []


def test_each_bad_search_link_gets_one_message_naming_it() -> None:
    urls = [
        LISTING,
        "https://www.naukri.com/python-jobs",
        "https://internshala.com/internships/python-internship/?stipend=10000",
        "https://internshala.com/internship/detail/data-analytics-internship-at-example-labs1",
        "https://internshala.com/internships/",
    ]
    assert InternshalaPortal().search_url_problems(urls) == [
        "search.yaml: portals.internshala.search_urls[1] must be an https://internshala.com link",
        "search.yaml: portals.internshala.search_urls[2] must not have a ?… part; "
        "put filters in the path, like /stipend-10000/",
        "search.yaml: portals.internshala.search_urls[3] must be a listing under "
        "/internships/, /jobs/ or /fresher-jobs/",
        "search.yaml: portals.internshala.search_urls[4] must be a listing under "
        "/internships/, /jobs/ or /fresher-jobs/",
    ]


def test_the_search_link_is_used_as_given() -> None:
    assert InternshalaPortal().search_url(LISTING, SalaryRange(min=1.8, max=6)) == LISTING


def test_pages_after_the_first_get_a_page_segment() -> None:
    assert paged_url(LISTING, 1) == LISTING
    assert paged_url(LISTING, 2) == f"{LISTING}page-2/"
    assert paged_url(LISTING.rstrip("/"), 3) == f"{LISTING}page-3/"
    with pytest.raises(ValueError, match="start at 1"):
        paged_url(LISTING, 0)


def test_the_listing_path_ignores_the_page_and_trailing_slash() -> None:
    expected = "/internships/data-analytics-internship-in-mumbai"
    assert listing_path(LISTING) == expected
    assert listing_path(f"{LISTING}page-2/") == expected
    assert listing_path(LISTING.rstrip("/")) == expected
    assert listing_path("https://internshala.com/internships/") == "/internships"


@pytest.mark.parametrize(
    ("href", "expected"),
    [
        (
            "/internship/detail/data-analytics-internship-at-example-labs1?utm_source=search#top",
            "https://internshala.com/internship/detail/data-analytics-internship-at-example-labs1",
        ),
        (
            "/job/detail/data-analyst-job-in-mumbai-at-example-labs2",
            "https://internshala.com/job/detail/data-analyst-job-in-mumbai-at-example-labs2",
        ),
        ("https://jobs.example.org/apply/3", None),
        ("/company/example-labs-1", None),
    ],
)
def test_a_card_links_only_to_an_internshala_job_page(href: str, expected: str | None) -> None:
    assert job_url(LISTING, href) == expected


@pytest.mark.parametrize(
    ("url", "text", "captcha", "kind"),
    [
        (LISTING, "", True, BlockKind.CAPTCHA),
        ("https://internshala.com/login/student", "Login", False, BlockKind.LOGIN),
        (LISTING, "Sorry, you cannot apply to more internships today.", False, BlockKind.LIMIT),
        (LISTING, "You have reached the application limit.", False, BlockKind.LIMIT),
        (LISTING, "Data Analytics internships in Mumbai", False, None),
        ("https://internshala.com/student/dashboard", "Recommended for you", False, None),
    ],
)
def test_classify_block(url: str, text: str, captcha: bool, kind: BlockKind | None) -> None:
    assert classify_block(url, text, captcha_present=captcha) is kind
