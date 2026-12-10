import pytest

from apply_sathi.portals.base import BlockKind
from apply_sathi.portals.naukri import (
    CARD,
    CHALLENGE_TEXT_EXCLUDE,
    JOB_DESCRIPTION,
    NaukriPortal,
    classify_block,
    employment_text_from,
    is_naukri_url,
    job_id_from_url,
    paged_url,
    with_salary_bands,
)
from apply_sathi.salary import SalaryRange

JOB_URL = (
    "https://www.naukri.com/job-listings-senior-backend-engineer-acme-hyderabad-5-to-10-years-"
    "081225000101"
)


def test_job_id_from_url() -> None:
    assert job_id_from_url(JOB_URL) == "081225000101"
    assert job_id_from_url(JOB_URL + "?src=jobsearchDesk") == "081225000101"
    assert job_id_from_url("https://evil.example.com/job-listings-x-081225000101") is None
    assert job_id_from_url("https://www.naukri.com/python-jobs") is None


@pytest.mark.parametrize(
    "url",
    [
        "https://www.naukri.com/x",
        "HTTPS://WWW.NAUKRI.COM/x",
        "https://www.naukri.com:443/x",
        "https://naukri.com/x",
    ],
)
def test_is_naukri_url_accepts_naukri_hosts(url: str) -> None:
    assert is_naukri_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.com\\@www.naukri.com/",
        "https://evil.com\\@naukri.com/x",
        "https://user@www.naukri.com/",
        "https://www.naukri.com:8443/",
        "https://www.naukri.com:bad/",
        "https://[::1/",
        "http://www.naukri.com/",
        "javascript:alert(1)",
        "https://www.naukri.com/a b",
        "https://www.naukri.com/\t",
        "https://naukri.com.evil.com/",
        "https://www.naukri.com./",
    ],
)
def test_is_naukri_url_rejects_lookalikes_and_parser_tricks(url: str) -> None:
    assert not is_naukri_url(url)


def test_challenge_text_exclude_covers_third_party_job_text() -> None:
    assert JOB_DESCRIPTION in CHALLENGE_TEXT_EXCLUDE
    assert CARD in CHALLENGE_TEXT_EXCLUDE


@pytest.mark.parametrize(
    ("page", "expected"),
    [
        (1, "https://www.naukri.com/python-jobs-in-hyderabad?experience=8"),
        (2, "https://www.naukri.com/python-jobs-in-hyderabad-2?experience=8"),
        (3, "https://www.naukri.com/python-jobs-in-hyderabad-3?experience=8"),
    ],
)
def test_paged_url_keeps_query(page: int, expected: str) -> None:
    assert (
        paged_url("https://www.naukri.com/python-jobs-in-hyderabad?experience=8", page) == expected
    )


def test_employment_text_from_details() -> None:
    text = "Role: Backend Developer\nEmployment Type: Full Time, Permanent\nRole Category: X"
    assert employment_text_from(text) == "Full Time, Permanent"
    assert employment_text_from("no details here") == ""


@pytest.mark.parametrize(
    ("url", "text", "captcha", "otp", "expected"),
    [
        ("https://www.naukri.com/job-listings-x-1", "Build OTP login flows", False, False, None),
        ("https://www.naukri.com/job-listings-x-1", "", True, False, BlockKind.CAPTCHA),
        (
            "https://www.naukri.com/x",
            "Please verify you are human",
            False,
            False,
            BlockKind.CAPTCHA,
        ),
        ("https://www.naukri.com/x", "Enter the code", False, True, BlockKind.OTP),
        ("https://www.naukri.com/nlogin/login", "Login", False, False, BlockKind.LOGIN),
        ("https://www.naukri.com/python-captcha-solver-jobs", "", False, False, None),
        ("https://www.naukri.com/login-developer-jobs", "", False, False, None),
        ("https://www.naukri.com/captcha", "", False, False, BlockKind.CAPTCHA),
        ("https://www.naukri.com/x", "We noticed unusual activity", False, False, BlockKind.VERIFY),
        (
            "https://www.naukri.com/x",
            "You have reached the daily limit",
            False,
            False,
            BlockKind.LIMIT,
        ),
    ],
)
def test_classify_block(
    url: str, text: str, captcha: bool, otp: bool, expected: BlockKind | None
) -> None:
    assert classify_block(url, text, captcha_present=captcha, otp_input_present=otp) is expected


# ---- salary bands ------------------------------------------------------------------------

SEARCH_URL = "https://www.naukri.com/python-jobs-in-hyderabad"


@pytest.mark.parametrize(
    ("low", "high", "bands"),
    [
        (15, 50, ["15to25", "25to50"]),
        (25, 50, ["25to50"]),
        (10, 15, ["10to15"]),
        (14, 16, ["10to15", "15to25"]),
        (
            0.5,
            200,
            [
                "0to3",
                "3to6",
                "6to10",
                "10to15",
                "15to25",
                "25to50",
                "50to75",
                "75to100",
                "100to500",
            ],
        ),
    ],
)
def test_with_salary_bands_adds_every_overlapping_band(
    low: float, high: float, bands: list[str]
) -> None:
    url = with_salary_bands(SEARCH_URL, SalaryRange(min=low, max=high))
    assert url == SEARCH_URL + "?" + "&".join(f"ctcFilter={band}" for band in bands)


def test_with_salary_bands_keeps_the_other_query_parameters_untouched() -> None:
    url = "https://www.naukri.com/python-jobs?k=python%20dev&l=a&l=b&experience=8#top"
    banded = with_salary_bands(url, SalaryRange(min=15, max=50))
    assert banded == (
        "https://www.naukri.com/python-jobs?k=python%20dev&l=a&l=b&experience=8"
        "&ctcFilter=15to25&ctcFilter=25to50#top"
    )


def test_paging_keeps_the_salary_bands() -> None:
    banded = with_salary_bands(SEARCH_URL, SalaryRange(min=15, max=50))
    assert paged_url(banded, 2) == (
        "https://www.naukri.com/python-jobs-in-hyderabad-2?ctcFilter=15to25&ctcFilter=25to50"
    )


def test_portal_search_url_adds_the_bands() -> None:
    salary = SalaryRange(min=25, max=50)
    assert NaukriPortal().search_url(SEARCH_URL, salary) == SEARCH_URL + "?ctcFilter=25to50"


def test_search_url_problems_report_any_case_ctc_filter_with_its_index() -> None:
    urls = [
        SEARCH_URL,
        SEARCH_URL + "?ctcFilter=15to25",
        SEARCH_URL + "?k=python",
        SEARCH_URL + "?k=python&CtCfIlTeR=3to6",
    ]
    assert NaukriPortal().search_url_problems(urls) == [
        "search.yaml: remove ctcFilter from portals.naukri.search_urls[1]; "
        "the salary range comes from filters.salary_lpa",
        "search.yaml: remove ctcFilter from portals.naukri.search_urls[3]; "
        "the salary range comes from filters.salary_lpa",
    ]


def test_search_url_problems_are_empty_for_clean_urls() -> None:
    assert NaukriPortal().search_url_problems([SEARCH_URL, SEARCH_URL + "?k=python"]) == []
