import pytest

from apply_sathi.config import Filters
from apply_sathi.filtering import (
    apply_filters,
    employment_type,
    is_excluded_company,
    meets_seniority,
    parse_experience_years,
    parse_salary_lpa,
)
from apply_sathi.salary import SalaryRange


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("5-10 Yrs", (5.0, 10.0)),
        ("5\u201310 Yrs", (5.0, 10.0)),
        ("5 Yrs - 10 Yrs", (5.0, 10.0)),
        ("8 to 12 years", (8.0, 12.0)),
        ("7+ Years", (7.0, 7.0)),
        ("Fresher", None),
        ("", None),
    ],
)
def test_parse_experience(text: str, expected: tuple[float, float] | None) -> None:
    assert parse_experience_years(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("12-20 Lacs P.A.", (12.0, 20.0)),
        ("15 Lakhs", (15.0, 15.0)),
        ("1-1.5 Cr", (100.0, 150.0)),
        ("25 Lacs - 40 Lacs", (25.0, 40.0)),
        ("25\u201340 Lacs PA", (25.0, 40.0)),
        ("1 Cr - 1.5 Cr", (100.0, 150.0)),
        ("Not disclosed", None),
    ],
)
def test_parse_salary(text: str, expected: tuple[float, float] | None) -> None:
    assert parse_salary_lpa(text) == expected


@pytest.mark.parametrize(
    ("title", "employment_text", "expected"),
    [
        ("Smart Contract Engineer", "", "full_time"),
        ("Backend Engineer (Contract role)", "", "contract"),
        ("Python Intern", "", "internship"),
        ("Engineer", "Full Time, Temporary/Contractual", "contract"),
        ("Engineer", "Full Time, Permanent", "full_time"),
    ],
)
def test_employment_type(title: str, employment_text: str, expected: str) -> None:
    assert employment_type(title, employment_text) == expected


@pytest.mark.parametrize(
    ("title", "experience", "minimum", "expected"),
    [
        ("Sr. Python Developer", (3.0, 6.0), "senior", True),
        ("Tech Lead", None, "senior", True),
        ("Python Developer", (6.0, 10.0), "senior", True),
        ("Python Developer", (4.0, 8.0), "senior", False),
        ("Junior Developer", (6.0, 9.0), "senior", False),
        ("Python Developer", (2.0, 4.0), "mid", True),
        ("Trainee Engineer", None, "mid", False),
        ("Trainee Engineer", None, "any", True),
    ],
)
def test_meets_seniority(
    title: str, experience: tuple[float, float] | None, minimum: str, expected: bool
) -> None:
    assert meets_seniority(title, experience, minimum, senior_min_years=6) is expected


def test_excluded_company_matches_whole_words() -> None:
    assert is_excluded_company("Zentrix Technologies Pvt. Ltd.", ["Zentrix"])
    assert is_excluded_company("ZENTRIX technologies", ["zentrix technologies"])
    assert not is_excluded_company("Acmeco", ["Acme"])
    assert not is_excluded_company("Acme", ["  "])


def decide(**overrides: str) -> tuple[bool, str]:
    values = {
        "title": "Senior Backend Engineer",
        "company": "Acme Corp",
        "experience_text": "6-10 Yrs",
        "salary_text": "20-30 Lacs P.A.",
        "employment_text": "Full Time, Permanent",
    }
    values.update(overrides)
    filters = Filters(exclude_companies=["Zentrix"], salary_lpa=SalaryRange(min=25, max=50))
    decision = apply_filters(filters=filters, **values)
    return decision.passed, decision.reason


def test_apply_filters_passes_good_job() -> None:
    assert decide() == (True, "")


def test_apply_filters_passes_when_salary_not_disclosed() -> None:
    assert decide(salary_text="Not disclosed") == (True, "")


def test_apply_filters_never_skips_a_salary_above_the_max() -> None:
    assert decide(salary_text="80-120 Lacs P.A.") == (True, "")


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"company": "Zentrix Technologies"}, "excluded company"),
        ({"title": "Junior Engineer"}, "below senior seniority"),
        ({"employment_text": "Contractual"}, "employment type contract"),
        ({"salary_text": "10-18 Lacs P.A."}, "salary below 25 LPA"),
    ],
)
def test_apply_filters_rejects(overrides: dict[str, str], reason: str) -> None:
    assert decide(**overrides) == (False, reason)
