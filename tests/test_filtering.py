import pytest
from pydantic import ValidationError

from apply_sathi.config import Filters
from apply_sathi.filtering import (
    apply_filters,
    asks_for_fee,
    employment_type,
    is_excluded_company,
    meets_seniority,
    mentions_negation,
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
        ("15,000/month", (1.8, 1.8)),
        ("15,000 per month", (1.8, 1.8)),
        ("10,000-15,000/month", (1.2, 1.8)),
        ("70,000-90,000 PA", (0.7, 0.9)),
        ("3,00,000 - 4,50,000 P.A.", (3.0, 4.5)),
        ("15,000", None),
        ("Unpaid", (0.0, 0.0)),
    ],
)
def test_parse_salary(text: str, expected: tuple[float, float] | None) -> None:
    assert parse_salary_lpa(text) == (None if expected is None else pytest.approx(expected))


@pytest.mark.parametrize(
    ("title", "employment_text", "expected"),
    [
        ("Smart Contract Engineer", "", "full_time"),
        ("Backend Engineer (Contract role)", "", "contract"),
        ("Python Intern", "", "internship"),
        ("Engineer", "Full Time, Temporary/Contractual", "contract"),
        ("Engineer", "Full Time, Permanent", "full_time"),
        ("Data Analyst Intern", "Full Time, Permanent", "internship"),
        ("Python / Django Trainee (Intern)", "Full Time, Permanent", "internship"),
        ("Software Development Internship", "Full Time, Permanent", "internship"),
        ("Internal Auditor", "Full Time, Permanent", "full_time"),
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


def decide(
    *, years: float = 8, gap: float = 1, seniority: str = "senior", **overrides: str
) -> tuple[bool, str]:
    values = {
        "title": "Senior Backend Engineer",
        "company": "Acme Corp",
        "experience_text": "6-10 Yrs",
        "salary_text": "20-30 Lacs P.A.",
        "employment_text": "Full Time, Permanent",
        "description": "Build Python APIs for payments.",
    }
    values.update(overrides)
    filters = Filters(
        min_seniority=seniority,
        exclude_companies=["Zentrix"],
        salary_lpa=SalaryRange(min=25, max=50),
        max_experience_gap_years=gap,
    )
    decision = apply_filters(filters=filters, total_experience_years=years, **values)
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


@pytest.mark.parametrize(
    ("years", "gap", "experience", "expected"),
    [
        (5, 1, "6-10 Yrs", (True, "")),
        (5, 1, "7-10 Yrs", (False, "asks 7+ years (you have 5)")),
        (0, 1, "2-5 Yrs", (False, "asks 2+ years (you have 0)")),
        (0, 1, "0-1 Yrs", (True, "")),
        (0, 1, "Fresher", (True, "")),
        (1.5, 1, "3-5 Yrs", (False, "asks 3+ years (you have 1.5)")),
        (5, 0, "5.5-8 Yrs", (False, "asks 5.5+ years (you have 5)")),
        (5, -1, "15-20 Yrs", (True, "")),
    ],
)
def test_experience_gap_filter(
    years: float, gap: float, experience: str, expected: tuple[bool, str]
) -> None:
    assert (
        decide(
            years=years,
            gap=gap,
            seniority="any",
            title="Backend Engineer",
            experience_text=experience,
        )
        == expected
    )


def test_gap_filter_defaults_to_one_year() -> None:
    assert Filters(salary_lpa=SalaryRange(min=25, max=50)).max_experience_gap_years == 1


@pytest.mark.parametrize("gap", [-0.5, -2])
def test_gap_filter_rejects_negatives_other_than_minus_one(gap: float) -> None:
    with pytest.raises(ValidationError, match="use -1 to turn the filter off"):
        Filters(salary_lpa=SalaryRange(min=25, max=50), max_experience_gap_years=gap)


@pytest.mark.parametrize(
    ("years", "title", "expected"),
    [
        (1.5, "Senior Software Engineer", (False, "senior title (you have 1.5 years)")),
        (0, "Tech Lead", (False, "senior title (you have 0 years)")),
        (1, "Tech Lead", (False, "senior title (you have 1 year)")),
        (0, "Engineering Manager", (False, "senior title (you have 0 years)")),
        (0, "Solutions Architect", (False, "senior title (you have 0 years)")),
        (2, "Senior Software Engineer", (True, "")),
        (0, "Software Engineer", (True, "")),
    ],
)
def test_early_career_users_skip_senior_titles(
    years: float, title: str, expected: tuple[bool, str]
) -> None:
    assert decide(years=years, seniority="any", title=title, experience_text="0-2 Yrs") == expected


@pytest.mark.parametrize(
    "description",
    [
        "A registration fee of Rs 499 is payable.",
        "Refundable deposit of Rs 10,000 at joining.",
        "Joining fee: Rs 2000",
        "Interview slot fee of Rs 300",
        "Pay a registration fee of Rs 2000.",
        "Candidates must pay a registration fee of Rs. 500",
        "A refundable security deposit of \u20b95000 is collected at joining",
        "A refundable security deposit of \u20b9 5,000 is required.",
        "Training charges of INR 15000 are payable by the applicant",
        "Training charges of INR.2000 apply.",
        "You will pay a one-time processing fee",
        "Applicants bear the kit charges.",
        "The registration fee is paid before the interview.",
        "You must pay Rs 1500 to apply.",
        "Candidates must pay Rs 500 to apply.",
        "Candidates must pay Rs. 500 to apply.",
        "Pay an amount of 999 to interview with our client.",
        "Pay Rs 999 to interview with our client.",
        "Great team. Pay Rs 300 to join.",
    ],
)
def test_jobs_asking_for_a_fee_are_skipped(description: str) -> None:
    assert asks_for_fee(description)
    assert decide(description=description) == (False, "asks for a fee")


@pytest.mark.parametrize(
    "description",
    [
        "No registration fee is charged.",
        "We never charge any registration fee.",
        "There is no training fee or security deposit.",
        "Hiring without any joining fee.",
        "Zero registration charges.",
        "We don't charge any registration fee.",
        "We don\u2019t charge any registration fee.",
        "Company doesn't require any registration fee.",
        "We won't ask for a security deposit.",
        "Registration fee isn't charged.",
        "Registration fee is not required.",
        "Registration fee waived.",
        "Registration fee is waived for all candidates.",
        "Training is free of cost; no joining charges.",
        "Hiring: pay up to Rs 20 LPA, apply to join our team.",
        "Competitive pay and bonus amount for those who want to join us.",
        "Experience processing payment transactions.",
        "Build security payment flows.",
        "Build payment processing systems.",
        "Experience with processing payments at scale.",
        "Competitive pay and a chance to join our team.",
        "Competitive pay. Apply to join our team.",
        "Training deposit reconciliation for finance ops.",
        "compute payment processing fees for merchants",
        "Own the security deposit reconciliation module",
        "Experience with registration fees and invoicing",
        "Integrate card processing charges into the billing engine",
        "Model processing fees for prepayment and payout flows.",
        "Joining bonus for early joiners.",
        "",
    ],
)
def test_ordinary_descriptions_are_not_fee_requests(description: str) -> None:
    assert not asks_for_fee(description)
    assert decide(description=description) == (True, "")


@pytest.mark.parametrize(
    "description",
    [
        "Security deposit required.",
        "Training charges apply for the first month.",
        "Training charges apply after selection.",
        "A refundable security deposit of 5000 is required.",
        "Kit charges are deducted from the first salary.",
    ],
)
def test_a_fee_without_an_applicant_pays_signal_falls_through_to_claude(description: str) -> None:
    # No amount and no payer word: Claude's grounded fee_requested check decides instead.
    assert not asks_for_fee(description)
    assert decide(description=description) == (True, "")


def test_a_negation_in_an_earlier_sentence_does_not_excuse_a_fee() -> None:
    assert asks_for_fee("No experience needed. Registration fee of Rs 500 applies.")


def test_the_applicant_pays_signal_must_be_in_the_fee_sentence() -> None:
    assert not asks_for_fee("Security deposit required. Your role pays Rs 20 LPA.")


def test_a_negation_anywhere_in_the_sentence_suppresses_the_match() -> None:
    # Documented fail-open: Claude's fee_requested check is the backstop for this wording.
    assert not asks_for_fee("No experience needed, pay Rs 500 to apply.")


def test_an_excluded_company_is_reported_before_a_fee() -> None:
    assert decide(company="Zentrix Labs", description="Registration fee of Rs 500.") == (
        False,
        "excluded company",
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("No registration fee is charged", True),
        ("We don't charge any fee", True),
        ("Free of cost", True),
        ("Pay a registration fee of Rs 2000", False),
        ("", False),
    ],
)
def test_mentions_negation(text: str, expected: bool) -> None:
    assert mentions_negation(text) is expected


def internship_decision(
    salary_text: str,
    *,
    title: str = "Data Analyst Intern",
    stipend_floor: int | None = 10000,
) -> tuple[bool, str]:
    filters = Filters(
        min_seniority="any",
        employment_types=["full_time", "internship"],
        salary_lpa=SalaryRange(min=1.8, max=6),
        internship_stipend_min_per_month=stipend_floor,
    )
    decision = apply_filters(
        title=title,
        company="Acme Corp",
        experience_text="",
        salary_text=salary_text,
        employment_text="Full Time, Permanent",
        description="Analyse sales data in Excel and SQL.",
        total_experience_years=0,
        filters=filters,
    )
    return decision.passed, decision.reason


@pytest.mark.parametrize(
    ("salary_text", "expected"),
    [
        ("12,000/month", (True, "")),
        ("10,000/month", (True, "")),
        ("6,000/month", (False, "stipend below ₹10,000/month")),
        ("Unpaid", (False, "stipend below ₹10,000/month")),
        ("Not disclosed", (True, "")),
    ],
)
def test_internship_uses_the_stipend_floor(salary_text: str, expected: tuple[bool, str]) -> None:
    assert internship_decision(salary_text) == expected


def test_internship_falls_back_to_the_salary_floor_without_a_stipend_floor() -> None:
    assert internship_decision("12,000/month", stipend_floor=None) == (
        False,
        "salary below 1.8 LPA",
    )


def test_stipend_floor_does_not_apply_to_full_time_jobs() -> None:
    assert internship_decision("1-1.5 Lacs P.A.", title="Data Analyst") == (
        False,
        "salary below 1.8 LPA",
    )


@pytest.mark.parametrize(
    ("salary_text", "expected"),
    [
        ("Unpaid", (True, "")),
        ("6,000/month", (True, "")),
        ("Not disclosed", (True, "")),
    ],
)
def test_a_zero_stipend_floor_includes_unpaid_internships(
    salary_text: str, expected: tuple[bool, str]
) -> None:
    assert internship_decision(salary_text, stipend_floor=0) == expected


def test_a_zero_stipend_floor_still_holds_full_time_jobs_to_the_salary_floor() -> None:
    assert internship_decision("1-1.5 Lacs P.A.", title="Data Analyst", stipend_floor=0) == (
        False,
        "salary below 1.8 LPA",
    )


def test_stipend_floor_cannot_be_negative() -> None:
    with pytest.raises(ValidationError):
        Filters(salary_lpa=SalaryRange(min=1.8, max=6), internship_stipend_min_per_month=-5000)
