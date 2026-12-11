"""Deterministic job filters. No AI; they run before any Claude call."""

import re
from dataclasses import dataclass

from apply_sathi.config import (
    EXPERIENCE_GAP_DISABLED,
    Filters,
    format_count,
    format_number,
)

_NUMBER = r"(\d+(?:\.\d+)?)"
# Hyphen, en dash (U+2013), em dash (U+2014), or the word "to".
_RANGE_SEPARATOR = r"(?:-|\u2013|\u2014|to)"
_YEARS_UNIT = r"(?:yrs?|years?)"
_LPA_UNIT = r"(?:lacs?|lakhs?|lpa|cr|crores?)"
_EXPERIENCE_RANGE = re.compile(
    rf"{_NUMBER}\s*(?:{_YEARS_UNIT})?\s*{_RANGE_SEPARATOR}\s*{_NUMBER}\s*{_YEARS_UNIT}", re.I
)
_EXPERIENCE_MIN = re.compile(rf"{_NUMBER}\s*\+?\s*{_YEARS_UNIT}", re.I)
_SALARY_RANGE = re.compile(
    rf"(?P<low>\d+(?:\.\d+)?)\s*(?P<low_unit>{_LPA_UNIT})?\s*{_RANGE_SEPARATOR}\s*"
    rf"(?P<high>\d+(?:\.\d+)?)\s*(?P<high_unit>{_LPA_UNIT})\b",
    re.I,
)
_SALARY = re.compile(rf"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>{_LPA_UNIT})\b", re.I)
# Whole rupees, with Western or Indian digit grouping: "15,000", "3,00,000".
_RUPEES = r"\d[\d,]*"
_PER_MONTH = r"(?:/\s*month|per\s+month|a\s+month)"
_PER_YEAR = r"(?:p\.?\s?a\.?|per\s+annum|a\s+year|/\s*year)(?![a-z])"
_RUPEE_SALARY = re.compile(
    rf"(?P<low>{_RUPEES})\s*(?:{_RANGE_SEPARATOR}\s*(?P<high>{_RUPEES})\s*)?"
    rf"(?:(?P<month>{_PER_MONTH})|{_PER_YEAR})",
    re.I,
)
# Internshala shows "Unpaid" where a stipend would be: pay of zero, so only a stipend floor of 0
# keeps it.
_UNPAID = re.compile(r"\bunpaid\b", re.I)
_RUPEES_PER_LAKH = 100_000
_MONTHS_PER_YEAR = 12
_SENIOR_TITLE = re.compile(
    r"\b(?:senior|sr|lead|principal|staff|architect|head|manager|director|vp)\b", re.I
)
_JUNIOR_TITLE = re.compile(r"\b(?:junior|jr|intern|internship|trainee|fresher|graduate)\b", re.I)
_INTERNSHIP = re.compile(r"\bintern(?:ship)?\b", re.I)
_CONTRACT_FIELD = re.compile(r"\b(?:contract(?:ual)?|temporary|freelance|c2h)\b", re.I)
_CONTRACT_TITLE = re.compile(
    r"\b(?:contractual|freelance|c2h)\b|\bcontract\s+(?:role|position|basis|job)\b", re.I
)
_CRORE_UNITS = ("cr", "crore", "crores")
# Under this many years, titles such as Senior, Lead or Manager are skipped whatever the range.
EARLY_CAREER_YEARS = 2
FEE_SKIP_REASON = "asks for a fee"
# A sentence ends at ., ! or ? before whitespace (but not the dot of "Rs."), or at a line break.
_SENTENCE_END = re.compile(r"(?<!\brs)[.!?]+(?=\s|$)|\n", re.I)
# An explicit fee demand: a fee word with fee/charge, a deposit, or "pay <money> ... to apply".
# The money word must follow "pay" directly, allowing one "a", "an" or "the" between.
_FEE_REQUEST = re.compile(
    r"\b(?:registration|training|joining|processing|kit|interview\s+slot)\s+(?:fees?|charges?)\b"
    r"|\b(?:security|refundable)\s+deposit\b"
    r"|\bpay(?:ing)?\s+(?:(?:an?|the)\s+)?"
    r"(?:(?<![a-z])(?:rs\.?|inr)(?![a-z])|₹|\bfee\b|\bamount\b|\bmoney\b)"
    r".{0,60}?\bto\s+(?:apply|interview|join)\b",
    re.I,
)
# Shows the applicant pays: an amount in rupees ("Rs. 5000", "₹5,000", "INR 2000"), or a
# payer or payment word. Without one, a fee phrase may be the job's domain, as in
# "payment processing fees for merchants", so Claude's fee_requested check decides instead.
_APPLICANT_PAYS = re.compile(
    r"(?:(?<![a-z])(?:rs|inr)|₹)\.?\s?\d"
    r"|\b(?:candidates?|applicants?|you|your|pay|payable|paid|collected)\b",
    re.I,
)
# "free" also covers "free of cost"; the second branch matches n't contractions (straight or curly).
_NEGATION = re.compile(
    r"\b(?:no|not|never|without|zero|nil|waived|free)\b|\b\w+n['\u2019]t\b", re.I
)


def split_sentences(text: str) -> list[str]:
    """Sentences of `text`, split at ., ! or ? before whitespace and at line breaks."""
    return _SENTENCE_END.split(text)


def mentions_negation(text: str) -> bool:
    """True when the text says no, not, never, without, free of cost or an n't contraction."""
    return _NEGATION.search(text) is not None


@dataclass(frozen=True, slots=True)
class FilterDecision:
    passed: bool
    reason: str = ""


def parse_experience_years(text: str) -> tuple[float, float] | None:
    if match := _EXPERIENCE_RANGE.search(text):
        return float(match.group(1)), float(match.group(2))
    if match := _EXPERIENCE_MIN.search(text):
        value = float(match.group(1))
        return value, value
    return None


def _lpa_multiplier(unit: str) -> float:
    return 100.0 if unit.lower() in _CRORE_UNITS else 1.0


def monthly_rupees_to_lpa(rupees: float) -> float:
    return rupees * _MONTHS_PER_YEAR / _RUPEES_PER_LAKH


def _rupees_to_lpa(digits: str, *, per_month: bool) -> float:
    rupees = float(digits.replace(",", ""))
    return monthly_rupees_to_lpa(rupees) if per_month else rupees / _RUPEES_PER_LAKH


def parse_salary_lpa(text: str) -> tuple[float, float] | None:
    """The salary range in LPA, from lakh/crore text or rupees per month or per year."""
    if _UNPAID.search(text):
        return 0.0, 0.0
    if match := _SALARY_RANGE.search(text):
        # "1 Cr - 1.5 Cr": a unit written only on the high end applies to the low end too.
        low_unit = match.group("low_unit") or match.group("high_unit")
        low = float(match.group("low")) * _lpa_multiplier(low_unit)
        high = float(match.group("high")) * _lpa_multiplier(match.group("high_unit"))
        return low, high
    if match := _SALARY.search(text):
        value = float(match.group("value")) * _lpa_multiplier(match.group("unit"))
        return value, value
    if match := _RUPEE_SALARY.search(text):
        per_month = match.group("month") is not None
        low = _rupees_to_lpa(match.group("low"), per_month=per_month)
        high = _rupees_to_lpa(match.group("high") or match.group("low"), per_month=per_month)
        return low, high
    return None


def employment_type(title: str, employment_text: str) -> str:
    # Naukri marks many internships "Full Time" (the hours), so an Intern title wins.
    if _INTERNSHIP.search(title) or _INTERNSHIP.search(employment_text):
        return "internship"
    if employment_text.strip():
        return "contract" if _CONTRACT_FIELD.search(employment_text) else "full_time"
    return "contract" if _CONTRACT_TITLE.search(title) else "full_time"


def meets_seniority(
    title: str,
    experience: tuple[float, float] | None,
    minimum: str,
    senior_min_years: float,
) -> bool:
    if minimum == "any":
        return True
    if _JUNIOR_TITLE.search(title):
        return False
    if minimum == "mid" or _SENIOR_TITLE.search(title):
        return True
    return experience is not None and experience[0] >= senior_min_years


def _normalise_company(name: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", name.casefold()).split())


def is_excluded_company(company: str, excluded: list[str]) -> bool:
    padded = f" {_normalise_company(company)} "
    return any(
        f" {normalised} " in padded
        for normalised in (_normalise_company(name) for name in excluded)
        if normalised
    )


def asks_for_fee(text: str) -> bool:
    """True when a sentence demands a fee, shows the applicant pays, and has no negation word.

    A negation anywhere in the sentence, before or after the demand, suppresses the match, so
    "No experience needed, pay Rs 500 to apply." is not caught here. That, and a fee phrase
    with no amount or payer word, is a deliberate fail-open: Claude's fee_requested check is
    the backstop.
    """
    return any(
        _FEE_REQUEST.search(sentence)
        and _APPLICANT_PAYS.search(sentence)
        and not mentions_negation(sentence)
        for sentence in split_sentences(text)
    )


def apply_filters(
    *,
    title: str,
    company: str,
    experience_text: str,
    salary_text: str,
    employment_text: str,
    description: str,
    total_experience_years: float,
    filters: Filters,
) -> FilterDecision:
    if is_excluded_company(company, filters.exclude_companies):
        return FilterDecision(False, "excluded company")
    if asks_for_fee(description):
        return FilterDecision(False, FEE_SKIP_REASON)
    experience = parse_experience_years(experience_text)
    if not meets_seniority(title, experience, filters.min_seniority, filters.senior_min_years):
        return FilterDecision(False, f"below {filters.min_seniority} seniority")
    years = format_number(total_experience_years)
    if total_experience_years < EARLY_CAREER_YEARS and _SENIOR_TITLE.search(title):
        return FilterDecision(
            False, f"senior title (you have {format_count(total_experience_years, 'year')})"
        )
    gap = filters.max_experience_gap_years
    if (
        gap != EXPERIENCE_GAP_DISABLED
        and experience is not None
        and experience[0] > total_experience_years + gap
    ):
        return FilterDecision(
            False, f"asks {format_number(experience[0])}+ years (you have {years})"
        )
    kind = employment_type(title, employment_text)
    if kind not in filters.employment_types:
        return FilterDecision(False, f"employment type {kind}")
    salary = parse_salary_lpa(salary_text)
    if salary is None:
        return FilterDecision(True)
    stipend_floor = filters.internship_stipend_min_per_month
    if kind == "internship" and stipend_floor is not None:
        if salary[1] < monthly_rupees_to_lpa(stipend_floor):
            return FilterDecision(False, f"stipend below \u20b9{stipend_floor:,}/month")
    elif salary[1] < filters.salary_lpa.min:
        return FilterDecision(False, f"salary below {format_number(filters.salary_lpa.min)} LPA")
    return FilterDecision(True)
