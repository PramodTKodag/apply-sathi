"""Deterministic job filters. No AI; they run before any Claude call."""

import re
from dataclasses import dataclass

from apply_sathi.config import Filters, format_number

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


def parse_salary_lpa(text: str) -> tuple[float, float] | None:
    if match := _SALARY_RANGE.search(text):
        # "1 Cr - 1.5 Cr": a unit written only on the high end applies to the low end too.
        low_unit = match.group("low_unit") or match.group("high_unit")
        low = float(match.group("low")) * _lpa_multiplier(low_unit)
        high = float(match.group("high")) * _lpa_multiplier(match.group("high_unit"))
        return low, high
    if match := _SALARY.search(text):
        value = float(match.group("value")) * _lpa_multiplier(match.group("unit"))
        return value, value
    return None


def employment_type(title: str, employment_text: str) -> str:
    if employment_text.strip():
        if _INTERNSHIP.search(employment_text):
            return "internship"
        if _CONTRACT_FIELD.search(employment_text):
            return "contract"
        return "full_time"
    if _INTERNSHIP.search(title):
        return "internship"
    if _CONTRACT_TITLE.search(title):
        return "contract"
    return "full_time"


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


def apply_filters(
    *,
    title: str,
    company: str,
    experience_text: str,
    salary_text: str,
    employment_text: str,
    filters: Filters,
) -> FilterDecision:
    if is_excluded_company(company, filters.exclude_companies):
        return FilterDecision(False, "excluded company")
    experience = parse_experience_years(experience_text)
    if not meets_seniority(title, experience, filters.min_seniority, filters.senior_min_years):
        return FilterDecision(False, f"below {filters.min_seniority} seniority")
    kind = employment_type(title, employment_text)
    if kind not in filters.employment_types:
        return FilterDecision(False, f"employment type {kind}")
    salary = parse_salary_lpa(salary_text)
    if salary is not None and salary[1] < filters.salary_lpa.min:
        return FilterDecision(False, f"salary below {format_number(filters.salary_lpa.min)} LPA")
    return FilterDecision(True)
