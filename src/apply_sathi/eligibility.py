"""Eligibility rules a job states: Claude copies them out, plain code decides.

Every item Claude returns carries the exact quote it came from. Items whose quote is not in
the job description are dropped. Each remaining rule either skips the job or becomes a check
line on the approval card. The bot never converts CGPA to a percentage.
"""

import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from apply_sathi.config import (
    EDUCATION_LEVEL_LABELS,
    SCALE_MAXIMUM,
    EducationLevel,
    Facts,
    ScoreScale,
    format_number,
)
from apply_sathi.filtering import FEE_SKIP_REASON, mentions_negation, split_sentences

logger = logging.getLogger(__name__)

# Levels whose passing year is the "batch" a job asks for.
_BATCH_LEVELS: tuple[EducationLevel, ...] = ("graduation", "post_graduation")

# A shorter quote proves nothing: "fee" or "a" is in almost any job description.
_MIN_QUOTE_WORDS = 2
_MIN_QUOTE_CHARS = 8

FEE_MENTIONED_CHECK = "Fee: job mentions a fee; see the job page"

type _Outcome = tuple[str | None, str | None]  # (skip reason, card check)
_NO_OUTCOME: _Outcome = (None, None)

FEE_REQUEST_DESCRIPTION = (
    "Set only when the job asks the applicant to pay money: a registration, training, "
    "deposit, joining, processing, kit or interview-slot fee, or any other pay-to-apply, "
    "pay-to-interview or pay-to-join demand. Null when the text denies or waives a fee, "
    'such as "no registration fee" or "we do not charge any fee", and null when "pay" '
    "means salary or other compensation."
)


class _Quoted(BaseModel):
    model_config = ConfigDict(frozen=True)

    quote: str = Field(description="The exact words copied from the job description.")


class BatchYear(_Quoted):
    year: int = Field(description="One passing-out year the job accepts, such as 2025.")


class MarksCutoff(_Quoted):
    level: Literal[EducationLevel, "any"] = Field(
        description="Education level the cutoff is for; any when the page does not say."
    )
    value: float = Field(description="The minimum figure exactly as the page states it.")
    scale: ScoreScale = Field(
        description="percent, cgpa_10 (out of 10) or cgpa_4 (out of 4), as the page states it."
    )


class DegreeRule(_Quoted):
    text: str = Field(description="The degree or stream rule in a few plain words.")


class BacklogLimit(_Quoted):
    value: int = Field(description="Most active backlogs allowed; 0 when none are allowed.")


class GapLimit(_Quoted):
    value: float = Field(description="Most years of education gap allowed.")


class Bond(_Quoted):
    months: int | None = Field(description="Bond length in months, or null when not stated.")
    penalty_text: str | None = Field(
        description="What leaving early costs, as stated, or null when not stated."
    )


class FeeRequest(_Quoted):
    """Money the applicant is asked to pay to apply, interview or join."""


class Eligibility(BaseModel):
    """Hard requirements the job page sets for applicants. Empty or null when not stated."""

    model_config = ConfigDict(frozen=True)

    batch_years: list[BatchYear] = Field(description="Passing-out years the job accepts.")
    min_marks: list[MarksCutoff] = Field(description="Minimum marks per education level.")
    degree_rules: list[DegreeRule] = Field(description="Degree or stream requirements.")
    max_active_backlogs: BacklogLimit | None = Field(description="Active backlog limit.")
    max_education_gap_years: GapLimit | None = Field(description="Education gap limit.")
    bond: Bond | None = Field(description="A service bond or agreement the job requires.")
    fee_requested: FeeRequest | None = Field(description=FEE_REQUEST_DESCRIPTION)


NO_ELIGIBILITY_RULES = Eligibility(
    batch_years=[],
    min_marks=[],
    degree_rules=[],
    max_active_backlogs=None,
    max_education_gap_years=None,
    bond=None,
    fee_requested=None,
)


@dataclass(frozen=True, slots=True)
class EligibilityResult:
    skip_reasons: tuple[str, ...]
    checks: tuple[str, ...]


def _flatten(text: str) -> str:
    return " ".join(text.casefold().split())


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _is_quoted(quote: str, flat_description: str) -> bool:
    """A quote of enough words and characters, found as whole words in the flattened text."""
    flat_quote = _flatten(quote)
    if len(flat_quote.split()) < _MIN_QUOTE_WORDS or len(flat_quote) < _MIN_QUOTE_CHARS:
        return False
    return re.search(rf"(?<!\w){re.escape(flat_quote)}(?!\w)", flat_description) is not None


def _kept[T: _Quoted](field: str, items: Sequence[T], flat_description: str) -> list[T]:
    kept = [item for item in items if _is_quoted(item.quote, flat_description)]
    if dropped := len(items) - len(kept):
        logger.debug("eligibility: dropped %d %s item(s) not quoted from the job", dropped, field)
    return kept


def _kept_one[T: _Quoted](field: str, item: T | None, flat_description: str) -> T | None:
    if item is None:
        return None
    return next(iter(_kept(field, [item], flat_description)), None)


def ground(eligibility: Eligibility, description: str) -> Eligibility:
    """Only the items whose quote is in `description`.

    A quote needs at least 2 words and 8 characters and must match whole words, ignoring case
    and runs of whitespace.
    """
    text = _flatten(description)
    return Eligibility(
        batch_years=_kept("batch_years", eligibility.batch_years, text),
        min_marks=_kept("min_marks", eligibility.min_marks, text),
        degree_rules=_kept("degree_rules", eligibility.degree_rules, text),
        max_active_backlogs=_kept_one("max_active_backlogs", eligibility.max_active_backlogs, text),
        max_education_gap_years=_kept_one(
            "max_education_gap_years", eligibility.max_education_gap_years, text
        ),
        bond=_kept_one("bond", eligibility.bond, text),
        fee_requested=_kept_one("fee_requested", eligibility.fee_requested, text),
    )


def format_score(value: float, scale: ScoreScale) -> str:
    """60 on percent reads "60%"; 8 on cgpa_10 reads "8/10 CGPA"."""
    if scale == "percent":
        return f"{format_number(value)}%"
    return f"{format_number(value)}/{format_number(SCALE_MAXIMUM[scale])} CGPA"


def _fee_is_negated(fee: FeeRequest, description: str) -> bool:
    """True when every sentence holding the fee quote is negated, as "No registration fee"."""
    holding = [
        sentence
        for sentence in split_sentences(description)
        if _is_quoted(fee.quote, _flatten(sentence))
    ]
    if not holding:  # the quote spans a sentence break, so only its own words can negate it
        return mentions_negation(fee.quote)
    return all(mentions_negation(sentence) for sentence in holding)


def _plural(value: float, unit: str) -> str:
    return f"{format_number(value)} {unit}{'' if value == 1 else 's'}"


def _batch(batch_years: Sequence[BatchYear], facts: Facts) -> _Outcome:
    if not batch_years:
        return _NO_OUTCOME
    accepted = sorted({item.year for item in batch_years})
    listed = ", ".join(str(year) for year in accepted)
    mine = [
        entry.passing_year
        for level in _BATCH_LEVELS
        if (entry := facts.education_entry(level)) is not None
    ]
    if not mine:
        return None, f"Batch: job asks {listed}; add your graduation to your profile"
    if any(year in accepted for year in mine):
        return _NO_OUTCOME
    yours = ", ".join(str(year) for year in mine)
    return f"batch {listed} only (yours is {yours})", None


def _marks(cutoff: MarksCutoff, facts: Facts) -> _Outcome:
    if not (math.isfinite(cutoff.value) and 0 <= cutoff.value <= SCALE_MAXIMUM[cutoff.scale]):
        return None, "Marks: the job's cutoff is unclear; see the job page"
    asked = format_score(cutoff.value, cutoff.scale)
    if cutoff.level == "any":
        return None, f"Marks: job asks {asked}; check which level it means"
    label = EDUCATION_LEVEL_LABELS[cutoff.level]
    entry = facts.education_entry(cutoff.level)
    if entry is None:
        return None, f"Marks: job asks {asked} in {label}; not in your profile"
    mine = entry.score_on(cutoff.scale)
    if mine is None:
        yours = format_score(entry.score.value, entry.score.scale)
        return None, f"Marks: job asks {asked} in {label}; yours is {yours}"
    if mine < cutoff.value:
        return f"asks {asked} in {label} (you have {format_score(mine, cutoff.scale)})", None
    return _NO_OUTCOME


def _backlogs(limit: BacklogLimit | None, facts: Facts) -> _Outcome:
    if limit is None:
        return _NO_OUTCOME
    if limit.value < 0:
        return None, "Backlogs: the job's limit is unclear; see the job page"
    allowed = f"allows {_plural(limit.value, 'active backlog')}"
    if facts.active_backlogs is None:
        return None, f"Backlogs: job {allowed}; set active_backlogs in your profile"
    if facts.active_backlogs > limit.value:
        return f"{allowed} (you have {facts.active_backlogs})", None
    return _NO_OUTCOME


def _education_gap(limit: GapLimit | None, facts: Facts) -> _Outcome:
    if limit is None:
        return _NO_OUTCOME
    if not (math.isfinite(limit.value) and limit.value >= 0):
        return None, "Education gap: the job's limit is unclear; see the job page"
    allowed = f"allows an education gap of {_plural(limit.value, 'year')}"
    if facts.education_gap_years is None:
        return None, f"Education gap: job {allowed}; set education_gap_years in your profile"
    if facts.education_gap_years > limit.value:
        return f"{allowed} (you have {format_number(facts.education_gap_years)})", None
    return _NO_OUTCOME


def _bond_check(bond: Bond) -> str:
    parts: list[str] = []
    if bond.months is not None and bond.months > 0:
        parts.append(_plural(bond.months, "month"))
    if bond.penalty_text is not None and bond.penalty_text.strip():
        parts.append(_one_line(bond.penalty_text))
    return f"⚠️ Bond: {', '.join(parts) or 'see the job page'}"


def assess_eligibility(
    eligibility: Eligibility, description: str, facts: Facts
) -> EligibilityResult:
    """Skip reasons and card checks for the rules quoted from `description`."""
    stated = ground(eligibility, description)
    outcomes = [
        _batch(stated.batch_years, facts),
        *(_marks(cutoff, facts) for cutoff in stated.min_marks),
        _backlogs(stated.max_active_backlogs, facts),
        _education_gap(stated.max_education_gap_years, facts),
    ]
    skips = [reason for reason, _ in outcomes if reason is not None]
    checks = [line for _, line in outcomes if line is not None]
    checks += [
        f"Degree: {_one_line(rule.text) or _one_line(rule.quote)}" for rule in stated.degree_rules
    ]
    if stated.bond is not None:
        checks.append(_bond_check(stated.bond))
    if stated.fee_requested is not None:
        if _fee_is_negated(stated.fee_requested, description):
            checks.append(FEE_MENTIONED_CHECK)
        else:
            skips.append(FEE_SKIP_REASON)
    return EligibilityResult(skip_reasons=tuple(skips), checks=tuple(checks))
