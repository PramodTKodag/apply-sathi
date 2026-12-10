import logging

import pytest

from apply_sathi.config import EducationEntry, EducationScore, Facts, ScoreScale
from apply_sathi.eligibility import (
    FEE_MENTIONED_CHECK,
    NO_ELIGIBILITY_RULES,
    BacklogLimit,
    BatchYear,
    Bond,
    DegreeRule,
    Eligibility,
    EligibilityResult,
    FeeRequest,
    GapLimit,
    MarksCutoff,
    assess_eligibility,
    format_score,
    ground,
)
from apply_sathi.filtering import FEE_SKIP_REASON, asks_for_fee

GRADUATION = EducationEntry(
    level="graduation",
    degree="B.Tech",
    stream="Computer Science",
    passing_year=2026,
    score=EducationScore(value=8.25, scale="cgpa_10"),
    percentage=77.5,
)
POST_GRADUATION = EducationEntry(
    level="post_graduation",
    degree="M.Tech",
    stream="Computer Science",
    passing_year=2028,
    score=EducationScore(value=8.0, scale="cgpa_10"),
)
CLASS_12 = EducationEntry(
    level="class_12", passing_year=2022, score=EducationScore(value=88.4, scale="percent")
)
NOTHING = EligibilityResult(skip_reasons=(), checks=())


def fresher_facts(**overrides: object) -> Facts:
    values: dict[str, object] = {
        "work_status": "fresher",
        "total_experience_years": 0,
        "current_ctc_lpa": 0,
        "notice_period_days": 0,
        "current_location": "Chennai",
        "active_backlogs": 0,
        "education_gap_years": 0,
        "education": [GRADUATION, CLASS_12],
    }
    values.update(overrides)
    return Facts.model_validate(values)


def rules(**overrides: object) -> Eligibility:
    return NO_ELIGIBILITY_RULES.model_copy(update=overrides)


def assess(description: str, facts: Facts | None = None, **overrides: object) -> EligibilityResult:
    return assess_eligibility(rules(**overrides), description, facts or fresher_facts())


def skip(reason: str) -> EligibilityResult:
    return EligibilityResult(skip_reasons=(reason,), checks=())


def check(line: str) -> EligibilityResult:
    return EligibilityResult(skip_reasons=(), checks=(line,))


def test_no_stated_rules_give_no_skips_and_no_checks() -> None:
    assert assess("Build Python APIs.") == NOTHING


def test_grounding_ignores_case_and_runs_of_whitespace() -> None:
    item = BatchYear(quote="open to the 2025 and 2026 batch", year=2026)
    grounded = ground(rules(batch_years=[item]), "Open to the 2025\n  and 2026 BATCH only.")
    assert grounded.batch_years == [item]


def test_grounding_drops_items_whose_quote_is_not_in_the_description(
    caplog: pytest.LogCaptureFixture,
) -> None:
    kept = DegreeRule(quote="B.Tech in CSE or IT", text="B.Tech in CSE or IT")
    invented = DegreeRule(quote="MCA also accepted", text="MCA accepted")
    eligibility = rules(degree_rules=[kept, invented], fee_requested=FeeRequest(quote="pay Rs 500"))
    with caplog.at_level(logging.DEBUG, logger="apply_sathi.eligibility"):
        grounded = ground(eligibility, "Only B.Tech in CSE or IT.")
    assert grounded.degree_rules == [kept]
    assert grounded.fee_requested is None
    assert "dropped 1 degree_rules item(s)" in caplog.text
    assert "dropped 1 fee_requested item(s)" in caplog.text
    assert "MCA" not in caplog.text


@pytest.mark.parametrize("quote", ["a", "fee", "registration", "no fee", "   ", ""])
def test_a_quote_too_short_to_prove_anything_is_dropped(quote: str) -> None:
    description = "A registration fee applies. No fee otherwise."
    assert assess(description, fee_requested=FeeRequest(quote=quote)) == NOTHING


@pytest.mark.parametrize(
    ("description", "grounded"),
    [
        ("Pay the registration fee today.", True),
        ("Pay the REGISTRATION   FEE.", True),
        ("Pay the preregistration fees today.", False),
        ("Pay the registration feed today.", False),
        ("Pay the registration-fee today.", False),
    ],
)
def test_a_quote_grounds_only_as_whole_words(description: str, grounded: bool) -> None:
    item = DegreeRule(quote="registration fee", text="registration fee")
    assert (ground(rules(degree_rules=[item]), description).degree_rules == [item]) is grounded


def test_a_blank_quote_is_never_grounded() -> None:
    assert assess("Build Python APIs.", fee_requested=FeeRequest(quote="   ")) == NOTHING


@pytest.mark.parametrize(
    ("years", "education", "expected"),
    [
        ([2025, 2026], [GRADUATION], NOTHING),
        ([2024, 2025], [GRADUATION], skip("batch 2024, 2025 only (yours is 2026)")),
        ([2028], [GRADUATION, POST_GRADUATION], NOTHING),
        ([2025], [CLASS_12], check("Batch: job asks 2025; add your graduation to your profile")),
        ([2025], [], check("Batch: job asks 2025; add your graduation to your profile")),
    ],
)
def test_batch_years(
    years: list[int], education: list[EducationEntry], expected: EligibilityResult
) -> None:
    batch = [BatchYear(quote="Eligible batches", year=year) for year in years]
    facts = fresher_facts(education=education)
    assert assess("Eligible batches as listed.", facts, batch_years=batch) == expected


@pytest.mark.parametrize(
    ("level", "value", "scale", "expected"),
    [
        (
            "graduation",
            8.5,
            "cgpa_10",
            skip("asks 8.5/10 CGPA in graduation (you have 8.25/10 CGPA)"),
        ),
        ("graduation", 8.25, "cgpa_10", NOTHING),
        ("graduation", 75, "percent", NOTHING),
        ("graduation", 80, "percent", skip("asks 80% in graduation (you have 77.5%)")),
        (
            "graduation",
            3,
            "cgpa_4",
            check("Marks: job asks 3/4 CGPA in graduation; yours is 8.25/10 CGPA"),
        ),
        ("class_12", 90, "percent", skip("asks 90% in class 12 (you have 88.4%)")),
        ("class_12", 8, "cgpa_10", check("Marks: job asks 8/10 CGPA in class 12; yours is 88.4%")),
        ("class_10", 60, "percent", check("Marks: job asks 60% in class 10; not in your profile")),
        ("any", 60, "percent", check("Marks: job asks 60%; check which level it means")),
        (
            "graduation",
            12,
            "cgpa_10",
            check("Marks: the job's cutoff is unclear; see the job page"),
        ),
        (
            "graduation",
            -5,
            "percent",
            check("Marks: the job's cutoff is unclear; see the job page"),
        ),
    ],
)
def test_marks_cutoffs(level: str, value: float, scale: str, expected: EligibilityResult) -> None:
    cutoff = MarksCutoff(quote="minimum marks", level=level, value=value, scale=scale)
    assert assess("Minimum marks apply as stated.", min_marks=[cutoff]) == expected


def test_a_percent_cutoff_against_a_cgpa_without_a_stored_percentage_is_a_check() -> None:
    facts = fresher_facts(education=[GRADUATION.model_copy(update={"percentage": None})])
    cutoff = MarksCutoff(quote="minimum marks", level="graduation", value=60, scale="percent")
    assert assess("Minimum marks apply.", facts, min_marks=[cutoff]) == check(
        "Marks: job asks 60% in graduation; yours is 8.25/10 CGPA"
    )


def test_a_cutoff_that_is_not_a_number_is_a_check() -> None:
    cutoff = MarksCutoff(
        quote="minimum marks", level="graduation", value=float("nan"), scale="percent"
    )
    assert assess("Minimum marks apply.", min_marks=[cutoff]) == check(
        "Marks: the job's cutoff is unclear; see the job page"
    )


@pytest.mark.parametrize(
    ("limit", "mine", "expected"),
    [
        (0, 0, NOTHING),
        (0, 1, skip("allows 0 active backlogs (you have 1)")),
        (1, 1, NOTHING),
        (2, 3, skip("allows 2 active backlogs (you have 3)")),
        (
            2,
            None,
            check("Backlogs: job allows 2 active backlogs; set active_backlogs in your profile"),
        ),
        (-1, 0, check("Backlogs: the job's limit is unclear; see the job page")),
    ],
)
def test_backlog_limit(limit: int, mine: int | None, expected: EligibilityResult) -> None:
    facts = fresher_facts(active_backlogs=mine)
    limit_rule = BacklogLimit(quote="active backlogs", value=limit)
    assert (
        assess("Active backlogs as per policy.", facts, max_active_backlogs=limit_rule) == expected
    )


@pytest.mark.parametrize(
    ("limit", "mine", "expected"),
    [
        (1, 0, NOTHING),
        (1, 2, skip("allows an education gap of 1 year (you have 2)")),
        (1.5, 1.5, NOTHING),
        (
            2,
            None,
            check(
                "Education gap: job allows an education gap of 2 years; "
                "set education_gap_years in your profile"
            ),
        ),
        (-1, 0, check("Education gap: the job's limit is unclear; see the job page")),
    ],
)
def test_education_gap_limit(limit: float, mine: float | None, expected: EligibilityResult) -> None:
    facts = fresher_facts(education_gap_years=mine)
    gap_rule = GapLimit(quote="education gap", value=limit)
    assert (
        assess("Any education gap must be explained.", facts, max_education_gap_years=gap_rule)
        == expected
    )


def test_degree_rules_are_checks_never_skips() -> None:
    rule = DegreeRule(quote="B.Tech in CSE or IT only", text="B.Tech in  CSE or IT only")
    assert assess("B.Tech in CSE or IT only.", degree_rules=[rule]) == check(
        "Degree: B.Tech in CSE or IT only"
    )


@pytest.mark.parametrize(
    ("months", "penalty", "line"),
    [
        (24, "Rs 2 lakh if you leave early", "⚠️ Bond: 24 months, Rs 2 lakh if you leave early"),
        (24, None, "⚠️ Bond: 24 months"),
        (1, None, "⚠️ Bond: 1 month"),
        (None, "Rs 2 lakh", "⚠️ Bond: Rs 2 lakh"),
        (None, None, "⚠️ Bond: see the job page"),
    ],
)
def test_a_bond_is_a_check(months: int | None, penalty: str | None, line: str) -> None:
    bond = Bond(quote="service bond", months=months, penalty_text=penalty)
    assert assess("A service bond applies.", bond=bond) == check(line)


def test_a_fee_request_skips_the_job() -> None:
    fee = FeeRequest(quote="must deposit Rs 5000")
    assert assess("Candidates must deposit Rs 5000 before onboarding.", fee_requested=fee) == skip(
        "asks for a fee"
    )


@pytest.mark.parametrize(
    "sentence",
    [
        "Security deposit required.",
        "Training charges apply for the first month.",
        "Kit charges are deducted from the first salary.",
    ],
)
def test_claude_still_skips_a_fee_the_filter_lets_through(sentence: str) -> None:
    assert not asks_for_fee(sentence)
    description = f"Build Python APIs. {sentence}"
    fee = FeeRequest(quote=sentence.rstrip("."))
    assert assess(description, fee_requested=fee) == skip(FEE_SKIP_REASON)


def test_a_negated_fee_quote_is_a_check_not_a_skip() -> None:
    fee = FeeRequest(quote="No registration fee is charged")
    assert assess("No registration fee is charged to candidates.", fee_requested=fee) == check(
        "Fee: job mentions a fee; see the job page"
    )


def test_a_fee_quote_in_a_negated_sentence_is_a_check_not_a_skip() -> None:
    fee = FeeRequest(quote="registration fee")
    assert assess("No registration fee is charged.", fee_requested=fee) == check(
        FEE_MENTIONED_CHECK
    )


@pytest.mark.parametrize(
    "description",
    [
        "Pay a registration fee of Rs 2000.",
        "No experience needed. Pay a registration fee of Rs 2000.",
        "No registration fee for walk-ins.\nPay a registration fee of Rs 2000 online.",
    ],
)
def test_a_fee_quote_in_a_sentence_without_negation_still_skips(description: str) -> None:
    fee = FeeRequest(quote="registration fee")
    assert assess(description, fee_requested=fee) == skip(FEE_SKIP_REASON)


def test_a_fee_demand_quote_still_skips() -> None:
    fee = FeeRequest(quote="Pay a registration fee of Rs 2000")
    assert assess("Pay a registration fee of Rs 2000 to apply.", fee_requested=fee) == skip(
        FEE_SKIP_REASON
    )


def test_every_rule_is_reported_together_in_a_fixed_order() -> None:
    description = (
        "Eligible batches: 2024, 2025. Minimum 9/10 CGPA in graduation. B.Tech only. "
        "A service bond applies. Candidates must deposit Rs 5000."
    )
    result = assess(
        description,
        batch_years=[
            BatchYear(quote="Eligible batches: 2024, 2025", year=2024),
            BatchYear(quote="Eligible batches: 2024, 2025", year=2025),
        ],
        min_marks=[
            MarksCutoff(
                quote="Minimum 9/10 CGPA in graduation",
                level="graduation",
                value=9,
                scale="cgpa_10",
            )
        ],
        degree_rules=[DegreeRule(quote="B.Tech only", text="B.Tech only")],
        bond=Bond(quote="A service bond applies", months=None, penalty_text=None),
        fee_requested=FeeRequest(quote="must deposit Rs 5000"),
    )
    assert result.skip_reasons == (
        "batch 2024, 2025 only (yours is 2026)",
        "asks 9/10 CGPA in graduation (you have 8.25/10 CGPA)",
        "asks for a fee",
    )
    assert result.checks == ("Degree: B.Tech only", "⚠️ Bond: see the job page")


@pytest.mark.parametrize(
    ("value", "scale", "text"),
    [
        (60, "percent", "60%"),
        (77.5, "percent", "77.5%"),
        (8, "cgpa_10", "8/10 CGPA"),
        (3.6, "cgpa_4", "3.6/4 CGPA"),
    ],
)
def test_format_score(value: float, scale: ScoreScale, text: str) -> None:
    assert format_score(value, scale) == text
