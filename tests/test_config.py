from collections.abc import Callable
from datetime import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from apply_sathi.config import (
    PLAYWRIGHT_BROWSERS_DIRNAME,
    ConfigError,
    EducationEntry,
    EducationScore,
    dry_run_problems,
    format_count,
    format_number,
    load_config,
    run_readiness_problems,
)
from conftest import (
    EXAMPLES_DIR,
    PROJECT_ROOT,
    TEST_PROFILE_ID,
    load_test_profile,
    ready_profile,
    ready_search,
)


def test_examples_load_with_design_defaults(make_project: Callable[..., Path]) -> None:
    config = load_test_profile(make_project())
    assert config.search.claude.backend == "claude_code"
    assert config.search.claude.first_pass_model == "claude-haiku-5-5"
    assert config.search.limits.daily_apply_cap == 15
    assert config.search.limits.gap_seconds == (60, 120)
    assert config.search.schedule.search_times == [time(10, 0), time(16, 0)]
    assert config.search.schedule.tz.key == "Asia/Kolkata"
    assert config.search.answering.confirm_claude_answers is True
    assert list(config.enabled_portals()) == ["naukri"]
    assert config.search.filters.max_experience_gap_years == 1


def test_bad_value_names_the_field(make_project: Callable[..., Path]) -> None:
    root = make_project(mutate_search=lambda d: d["scoring"].update(apply_threshold=150))
    with pytest.raises(ConfigError, match=r"scoring\.apply_threshold"):
        load_test_profile(root)


def test_salary_range_is_required(make_project: Callable[..., Path]) -> None:
    root = make_project(mutate_search=lambda d: d["filters"].pop("salary_lpa"))
    with pytest.raises(ConfigError, match=r"filters\.salary_lpa: Field required"):
        load_test_profile(root)


def test_salary_range_loads_from_the_example(make_project: Callable[..., Path]) -> None:
    salary = load_test_profile(make_project()).search.filters.salary_lpa
    assert (salary.min, salary.max) == (15, 50)


@pytest.mark.parametrize(
    ("salary", "field"),
    [
        ({"min": 50, "max": 50}, r"filters\.salary_lpa"),
        ({"min": 50, "max": 15}, r"filters\.salary_lpa"),
        ({"min": 0, "max": 50}, r"filters\.salary_lpa\.min"),
        ({"min": 15, "max": -1}, r"filters\.salary_lpa\.max"),
        ({"min": 15}, r"filters\.salary_lpa\.max"),
        ({"max": 50}, r"filters\.salary_lpa\.min"),
    ],
)
def test_bad_salary_range_names_the_field(
    make_project: Callable[..., Path], salary: dict[str, Any], field: str
) -> None:
    root = make_project(mutate_search=lambda d: d["filters"].update(salary_lpa=salary))
    with pytest.raises(ConfigError, match=field):
        load_test_profile(root)


def test_the_old_min_salary_key_is_gone(make_project: Callable[..., Path]) -> None:
    root = make_project(mutate_search=lambda d: d["filters"].update(min_salary_lpa=15))
    with pytest.raises(ConfigError, match="min_salary_lpa"):
        load_test_profile(root)


def test_unknown_key_is_rejected(make_project: Callable[..., Path]) -> None:
    root = make_project(mutate_search=lambda d: d.update(typo_key=1))
    with pytest.raises(ConfigError, match="typo_key"):
        load_test_profile(root)


def test_unsupported_portal_is_rejected(make_project: Callable[..., Path]) -> None:
    root = make_project(mutate_search=lambda d: d["portals"].update(monster={"search_urls": []}))
    with pytest.raises(ConfigError, match="unsupported portal"):
        load_test_profile(root)


def test_gap_seconds_must_be_ordered(make_project: Callable[..., Path]) -> None:
    root = make_project(mutate_search=lambda d: d["limits"].update(gap_seconds=[120, 60]))
    with pytest.raises(ConfigError, match=r"limits\.gap_seconds"):
        load_test_profile(root)


def test_missing_config_points_to_profile_create(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="apply-sathi profile create"):
        load_config(tmp_path, TEST_PROFILE_ID)


def test_profile_id_is_the_requested_id(make_project: Callable[..., Path], repo_root: Path) -> None:
    make_project()
    config = load_config(repo_root, "test-user")
    assert config.profile_id == "test-user"
    assert config.root == repo_root.resolve() / "profiles" / "test-user"


def test_never_disclose_must_name_known_keys(make_project: Callable[..., Path]) -> None:
    root = make_project(mutate_profile=lambda d: d.update(never_disclose=["phone_number"]))
    with pytest.raises(ConfigError, match="unknown fact keys: phone_number"):
        load_test_profile(root)


def test_disclosable_facts_hide_never_disclose(make_project: Callable[..., Path]) -> None:
    def mutate(data: dict) -> None:
        data["facts"]["current_ctc_lpa"] = 18
        data["never_disclose"] = ["current_ctc_lpa"]

    profile = load_test_profile(make_project(mutate_profile=mutate)).profile
    disclosable = profile.disclosable_facts()
    assert "current_ctc_lpa" not in disclosable
    assert disclosable["skill_years.python"] == 5
    assert profile.never_disclosed_values() == ["18"]


def test_never_disclosed_list_facts_flatten_per_element(
    make_project: Callable[..., Path],
) -> None:
    def mutate(data: dict) -> None:
        data["facts"]["expected_ctc_range_lpa"] = [24, 30]
        data["facts"]["preferred_locations"] = [
            {"name": "Hyderabad", "priority": 1},
            {"name": "Chennai", "priority": 2},
        ]
        data["never_disclose"] = ["expected_ctc_range_lpa", "preferred_locations"]

    profile = load_test_profile(make_project(mutate_profile=mutate)).profile
    assert profile.never_disclosed_values() == ["24", "30", "Hyderabad", "Chennai"]


def test_preferred_locations_carry_a_priority(make_project: Callable[..., Path]) -> None:
    def mutate(data: dict) -> None:
        data["facts"]["preferred_locations"] = [
            {"name": "Hyderabad", "priority": 1},
            {"name": "Chennai", "priority": 2},
        ]

    profile = load_test_profile(make_project(mutate_profile=mutate)).profile
    assert [(p.name, p.priority) for p in profile.facts.preferred_locations] == [
        ("Hyderabad", 1),
        ("Chennai", 2),
    ]
    assert profile.disclosable_facts()["preferred_locations"] == [
        {"name": "Hyderabad", "priority": 1},
        {"name": "Chennai", "priority": 2},
    ]


@pytest.mark.parametrize(
    ("locations", "message"),
    [
        ([{"name": "Hyderabad", "priority": 0}], "greater than or equal to 1"),
        ([{"priority": 1}], "name"),
        ([{"name": "", "priority": 1}], "name"),
        (
            [{"name": "Chennai", "priority": 1}, {"name": "chennai", "priority": 2}],
            "duplicate preferred location: chennai",
        ),
    ],
)
def test_invalid_preferred_locations_are_rejected(
    make_project: Callable[..., Path], locations: list[dict], message: str
) -> None:
    def mutate(data: dict) -> None:
        data["facts"]["preferred_locations"] = locations

    with pytest.raises(ConfigError, match=message):
        load_test_profile(make_project(mutate_profile=mutate))


def test_readiness_lists_every_gap(make_project: Callable[..., Path]) -> None:
    problems = run_readiness_problems(load_test_profile(make_project()))
    joined = "\n".join(problems)
    assert "reviewed: true" in joined
    assert "current_ctc_lpa" in joined
    assert "expected_ctc_lpa" in joined
    assert "search URL" in joined
    assert "resume not found" in joined


def test_ready_config_has_no_problems(make_project: Callable[..., Path]) -> None:
    root = make_project(ready_profile, ready_search)
    (root / "Resume.pdf").write_bytes(b"%PDF-1.4")
    assert run_readiness_problems(load_test_profile(root)) == []


def test_search_url_with_a_salary_filter_blocks_startup(
    make_project: Callable[..., Path],
) -> None:
    def mutate(data: dict[str, Any]) -> None:
        data["portals"]["naukri"]["search_urls"] = [
            "https://www.naukri.com/python-jobs",
            "https://www.naukri.com/python-jobs?CTCFILTER=15to25",
        ]

    root = make_project(ready_profile, mutate)
    (root / "Resume.pdf").write_bytes(b"%PDF-1.4")
    assert dry_run_problems(load_test_profile(root)) == [
        "search.yaml: remove ctcFilter from portals.naukri.search_urls[1]; "
        "the salary range comes from filters.salary_lpa"
    ]


def test_internshala_search_links_are_checked_at_startup(
    make_project: Callable[..., Path],
) -> None:
    def mutate(data: dict[str, Any]) -> None:
        data["portals"]["internshala"] = {
            "search_urls": [
                "https://internshala.com/internships/data-analytics-internship-in-mumbai/",
                "https://internshala.com/internships/python-internship/?stipend=10000",
            ]
        }

    root = make_project(ready_profile, mutate)
    (root / "Resume.pdf").write_bytes(b"%PDF-1.4")
    assert dry_run_problems(load_test_profile(root)) == [
        "search.yaml: portals.internshala.search_urls[1] must not have a ?… part; "
        "put filters in the path, like /stipend-10000/"
    ]


@pytest.mark.parametrize(("value", "text"), [(8.0, "8"), (6.5, "6.5"), (30, "30")])
def test_format_number(value: float, text: str) -> None:
    assert format_number(value) == text


@pytest.mark.parametrize(
    ("value", "text"), [(0, "0 years"), (1, "1 year"), (1.0, "1 year"), (1.5, "1.5 years")]
)
def test_format_count(value: float, text: str) -> None:
    assert format_count(value, "year") == text


def test_playwright_browsers_dir_is_project_local() -> None:
    assert "/" not in PLAYWRIGHT_BROWSERS_DIRNAME
    assert PLAYWRIGHT_BROWSERS_DIRNAME.startswith(".")
    gitignore_lines = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert f"{PLAYWRIGHT_BROWSERS_DIRNAME}/" in gitignore_lines


GRADUATION_ENTRY: dict[str, Any] = {
    "level": "graduation",
    "degree": "B.Tech",
    "stream": "Computer Science",
    "passing_year": 2026,
    "score": {"value": 8.25, "scale": "cgpa_10"},
    "percentage": 77.5,
}


def fresher_profile(data: dict[str, Any]) -> None:
    ready_profile(data)
    data["facts"].update(
        {
            "work_status": "fresher",
            "total_experience_years": 0,
            "current_ctc_lpa": 0,
            "active_backlogs": 0,
            "education": [
                GRADUATION_ENTRY,
                {
                    "level": "class_12",
                    "passing_year": 2022,
                    "score": {"value": 88.4, "scale": "percent"},
                },
            ],
        }
    )


def fresher_search(data: dict[str, Any]) -> None:
    ready_search(data)
    data["filters"]["min_seniority"] = "any"


def ready_root(
    make_project: Callable[..., Path],
    mutate: Callable[[dict[str, Any]], None],
    search: Callable[[dict[str, Any]], None] = fresher_search,
) -> Path:
    root = make_project(mutate, search)
    (root / "Resume.pdf").write_bytes(b"%PDF-1.4")
    return root


def test_work_status_defaults_to_experienced_without_education(
    make_project: Callable[..., Path],
) -> None:
    facts = load_test_profile(make_project()).profile.facts
    assert facts.work_status == "experienced"
    assert facts.education == []
    assert facts.active_backlogs is None
    assert facts.education_gap_years is None


def test_ready_fresher_has_no_problems(make_project: Callable[..., Path]) -> None:
    config = load_test_profile(ready_root(make_project, fresher_profile))
    assert config.profile.facts.current_ctc_lpa == 0
    assert run_readiness_problems(config) == []


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"education": []}, "facts.education needs a graduation entry"),
        (
            {
                "education": [
                    {key: value for key, value in GRADUATION_ENTRY.items() if key != "stream"}
                ]
            },
            "facts.education graduation entry needs a stream",
        ),
        ({"active_backlogs": None}, "facts.active_backlogs is empty"),
        ({"current_ctc_lpa": 3}, "facts.current_ctc_lpa must be 0 for a fresher"),
        ({"current_ctc_lpa": None}, "facts.current_ctc_lpa is empty"),
        ({"expected_ctc_lpa": None}, "facts.expected_ctc_lpa is empty"),
    ],
)
def test_fresher_readiness_names_each_gap(
    make_project: Callable[..., Path], changes: dict[str, Any], problem: str
) -> None:
    def mutate(data: dict[str, Any]) -> None:
        fresher_profile(data)
        data["facts"].update(changes)

    problems = run_readiness_problems(load_test_profile(ready_root(make_project, mutate)))
    assert problems == [f"profile.yaml: {problem}"]


FRESHER_SENIORITY_PROBLEM = (
    "search.yaml: set filters.min_seniority to any (or mid) for a fresher; "
    "senior skips most fresher jobs"
)


@pytest.mark.parametrize(
    ("min_seniority", "problems"),
    [("senior", [FRESHER_SENIORITY_PROBLEM]), ("mid", []), ("any", [])],
)
def test_fresher_readiness_checks_min_seniority(
    make_project: Callable[..., Path], min_seniority: str, problems: list[str]
) -> None:
    def search(data: dict[str, Any]) -> None:
        ready_search(data)
        data["filters"]["min_seniority"] = min_seniority

    config = load_test_profile(ready_root(make_project, fresher_profile, search))
    assert run_readiness_problems(config) == problems


def test_senior_min_seniority_is_no_problem_for_an_experienced_user(
    make_project: Callable[..., Path],
) -> None:
    config = load_test_profile(ready_root(make_project, ready_profile, ready_search))
    assert config.search.filters.min_seniority == "senior"
    assert run_readiness_problems(config) == []


def test_zero_current_ctc_is_only_for_freshers(make_project: Callable[..., Path]) -> None:
    def mutate(data: dict[str, Any]) -> None:
        ready_profile(data)
        data["facts"]["current_ctc_lpa"] = 0

    with pytest.raises(
        ConfigError, match="current_ctc_lpa can be 0 only when work_status is fresher"
    ):
        load_test_profile(make_project(mutate))


def test_negative_current_ctc_is_rejected_for_a_fresher_too(
    make_project: Callable[..., Path],
) -> None:
    def mutate(data: dict[str, Any]) -> None:
        fresher_profile(data)
        data["facts"]["current_ctc_lpa"] = -1

    with pytest.raises(ConfigError, match="greater than or equal to 0"):
        load_test_profile(make_project(mutate))


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        (
            [GRADUATION_ENTRY | {"score": {"value": 4.2, "scale": "cgpa_4"}}],
            "above the cgpa_4 maximum of 4",
        ),
        (
            [GRADUATION_ENTRY | {"score": {"value": 101, "scale": "percent"}}],
            "above the percent maximum of 100",
        ),
        (
            [GRADUATION_ENTRY | {"score": {"value": -1, "scale": "percent"}}],
            "greater than or equal to 0",
        ),
        ([GRADUATION_ENTRY | {"score": {"value": 8, "scale": "cgpa_5"}}], "Input should be"),
        ([GRADUATION_ENTRY | {"degree": None}], "degree is required for graduation"),
        ([GRADUATION_ENTRY | {"level": "phd"}], "Input should be"),
        ([GRADUATION_ENTRY | {"passing_year": 1975}], "greater than or equal to 1980"),
        ([GRADUATION_ENTRY | {"passing_year": 2101}], "less than or equal to 2100"),
        ([GRADUATION_ENTRY | {"percentage": 120}], "less than or equal to 100"),
        ([GRADUATION_ENTRY, GRADUATION_ENTRY], "duplicate education level: graduation"),
    ],
)
def test_education_entries_are_validated(
    make_project: Callable[..., Path], entries: list[dict[str, Any]], message: str
) -> None:
    def mutate(data: dict[str, Any]) -> None:
        data["facts"]["education"] = entries

    with pytest.raises(ConfigError, match=message):
        load_test_profile(make_project(mutate))


def test_school_levels_need_no_degree(make_project: Callable[..., Path]) -> None:
    def mutate(data: dict[str, Any]) -> None:
        data["facts"]["education"] = [
            {"level": "class_10", "passing_year": 2020, "score": {"value": 91, "scale": "percent"}}
        ]

    facts = load_test_profile(make_project(mutate)).profile.facts
    entry = facts.education_entry("class_10")
    assert entry is not None
    assert entry.degree is None
    assert facts.education_entry("graduation") is None


def test_score_on_never_converts_between_scales() -> None:
    entry = EducationEntry(
        level="graduation",
        degree="B.Tech",
        passing_year=2026,
        score=EducationScore(value=8.25, scale="cgpa_10"),
        percentage=77.5,
    )
    assert entry.score_on("cgpa_10") == 8.25
    assert entry.score_on("percent") == 77.5
    assert entry.score_on("cgpa_4") is None
    assert entry.model_copy(update={"percentage": None}).score_on("percent") is None


def test_fresher_facts_sent_to_claude_include_education_and_status(
    make_project: Callable[..., Path],
) -> None:
    def mutate(data: dict[str, Any]) -> None:
        fresher_profile(data)
        data["facts"]["education_gap_years"] = 1
        data["never_disclose"] = ["current_ctc_lpa"]

    disclosable = load_test_profile(make_project(mutate)).profile.disclosable_facts()
    assert disclosable["work_status"] == "fresher"
    assert disclosable["active_backlogs"] == 0
    assert disclosable["education_gap_years"] == 1
    assert disclosable["education"][0]["score"] == {"value": 8.25, "scale": "cgpa_10"}
    assert "current_ctc_lpa" not in disclosable


def test_empty_education_is_not_sent_to_claude(make_project: Callable[..., Path]) -> None:
    disclosable = load_test_profile(make_project()).profile.disclosable_facts()
    assert "education" not in disclosable


def test_a_fresher_zero_ctc_is_not_a_never_disclose_value(
    make_project: Callable[..., Path],
) -> None:
    def mutate(data: dict[str, Any]) -> None:
        fresher_profile(data)
        data["never_disclose"] = ["current_ctc_lpa"]

    profile = load_test_profile(make_project(mutate)).profile
    assert "current_ctc_lpa" not in profile.disclosable_facts()
    assert profile.never_disclosed_values() == []


def test_never_disclosed_education_flattens_to_each_value(
    make_project: Callable[..., Path],
) -> None:
    def mutate(data: dict[str, Any]) -> None:
        fresher_profile(data)
        data["never_disclose"] = ["education"]

    profile = load_test_profile(make_project(mutate)).profile
    assert profile.never_disclosed_values() == ["2026", "8.25", "77.5", "2022", "88.4"]
    assert profile.never_disclosed_words() == ["B.Tech", "Computer Science"]


def test_no_never_disclosed_words_without_education_hidden(
    make_project: Callable[..., Path],
) -> None:
    profile = load_test_profile(make_project(fresher_profile)).profile
    assert profile.never_disclosed_words() == []


def fresher_example_facts() -> dict[str, Any]:
    text = (EXAMPLES_DIR / "profile.example.yaml").read_text(encoding="utf-8")
    block = text.split("# fresher-example-start\n")[1].split("# fresher-example-end\n")[0]
    lines = block.splitlines()
    assert lines
    assert all(line.startswith("# ") for line in lines)
    return yaml.safe_load("facts:\n" + "\n".join(line[2:] for line in lines))["facts"]


def test_profile_example_fresher_block_is_run_ready(make_project: Callable[..., Path]) -> None:
    def mutate(data: dict[str, Any]) -> None:
        ready_profile(data)
        data["facts"].update(fresher_example_facts())

    config = load_test_profile(ready_root(make_project, mutate))
    assert config.profile.facts.work_status == "fresher"
    assert run_readiness_problems(config) == []


def test_profile_example_lists_the_new_fact_keys() -> None:
    facts = yaml.safe_load((EXAMPLES_DIR / "profile.example.yaml").read_text())["facts"]
    assert facts["work_status"] == "experienced"
    assert {"active_backlogs", "education_gap_years", "education"} <= set(facts)
