from collections.abc import Callable
from datetime import time
from pathlib import Path
from typing import Any

import pytest

from apply_sathi.config import (
    PLAYWRIGHT_BROWSERS_DIRNAME,
    ConfigError,
    dry_run_problems,
    format_number,
    load_config,
    run_readiness_problems,
)
from conftest import PROJECT_ROOT, ready_profile, ready_search


def test_examples_load_with_design_defaults(make_project: Callable[..., Path]) -> None:
    config = load_config(make_project())
    assert config.search.claude.backend == "claude_code"
    assert config.search.claude.first_pass_model == "claude-haiku-5-5"
    assert config.search.limits.daily_apply_cap == 15
    assert config.search.limits.gap_seconds == (60, 120)
    assert config.search.schedule.search_times == [time(10, 0), time(16, 0)]
    assert config.search.schedule.tz.key == "Asia/Kolkata"
    assert config.search.answering.confirm_claude_answers is True
    assert list(config.enabled_portals()) == ["naukri"]


def test_bad_value_names_the_field(make_project: Callable[..., Path]) -> None:
    root = make_project(mutate_search=lambda d: d["scoring"].update(apply_threshold=150))
    with pytest.raises(ConfigError, match=r"scoring\.apply_threshold"):
        load_config(root)


def test_salary_range_is_required(make_project: Callable[..., Path]) -> None:
    root = make_project(mutate_search=lambda d: d["filters"].pop("salary_lpa"))
    with pytest.raises(ConfigError, match=r"filters\.salary_lpa: Field required"):
        load_config(root)


def test_salary_range_loads_from_the_example(make_project: Callable[..., Path]) -> None:
    salary = load_config(make_project()).search.filters.salary_lpa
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
        load_config(root)


def test_the_old_min_salary_key_is_gone(make_project: Callable[..., Path]) -> None:
    root = make_project(mutate_search=lambda d: d["filters"].update(min_salary_lpa=15))
    with pytest.raises(ConfigError, match="min_salary_lpa"):
        load_config(root)


def test_unknown_key_is_rejected(make_project: Callable[..., Path]) -> None:
    root = make_project(mutate_search=lambda d: d.update(typo_key=1))
    with pytest.raises(ConfigError, match="typo_key"):
        load_config(root)


def test_unsupported_portal_is_rejected(make_project: Callable[..., Path]) -> None:
    root = make_project(mutate_search=lambda d: d["portals"].update(monster={"search_urls": []}))
    with pytest.raises(ConfigError, match="unsupported portal"):
        load_config(root)


def test_gap_seconds_must_be_ordered(make_project: Callable[..., Path]) -> None:
    root = make_project(mutate_search=lambda d: d["limits"].update(gap_seconds=[120, 60]))
    with pytest.raises(ConfigError, match=r"limits\.gap_seconds"):
        load_config(root)


def test_missing_config_points_to_init(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="apply-sathi init"):
        load_config(tmp_path)


def test_never_disclose_must_name_known_keys(make_project: Callable[..., Path]) -> None:
    root = make_project(mutate_profile=lambda d: d.update(never_disclose=["phone_number"]))
    with pytest.raises(ConfigError, match="unknown fact keys: phone_number"):
        load_config(root)


def test_disclosable_facts_hide_never_disclose(make_project: Callable[..., Path]) -> None:
    def mutate(data: dict) -> None:
        data["facts"]["current_ctc_lpa"] = 18
        data["never_disclose"] = ["current_ctc_lpa"]

    profile = load_config(make_project(mutate_profile=mutate)).profile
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

    profile = load_config(make_project(mutate_profile=mutate)).profile
    assert profile.never_disclosed_values() == ["24", "30", "Hyderabad", "Chennai"]


def test_preferred_locations_carry_a_priority(make_project: Callable[..., Path]) -> None:
    def mutate(data: dict) -> None:
        data["facts"]["preferred_locations"] = [
            {"name": "Hyderabad", "priority": 1},
            {"name": "Chennai", "priority": 2},
        ]

    profile = load_config(make_project(mutate_profile=mutate)).profile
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
        load_config(make_project(mutate_profile=mutate))


def test_readiness_lists_every_gap(make_project: Callable[..., Path]) -> None:
    problems = run_readiness_problems(load_config(make_project()))
    joined = "\n".join(problems)
    assert "reviewed: true" in joined
    assert "current_ctc_lpa" in joined
    assert "expected_ctc_lpa" in joined
    assert "search URL" in joined
    assert "resume not found" in joined


def test_ready_config_has_no_problems(make_project: Callable[..., Path]) -> None:
    root = make_project(ready_profile, ready_search)
    (root / "Resume.pdf").write_bytes(b"%PDF-1.4")
    assert run_readiness_problems(load_config(root)) == []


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
    assert dry_run_problems(load_config(root)) == [
        "search.yaml: remove ctcFilter from portals.naukri.search_urls[1]; "
        "the salary range comes from filters.salary_lpa"
    ]


@pytest.mark.parametrize(("value", "text"), [(8.0, "8"), (6.5, "6.5"), (30, "30")])
def test_format_number(value: float, text: str) -> None:
    assert format_number(value) == text


def test_playwright_browsers_dir_is_project_local() -> None:
    assert "/" not in PLAYWRIGHT_BROWSERS_DIRNAME
    assert PLAYWRIGHT_BROWSERS_DIRNAME.startswith(".")
    gitignore_lines = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert f"{PLAYWRIGHT_BROWSERS_DIRNAME}/" in gitignore_lines
