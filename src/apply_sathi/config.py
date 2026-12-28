"""Load and validate the user's profile.yaml and search.yaml."""

from datetime import time
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    ValidationError,
    field_validator,
    model_validator,
)

from apply_sathi.portals.registry import build_portal
from apply_sathi.profiles import profile_root
from apply_sathi.salary import SalaryRange

SUPPORTED_PORTALS = frozenset({"naukri", "internshala"})
PROFILE_FILE = Path("config/profile.yaml")
SEARCH_FILE = Path("config/search.yaml")
_NESTED_FACTS = ("skill_years", "extra")
# Playwright browsers live in this gitignored folder under the project root,
# not in the user's global cache.
PLAYWRIGHT_BROWSERS_DIRNAME = ".playwright-browsers"


class ConfigError(Exception):
    """A config file is missing or invalid; the message names the bad field."""


def format_number(value: float) -> str:
    """Render 8.0 as "8" and 6.5 as "6.5"."""
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def format_count(value: float, unit: str) -> str:
    """Render 1 and "year" as "1 year", and 0 or 1.5 as "0 years" or "1.5 years"."""
    return f"{format_number(value)} {unit}{'' if value == 1 else 's'}"


def _format_fact(value: object) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int | float):
        return format_number(value)
    return str(value)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


WorkMode = Literal["remote", "hybrid", "onsite"]
FactValue = str | int | float | bool
WorkStatus = Literal["fresher", "experienced"]
EducationLevel = Literal["post_graduation", "graduation", "diploma", "class_12", "class_10"]
ScoreScale = Literal["percent", "cgpa_10", "cgpa_4"]
SCALE_MAXIMUM: dict[ScoreScale, float] = {"percent": 100, "cgpa_10": 10, "cgpa_4": 4}
EDUCATION_LEVEL_LABELS: dict[EducationLevel, str] = {
    "post_graduation": "post-graduation",
    "graduation": "graduation",
    "diploma": "diploma",
    "class_12": "class 12",
    "class_10": "class 10",
}
# School levels have no degree name; every other level needs one.
SCHOOL_LEVELS: frozenset[EducationLevel] = frozenset({"class_12", "class_10"})


class PreferredLocation(_Strict):
    name: str = Field(min_length=1)
    priority: int = Field(ge=1)


class EducationScore(_Strict):
    """A mark exactly as the marksheet prints it, on its own scale."""

    value: float = Field(ge=0)
    scale: ScoreScale

    @model_validator(mode="after")
    def _value_fits_its_scale(self) -> EducationScore:
        maximum = SCALE_MAXIMUM[self.scale]
        if self.value > maximum:
            raise ValueError(
                f"value {format_number(self.value)} is above the {self.scale} maximum of "
                f"{format_number(maximum)}"
            )
        return self


class EducationEntry(_Strict):
    level: EducationLevel
    degree: str | None = Field(default=None, min_length=1)
    stream: str | None = Field(default=None, min_length=1)
    passing_year: int = Field(ge=1980, le=2100)
    score: EducationScore
    # Only the figure printed on the marksheet or made by the university's own formula.
    percentage: float | None = Field(default=None, ge=0, le=100)

    @model_validator(mode="after")
    def _degree_named_above_school(self) -> EducationEntry:
        if self.degree is None and self.level not in SCHOOL_LEVELS:
            raise ValueError(f"degree is required for {self.level}")
        return self

    def score_on(self, scale: ScoreScale) -> float | None:
        """This entry's figure on `scale`: the score itself, or the stored percentage.

        Never converted: a CGPA has no percentage unless one is stored.
        """
        if self.score.scale == scale:
            return self.score.value
        if scale == "percent":
            return self.percentage
        return None


class Facts(_Strict):
    work_status: WorkStatus = "experienced"
    total_experience_years: float = Field(ge=0, le=60)
    # 0 only for a fresher; see _zero_ctc_only_for_freshers.
    current_ctc_lpa: float | None = Field(default=None, ge=0)
    expected_ctc_lpa: float | None = Field(default=None, gt=0)
    expected_ctc_range_lpa: tuple[float, float] | None = None
    notice_period_days: int = Field(ge=0, le=365)
    notice_negotiable: bool = False
    current_location: str = Field(min_length=1)
    preferred_locations: list[PreferredLocation] = Field(default_factory=list)
    willing_to_relocate: bool = False
    work_modes: list[WorkMode] = Field(default_factory=list)
    highest_education: str = ""
    active_backlogs: int | None = Field(default=None, ge=0)
    education_gap_years: float | None = Field(default=None, ge=0)
    education: list[EducationEntry] = Field(default_factory=list)
    skill_years: dict[str, float] = Field(default_factory=dict)
    extra: dict[str, FactValue] = Field(default_factory=dict)

    @field_validator("expected_ctc_range_lpa")
    @classmethod
    def _range_is_ordered(cls, value: tuple[float, float] | None) -> tuple[float, float] | None:
        if value is not None and value[0] > value[1]:
            raise ValueError("minimum must not exceed maximum")
        return value

    @field_validator("preferred_locations")
    @classmethod
    def _locations_are_unique(cls, value: list[PreferredLocation]) -> list[PreferredLocation]:
        names = [location.name.casefold() for location in value]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate preferred location: {', '.join(duplicates)}")
        return value

    @field_validator("education")
    @classmethod
    def _one_entry_per_level(cls, value: list[EducationEntry]) -> list[EducationEntry]:
        levels = [entry.level for entry in value]
        duplicates = sorted({level for level in levels if levels.count(level) > 1})
        if duplicates:
            raise ValueError(f"duplicate education level: {', '.join(duplicates)}")
        return value

    @model_validator(mode="after")
    def _zero_ctc_only_for_freshers(self) -> Facts:
        if self.current_ctc_lpa == 0 and self.work_status != "fresher":
            raise ValueError("current_ctc_lpa can be 0 only when work_status is fresher")
        return self

    def education_entry(self, level: EducationLevel) -> EducationEntry | None:
        return next((entry for entry in self.education if entry.level == level), None)

    def known_keys(self) -> set[str]:
        scalar = {name for name in type(self).model_fields if name not in _NESTED_FACTS}
        nested = {f"skill_years.{key}" for key in self.skill_years}
        nested |= {f"extra.{key}" for key in self.extra}
        return scalar | nested

    def flat(self) -> dict[str, object]:
        """Every set fact as `key -> JSON value`; nested maps become `skill_years.python`."""
        flat: dict[str, object] = {}
        for name, value in self.model_dump(mode="json").items():
            if name in _NESTED_FACTS:
                for sub_key, sub_value in value.items():
                    flat[f"{name}.{sub_key}"] = sub_value
            # Leave out an empty education list, so a profile without one sends what it did.
            elif value is not None and not (name == "education" and not value):
                flat[name] = value
        return flat


class Profile(_Strict):
    reviewed: bool = False
    resume_path: Path
    facts: Facts
    never_disclose: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _never_disclose_keys_exist(self) -> Profile:
        unknown = sorted(set(self.never_disclose) - self.facts.known_keys())
        if unknown:
            raise ValueError(f"never_disclose has unknown fact keys: {', '.join(unknown)}")
        return self

    def disclosable_facts(self) -> dict[str, object]:
        hidden = set(self.never_disclose)
        return {key: value for key, value in self.facts.flat().items() if key not in hidden}

    def never_disclosed_values(self) -> list[str]:
        flat = self.facts.flat()
        values: list[str] = []
        for key in self.never_disclose:
            if key not in flat:
                continue
            value = flat[key]
            if key == "current_ctc_lpa" and value == 0:
                continue  # a fresher's zero CTC is no secret, and "0" is in many plain answers
            if key == "preferred_locations":
                elements = [location.name for location in self.facts.preferred_locations]
            elif key == "education":
                # Only the figures; the degree and stream names are in never_disclosed_words.
                elements = [
                    item
                    for entry in self.facts.education
                    for item in (entry.passing_year, entry.score.value, entry.percentage)
                ]
            else:
                elements = value if isinstance(value, list | tuple) else [value]
            values.extend(_format_fact(item) for item in elements if item is not None)
        return values

    def never_disclosed_words(self) -> list[str]:
        """Hidden degree and stream names, to be matched as whole words only.

        A stream such as "IT" would otherwise be found inside "with". Every other hidden
        text value is in never_disclosed_values and is matched anywhere in an answer.
        """
        if "education" not in self.never_disclose:
            return []
        return [
            name
            for entry in self.facts.education
            for name in (entry.degree, entry.stream)
            if name is not None
        ]


class PortalConfig(_Strict):
    enabled: bool = True
    search_urls: list[HttpUrl] = Field(default_factory=list)
    daily_apply_cap: int = Field(default=15, ge=1, le=50)
    max_result_pages_per_search: int = Field(default=3, ge=1, le=10)


class RoleTrack(_Strict):
    name: str = Field(min_length=1)
    priority: int = Field(ge=1)
    description: str = Field(min_length=1)


# The max_experience_gap_years value that turns the gap filter off.
EXPERIENCE_GAP_DISABLED = -1


class Filters(_Strict):
    min_seniority: Literal["senior", "mid", "any"] = "senior"
    employment_types: list[Literal["full_time", "contract", "internship"]] = Field(
        default_factory=lambda: ["full_time"], min_length=1
    )
    salary_lpa: SalaryRange
    # Internships only, in rupees per month; unset means internships use salary_lpa.min,
    # and 0 includes unpaid internships.
    internship_stipend_min_per_month: int | None = Field(default=None, ge=0)
    senior_min_years: float = Field(default=6, ge=0)
    # Skip a job whose minimum experience is above your years plus this many.
    max_experience_gap_years: float = 1
    exclude_companies: list[str] = Field(default_factory=list)

    @field_validator("max_experience_gap_years")
    @classmethod
    def _gap_is_off_or_non_negative(cls, value: float) -> float:
        if value < 0 and value != EXPERIENCE_GAP_DISABLED:
            raise ValueError("use -1 to turn the filter off, or 0 or more years")
        return value


class ClaudeCodeConfig(_Strict):
    cli_path: str = "claude"


class ClaudeConfig(_Strict):
    backend: Literal["claude_code", "anthropic_api"] = "claude_code"
    first_pass_model: str = "claude-haiku-5-5"  # noqa: S105 - model id, not a password
    shortlist_model: str = "claude-sonnet-5-5"
    answer_model: str = "claude-sonnet-5-5"
    timeout_seconds: int = Field(default=120, ge=10, le=600)
    max_calls_per_day: int = Field(default=300, ge=1)
    claude_code: ClaudeCodeConfig = Field(default_factory=ClaudeCodeConfig)


class ScoringConfig(_Strict):
    shortlist_min_first_pass: int = Field(default=55, ge=0, le=100)
    apply_threshold: int = Field(default=70, ge=0, le=100)


class AnsweringConfig(_Strict):
    reply_timeout_minutes: int = Field(default=10, ge=1, le=120)
    confirm_claude_answers: bool = True


class ScheduleConfig(_Strict):
    timezone: str = "Asia/Kolkata"
    search_times: list[time] = Field(min_length=1)
    active_hours: tuple[time, time]
    digest_time: time

    @field_validator("timezone")
    @classmethod
    def _known_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"unknown timezone {value!r}") from exc
        return value

    @field_validator("active_hours")
    @classmethod
    def _start_before_end(cls, value: tuple[time, time]) -> tuple[time, time]:
        if value[0] >= value[1]:
            raise ValueError("start must be before end")
        return value

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)


class LimitsConfig(_Strict):
    daily_apply_cap: int = Field(default=15, ge=1, le=50)
    gap_seconds: tuple[int, int] = (60, 120)
    approval_expiry_hours: int = Field(default=48, ge=1)

    @field_validator("gap_seconds")
    @classmethod
    def _gap_is_ordered(cls, value: tuple[int, int]) -> tuple[int, int]:
        if value[0] < 0 or value[0] > value[1]:
            raise ValueError("use [min, max] with 0 <= min <= max")
        return value


class BehaviourConfig(_Strict):
    approval_mode: Literal["every_apply", "auto_when_confident"] = "every_apply"
    on_block: Literal["pause", "retry_next_schedule"] = "pause"


class BrowserConfig(_Strict):
    channel: Literal["chrome", "chromium"] = "chrome"
    profile_dir: Path = Path("data/browser-profile")


class SearchConfig(_Strict):
    portals: dict[str, PortalConfig]
    role_tracks: list[RoleTrack] = Field(min_length=1)
    filters: Filters
    claude: ClaudeConfig = Field(default_factory=ClaudeConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    answering: AnsweringConfig = Field(default_factory=AnsweringConfig)
    schedule: ScheduleConfig
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    behaviour: BehaviourConfig = Field(default_factory=BehaviourConfig)
    browser: BrowserConfig = Field(default_factory=BrowserConfig)

    @field_validator("portals")
    @classmethod
    def _portals_supported(cls, value: dict[str, PortalConfig]) -> dict[str, PortalConfig]:
        if not value:
            raise ValueError("configure at least one portal")
        unknown = sorted(set(value) - SUPPORTED_PORTALS)
        if unknown:
            supported = ", ".join(sorted(SUPPORTED_PORTALS))
            raise ValueError(f"unsupported portal(s): {', '.join(unknown)}; supported: {supported}")
        return value

    @field_validator("role_tracks")
    @classmethod
    def _track_names_unique(cls, value: list[RoleTrack]) -> list[RoleTrack]:
        names = [track.name for track in value]
        if len(names) != len(set(names)):
            raise ValueError("role track names must be unique")
        return value


class AIConfig(_Strict):
    provider: Literal["chatgpt", "claude"] = "claude"
    chatgpt_model: str = Field(default="gpt-6.2-sol", min_length=1)


def chatgpt_credentials_dir(repo_root: Path) -> Path:
    return repo_root / "data" / "chatgpt"


class AppConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    profile_id: str
    root: Path
    profile: Profile
    search: SearchConfig
    ai: AIConfig = Field(default_factory=AIConfig)

    @property
    def chatgpt_credentials(self) -> Path:
        return chatgpt_credentials_dir(self.root.parent.parent)

    def path(self, relative: Path) -> Path:
        return relative if relative.is_absolute() else self.root / relative

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    def enabled_portals(self) -> dict[str, PortalConfig]:
        return {name: portal for name, portal in self.search.portals.items() if portal.enabled}


def _read_yaml(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise ConfigError(
            f"{path} not found. Run `apply-sathi profile create <id>` and fill it in."
        )
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    return data


def _describe(path: Path, exc: ValidationError) -> str:
    lines = [f"{path} is invalid:"]
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"]) or "(top level)"
        lines.append(f"  - {location}: {error['msg']}")
    return "\n".join(lines)


def load_config(repo_root: Path, profile_id: str) -> AppConfig:
    """Load profiles/<profile_id>/. The id is the one the caller resolved, never a folder name."""
    root = profile_root(repo_root.resolve(), profile_id)
    profile_path, search_path = root / PROFILE_FILE, root / SEARCH_FILE
    try:
        profile = Profile.model_validate(_read_yaml(profile_path))
    except ValidationError as exc:
        raise ConfigError(_describe(profile_path, exc)) from exc
    try:
        search = SearchConfig.model_validate(_read_yaml(search_path))
    except ValidationError as exc:
        raise ConfigError(_describe(search_path, exc)) from exc
    ai_path = repo_root.resolve() / "config" / "ai.yaml"
    try:
        ai = AIConfig.model_validate(_read_yaml(ai_path)) if ai_path.exists() else AIConfig()
    except ValidationError as exc:
        raise ConfigError(_describe(ai_path, exc)) from exc
    return AppConfig(profile_id=profile_id, root=root, profile=profile, search=search, ai=ai)


def dry_run_problems(config: AppConfig) -> list[str]:
    problems = []
    if not any(portal.search_urls for portal in config.enabled_portals().values()):
        problems.append("search.yaml: add at least one search URL to an enabled portal")
    for name, portal in config.enabled_portals().items():
        urls = [str(url) for url in portal.search_urls]
        problems.extend(build_portal(name).search_url_problems(urls))
    resume = config.path(config.profile.resume_path)
    if not resume.is_file():
        problems.append(f"profile.yaml: resume not found at {resume}")
    return problems


def _fresher_problems(facts: Facts, filters: Filters) -> list[str]:
    problems = []
    if facts.current_ctc_lpa is not None and facts.current_ctc_lpa != 0:
        problems.append("profile.yaml: facts.current_ctc_lpa must be 0 for a fresher")
    graduation = facts.education_entry("graduation")
    if graduation is None:
        problems.append("profile.yaml: facts.education needs a graduation entry")
    elif graduation.stream is None:
        problems.append("profile.yaml: facts.education graduation entry needs a stream")
    if facts.active_backlogs is None:
        problems.append("profile.yaml: facts.active_backlogs is empty")
    if filters.min_seniority == "senior":
        problems.append(
            "search.yaml: set filters.min_seniority to any (or mid) for a fresher; "
            "senior skips most fresher jobs"
        )
    return problems


def run_readiness_problems(config: AppConfig) -> list[str]:
    problems = []
    facts = config.profile.facts
    if not config.profile.reviewed:
        problems.append("profile.yaml: set `reviewed: true` after checking every fact")
    if facts.current_ctc_lpa is None:
        problems.append("profile.yaml: facts.current_ctc_lpa is empty")
    if facts.expected_ctc_lpa is None:
        problems.append("profile.yaml: facts.expected_ctc_lpa is empty")
    if facts.work_status == "fresher":
        problems.extend(_fresher_problems(facts, config.search.filters))
    return problems + dry_run_problems(config)
