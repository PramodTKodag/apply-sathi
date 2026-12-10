"""Shared fixtures. Everything here is fake data."""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from apply_sathi.config import PLAYWRIGHT_BROWSERS_DIRNAME, AppConfig, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = PROJECT_ROOT / "config"
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(PROJECT_ROOT / PLAYWRIGHT_BROWSERS_DIRNAME))

Mutator = Callable[[dict[str, Any]], None]


TEST_PROFILE_ID = "test-user"


@pytest.fixture
def repo_root(tmp_path: Path) -> Path:
    """The temp repo that holds `profiles/`; make_project's profile lives under it."""
    return tmp_path


@pytest.fixture
def make_project(tmp_path: Path) -> Callable[..., Path]:
    """Copy the example configs into <tmp>/profiles/test-user and make it the active profile.

    Returns the profile root; load it with `load_test_profile`.
    """

    def _make(mutate_profile: Mutator | None = None, mutate_search: Mutator | None = None) -> Path:
        root = tmp_path / "profiles" / TEST_PROFILE_ID
        config_dir = root / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        for name, mutate in (("profile", mutate_profile), ("search", mutate_search)):
            data = yaml.safe_load((EXAMPLES_DIR / f"{name}.example.yaml").read_text())
            if mutate is not None:
                mutate(data)
            (config_dir / f"{name}.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
        (tmp_path / "profiles" / "active").write_text(TEST_PROFILE_ID + "\n")
        return root

    return _make


def ready_profile(data: dict[str, Any]) -> None:
    data["reviewed"] = True
    data["facts"]["current_ctc_lpa"] = 18
    data["facts"]["expected_ctc_lpa"] = 26


def ready_search(data: dict[str, Any]) -> None:
    data["portals"]["naukri"]["search_urls"] = ["https://www.naukri.com/python-jobs-in-hyderabad"]


def load_test_profile(profile_root: Path) -> AppConfig:
    """Load the profile make_project wrote, by repo root and id as the CLI does."""
    assert profile_root.name == TEST_PROFILE_ID
    return load_config(profile_root.parents[1], TEST_PROFILE_ID)


@pytest.fixture
def app_config(make_project: Callable[..., Path]) -> AppConfig:
    """A fully filled-in config (resume file included) in a temp project."""
    root = make_project(ready_profile, ready_search)
    (root / "Resume.pdf").write_bytes(b"%PDF-1.4 placeholder")
    return load_test_profile(root)
