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


@pytest.fixture
def make_project(tmp_path: Path) -> Callable[..., Path]:
    """Copy the example configs into a temp project, optionally editing them first."""

    def _make(mutate_profile: Mutator | None = None, mutate_search: Mutator | None = None) -> Path:
        config_dir = tmp_path / "config"
        config_dir.mkdir(exist_ok=True)
        for name, mutate in (("profile", mutate_profile), ("search", mutate_search)):
            data = yaml.safe_load((EXAMPLES_DIR / f"{name}.example.yaml").read_text())
            if mutate is not None:
                mutate(data)
            (config_dir / f"{name}.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
        return tmp_path

    return _make


def ready_profile(data: dict[str, Any]) -> None:
    data["reviewed"] = True
    data["facts"]["current_ctc_lpa"] = 18
    data["facts"]["expected_ctc_lpa"] = 26


def ready_search(data: dict[str, Any]) -> None:
    data["portals"]["naukri"]["search_urls"] = ["https://www.naukri.com/python-jobs-in-hyderabad"]


@pytest.fixture
def app_config(make_project: Callable[..., Path]) -> AppConfig:
    """A fully filled-in config (resume file included) in a temp project."""
    root = make_project(ready_profile, ready_search)
    (root / "Resume.pdf").write_bytes(b"%PDF-1.4 placeholder")
    return load_config(root)
