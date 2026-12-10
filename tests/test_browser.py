import os
import stat
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from apply_sathi import browser
from apply_sathi.browser import (
    open_browser_profile,
    prune_old_files,
    save_failure_screenshot,
)


async def test_profile_dir_is_owner_only(tmp_path: Path) -> None:
    profile = tmp_path / "browser-profile"
    async with open_browser_profile(profile, "chromium", headless=True) as page:
        assert page.url == "about:blank"
    assert stat.S_IMODE(profile.stat().st_mode) == 0o700


def test_prune_old_files(tmp_path: Path) -> None:
    old, new = tmp_path / "old.png", tmp_path / "new.png"
    old.write_bytes(b"x")
    new.write_bytes(b"x")
    now = time.time()
    os.utime(old, (now - 40 * 86_400, now - 40 * 86_400))
    assert prune_old_files(tmp_path, max_age_days=30, now=now) == 1
    assert not old.exists()
    assert new.exists()


async def test_failure_screenshot_is_owner_only(tmp_path: Path) -> None:
    shots = tmp_path / "shots"
    async with open_browser_profile(tmp_path / "profile", "chromium", headless=True) as page:
        path = await save_failure_screenshot(page, shots, "search")
    assert path is not None
    assert stat.S_IMODE(shots.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_prune_skips_dangling_symlinks(tmp_path: Path) -> None:
    (tmp_path / "gone.png").symlink_to(tmp_path / "missing-target")
    assert prune_old_files(tmp_path, max_age_days=30) == 0


async def test_failure_screenshot_names_are_sanitised_and_unique(tmp_path: Path) -> None:
    async with open_browser_profile(tmp_path / "profile", "chromium", headless=True) as page:
        first = await save_failure_screenshot(page, tmp_path / "shots", "../evil label")
        second = await save_failure_screenshot(page, tmp_path / "shots", "../evil label")
    assert first is not None
    assert second is not None
    assert first != second
    assert first.parent == tmp_path / "shots"
    assert first.name.endswith("-___evil_label.png")


class RecordingContext:
    def __init__(self) -> None:
        self.pages = [object()]
        self.closed = False

    async def close(self) -> None:
        self.closed = True


async def test_the_app_not_playwright_handles_stop_signals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launched: dict[str, Any] = {}
    context = RecordingContext()

    async def launch_persistent_context(**kwargs: Any) -> RecordingContext:
        launched.update(kwargs)
        return context

    @asynccontextmanager
    async def fake_async_playwright() -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(
            chromium=SimpleNamespace(launch_persistent_context=launch_persistent_context)
        )

    monkeypatch.setattr(browser, "async_playwright", fake_async_playwright)

    async with open_browser_profile(tmp_path / "profile", "chrome"):
        pass

    assert launched["handle_sigint"] is False
    assert launched["handle_sigterm"] is False
    assert launched["handle_sighup"] is False
    assert context.closed
