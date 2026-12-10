"""The dedicated, persistent, headed browser profile the tool drives."""

import logging
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

# Raised when the page, its context or the browser has closed or crashed; only a fresh browser
# recovers. Playwright does not re-export it from playwright.async_api.
from playwright._impl._errors import TargetClosedError as TargetClosedError
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page, async_playwright

logger = logging.getLogger(__name__)

SCREENSHOT_RETENTION_DAYS = 30
_UNSAFE_LABEL_CHARS = re.compile(r"[^A-Za-z0-9_-]")


def ensure_private_dir(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    directory.chmod(0o700)


@asynccontextmanager
async def open_browser_profile(
    profile_dir: Path, channel: str, *, headless: bool = False
) -> AsyncIterator[Page]:
    """Playwright talks to the browser over a pipe; no remote-debugging port is opened.

    Playwright's own signal handlers are off: a Ctrl-C reaches the whole process group, and
    they would close the browser under the app before its orderly shutdown closes it.
    """
    ensure_private_dir(profile_dir)
    async with async_playwright() as playwright:
        context = await playwright.chromium.launch_persistent_context(
            user_data_dir=profile_dir,
            channel="chrome" if channel == "chrome" else None,
            headless=headless,
            no_viewport=True,
            handle_sigint=False,
            handle_sigterm=False,
            handle_sighup=False,
        )
        try:
            page = context.pages[0] if context.pages else await context.new_page()
            yield page
        finally:
            await context.close()


async def save_failure_screenshot(page: Page, directory: Path, label: str) -> Path | None:
    ensure_private_dir(directory)
    safe_label = _UNSAFE_LABEL_CHARS.sub("_", label)
    path = directory / f"{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}-{safe_label}.png"
    try:
        await page.screenshot(path=path, full_page=True)
    except PlaywrightError:
        logger.warning("could not save a failure screenshot for %s", label)
        return None
    path.chmod(0o600)
    return path


def prune_old_files(directory: Path, max_age_days: int, now: float | None = None) -> int:
    if not directory.is_dir():
        return 0
    cutoff = (now if now is not None else time.time()) - max_age_days * 86_400
    removed = 0
    for path in directory.glob("*.png"):
        try:
            if path.lstat().st_mtime >= cutoff:
                continue
            path.unlink()
        except FileNotFoundError:
            continue
        removed += 1
    return removed
