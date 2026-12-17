"""`apply-sathi inspect`: check a portal's selectors on the live site and save HTML snapshots."""

import time
from collections.abc import Callable, Mapping
from pathlib import Path

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page

from apply_sathi.browser import ensure_private_dir
from apply_sathi.portals.base import (
    ApplyType,
    JobCard,
    JobPortal,
    PageLayoutChanged,
    PortalBlocked,
)

BLANK_PAGE = "about:blank"
_INSPECTION_FAILURES = (PortalBlocked, PageLayoutChanged, PlaywrightError)
_CARD_FIELDS: dict[str, Callable[[JobCard], str]] = {
    "title": lambda card: card.title,
    "company": lambda card: card.company,
    "location": lambda card: card.location,
    "experience": lambda card: card.experience_text,
    "salary": lambda card: card.salary_text,
}


async def count_selectors(page: Page, selectors: Mapping[str, str]) -> dict[str, int]:
    return {label: await page.locator(selector).count() for label, selector in selectors.items()}


def _format_counts(title: str, counts: Mapping[str, int]) -> list[str]:
    lines = [title]
    for label, count in counts.items():
        lines.append(f"  {'ok     ' if count else 'MISSING'} {label} ({count})")
    return lines


def _card_fields_line(cards: list[JobCard]) -> str:
    filled = ", ".join(
        f"{name} {sum(1 for card in cards if read(card))}/{len(cards)}"
        for name, read in _CARD_FIELDS.items()
    )
    return f"  card fields filled: {filled}"


def _write_private_html(directory: Path, label: str, html: str) -> Path:
    ensure_private_dir(directory)
    path = directory / f"{time.strftime('%Y%m%d-%H%M%S')}-{label}.html"
    path.touch(mode=0o600)
    path.write_text(html, encoding="utf-8")
    path.chmod(0o600)
    return path


async def save_snapshot(page: Page, directory: Path, label: str) -> Path:
    return _write_private_html(directory, label, await page.content())


async def _snapshot_lines(page: Page, directory: Path, label: str) -> list[str]:
    if page.url == BLANK_PAGE:
        return []
    return [f"  snapshot: {await save_snapshot(page, directory, label)}"]


def _describe_failure(stage: str, exc: PortalBlocked | PageLayoutChanged | PlaywrightError) -> str:
    if isinstance(exc, PortalBlocked):
        return f"{stage} blocked by a {exc.kind} check at {exc.url}."
    first_line = (str(exc).splitlines() or [""])[0]
    return f"{stage} failed: {type(exc).__name__}: {first_line}"


async def inspect_portal(
    page: Page, portal: JobPortal, search_url: str, snapshot_dir: Path
) -> list[str]:
    try:
        cards = await portal.search(page, search_url, max_pages=1)
    except _INSPECTION_FAILURES as exc:
        return [
            _describe_failure("Search page", exc),
            *await _snapshot_lines(page, snapshot_dir, f"{portal.name}-search"),
        ]
    lines = _format_counts("Search page", await count_selectors(page, portal.search_selectors))
    lines.append(f"  job cards read: {len(cards)}")
    if cards:
        lines.append(_card_fields_line(cards))
    lines += await _snapshot_lines(page, snapshot_dir, f"{portal.name}-search")
    if not cards:
        return lines
    try:
        detail = await portal.get_job(page, cards[0])
    except _INSPECTION_FAILURES as exc:
        lines.append(_describe_failure("Job page", exc))
        if not isinstance(exc, PortalBlocked) and page.url != BLANK_PAGE:
            lines += _format_counts("Job page", await count_selectors(page, portal.job_selectors))
        return [*lines, *await _snapshot_lines(page, snapshot_dir, f"{portal.name}-job")]
    lines += _format_counts("Job page", await count_selectors(page, portal.job_selectors))
    lines.append(f"  apply type: {detail.apply_type}; employment: {detail.employment_text or '-'}")
    lines += await _snapshot_lines(page, snapshot_dir, f"{portal.name}-job")
    if portal.can_inspect_apply_form:
        if detail.apply_type is ApplyType.EASY:
            lines += await _inspect_apply_form(page, portal, snapshot_dir)
        else:
            lines.append("Apply form: not checked; the first job is not an easy apply")
    return lines


async def _inspect_apply_form(page: Page, portal: JobPortal, snapshot_dir: Path) -> list[str]:
    """Open the first job's apply form, count its selectors, then leave it. Never submits."""
    label = f"{portal.name}-apply-form"
    try:
        await portal.start_apply(page)
        lines = _format_counts(
            "Apply form", await count_selectors(page, portal.apply_form_selectors)
        )
        lines += await _snapshot_lines(page, snapshot_dir, label)
    except _INSPECTION_FAILURES as exc:
        lines = [_describe_failure("Apply form", exc)]
        lines += await _snapshot_lines(page, snapshot_dir, label)
    finally:
        await portal.abandon_apply(page)
    return lines
