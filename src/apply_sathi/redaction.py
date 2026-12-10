"""Remove secrets and contact details from text before it is logged or sent to Claude."""

import re
from collections.abc import Iterable

# Separator inside a number: one horizontal whitespace (incl. PDF non-breaking space) or hyphen.
# `[^\S\r\n]` keeps the source ASCII-only and never crosses a line break.
_SEPARATOR = r"(?:[^\S\r\n]|-)"
# Indian mobile without a prefix: starts with 6-9, then 10 digits or 5+5 split by one separator.
_MOBILE_WITHOUT_PREFIX = rf"[6-9](?:\d{{9}}|\d{{4}}{_SEPARATOR}\d{{5}})"
# Prefixed number: "+<country code>", "(+<country code>)" or a "0" trunk code, an optional
# separator, then 8 to 12 digits in groups (covers landlines and international numbers).
_PREFIXED_NUMBER = rf"(?:\(\+\d{{1,3}}\)|\+\d{{1,3}}|0){_SEPARATOR}?\d(?:{_SEPARATOR}?\d){{7,11}}"
# Never a fragment of a longer digit run or of a date/time (12.08.2026, 10:30, 2026-12-08).
_BOUNDARY_BEFORE = r"(?<!\d)(?<!\d[-./:])"
_BOUNDARY_AFTER = r"(?!\d)(?![-./:]\d)"

_PHONE_PATTERN = re.compile(
    rf"{_BOUNDARY_BEFORE}(?:{_PREFIXED_NUMBER}|{_MOBILE_WITHOUT_PREFIX}){_BOUNDARY_AFTER}"
)

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"sk-ant-[A-Za-z0-9_\-]+"), "[ANTHROPIC-SECRET]"),
    (re.compile(r"(?<!\d)\d{5,15}:[A-Za-z0-9_\-]{30,}\b"), "[TELEGRAM-TOKEN]"),
    (re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
    (_PHONE_PATTERN, "[PHONE]"),
)


def redact(text: str, exact_secrets: Iterable[str] = ()) -> str:
    for secret in exact_secrets:
        if secret:
            text = text.replace(secret, "[SECRET]")
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text
