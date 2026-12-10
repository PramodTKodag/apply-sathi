"""Logging to a rotating file and stderr, with every record redacted."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from apply_sathi.redaction import redact

LOG_FILE_NAME = "apply-sathi.log"
_NOISY_LOGGERS = ("httpx", "httpcore", "telegram", "asyncio")
_MIN_SECRET_LENGTH = 8


class RedactingFilter(logging.Filter):
    """Rewrites each record so secrets, emails and phone numbers never reach a handler."""

    def __init__(self) -> None:
        super().__init__()
        self._secrets: set[str] = set()

    def add_secret(self, value: str) -> None:
        if len(value) >= _MIN_SECRET_LENGTH:
            self._secrets.add(value)

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = self._render_message(record)
        record.args = None
        if record.exc_info:
            formatted = logging.Formatter().formatException(record.exc_info)
            record.exc_text = redact(formatted, self._secrets)
            record.exc_info = None
        return True

    def _render_message(self, record: logging.LogRecord) -> str:
        try:
            message = record.getMessage()
        except TypeError, ValueError, KeyError:
            # A malformed log call must not crash the caller; log the raw parts instead.
            args = record.args if isinstance(record.args, tuple) else (record.args,)
            message = " ".join(str(part) for part in (record.msg, *args))
        return redact(message, self._secrets)


def setup_logging(log_dir: Path, *, verbose: bool = False) -> RedactingFilter:
    log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    log_dir.chmod(0o700)
    log_path = log_dir / LOG_FILE_NAME
    log_path.touch(mode=0o600, exist_ok=True)
    log_path.chmod(0o600)
    redactor = RedactingFilter()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    file_handler = RotatingFileHandler(
        log_path, maxBytes=2_000_000, backupCount=5, encoding="utf-8"
    )
    console_handler = logging.StreamHandler()
    root = logging.getLogger()
    root.handlers.clear()
    for handler in (file_handler, console_handler):
        handler.setFormatter(formatter)
        handler.addFilter(redactor)
        root.addHandler(handler)
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    return redactor
