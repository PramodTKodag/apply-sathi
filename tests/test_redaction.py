import logging
import os
import stat
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from apply_sathi.logging_setup import LOG_FILE_NAME, RedactingFilter, setup_logging
from apply_sathi.redaction import redact


@pytest.fixture
def restore_root_logging() -> Iterator[None]:
    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    saved_level = root.level
    yield
    for handler in root.handlers:
        if handler not in saved_handlers:
            handler.close()
    root.handlers[:] = saved_handlers
    root.setLevel(saved_level)


def test_redacts_keys_tokens_emails_and_phones() -> None:
    text = (
        "key sk-ant-api03-AbC_123-xyz token 123456789:AAbbCCddEEffGGhhIIjjKKllMMnnOOppQQ "
        "mail a.person@example.com phone +91 9876543210 and 9123456780"
    )
    cleaned = redact(text)
    assert "sk-ant-api03" not in cleaned
    assert "AAbbCC" not in cleaned
    assert "example.com" not in cleaned
    assert "9876543210" not in cleaned
    assert "9123456780" not in cleaned
    assert "[ANTHROPIC-SECRET]" in cleaned
    assert "[EMAIL]" in cleaned


def test_redacts_telegram_token_in_bot_api_url() -> None:
    url = "https://api.telegram.org/bot123456789:AAbbCCddEEffGGhhIIjjKKllMMnnOOppQQ/getMe"
    cleaned = redact(url)
    assert "[TELEGRAM-TOKEN]" in cleaned
    assert "AAbbCC" not in cleaned


def test_keeps_ordinary_numbers() -> None:
    assert redact("job 1234 scored 82 with 5-10 Yrs") == "job 1234 scored 82 with 5-10 Yrs"


@pytest.mark.parametrize(
    "number",
    [
        "+91 98765 43210",
        "+91-98765-43210",
        "98765-43210",
        "09876543210",
        "022-2345-6789",
        "+1 415 555 0100",
        "(+91) 98765 43210",
        "+91 9876543210",
        "9876543210",
        "0 98765 43210",
        "+91\u00a098765\u00a043210",
        "98765 43210",
        "98765\u00a043210",
    ],
)
def test_redacts_phone_number_formats(number: str) -> None:
    assert redact(number) == "[PHONE]"


@pytest.mark.parametrize(
    "text",
    [
        "2026-12-08",
        "5-10 Yrs",
        "job 123456",
        "2026-12-08 10:30:00",
        "12.08.2026 10:30",
        "Applied 2026-12-08 2026-12-09",
        "2019-2023 2024",
        "Worked 2019-2023 2024-2025",
        "1733616000",
        "id 12345 67890",
        "25,00,000",
        "2500000",
        "CTC 2500000-3000000",
    ],
)
def test_keeps_dates_times_ids_and_amounts(text: str) -> None:
    assert redact(text) == text


def test_exact_secrets_are_removed() -> None:
    assert redact("value=topsecretvalue", ["topsecretvalue"]) == "value=[SECRET]"


def test_filter_redacts_message_args_and_exceptions() -> None:
    redactor = RedactingFilter()
    redactor.add_secret("my-telegram-secret")
    try:
        raise RuntimeError("failed with my-telegram-secret")
    except RuntimeError:
        record = logging.LogRecord(
            "t",
            logging.ERROR,
            __file__,
            1,
            "token %s mail %s",
            ("my-telegram-secret", "x@y.io"),
            sys.exc_info(),
        )
    assert redactor.filter(record) is True
    assert record.getMessage() == "token [SECRET] mail [EMAIL]"
    assert record.exc_text is not None
    assert "my-telegram-secret" not in record.exc_text


def test_filter_survives_malformed_log_call_and_still_redacts() -> None:
    redactor = RedactingFilter()
    redactor.add_secret("my-telegram-secret")
    record = logging.LogRecord(
        "t",
        logging.INFO,
        __file__,
        1,
        "bad %s %s mail %s",
        (1, "my-telegram-secret"),
        None,
    )
    assert redactor.filter(record) is True
    message = record.getMessage()
    assert "my-telegram-secret" not in message
    assert "[SECRET]" in message


def test_setup_logging_restricts_log_dir_and_file_permissions(
    tmp_path: Path, restore_root_logging: None
) -> None:
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    log_dir.chmod(0o755)
    previous_umask = os.umask(0o022)
    try:
        setup_logging(log_dir)
    finally:
        os.umask(previous_umask)
    assert stat.S_IMODE(log_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE((log_dir / LOG_FILE_NAME).stat().st_mode) == 0o600


def test_logged_secret_email_and_exception_never_reach_log_file(
    tmp_path: Path, restore_root_logging: None
) -> None:
    secret = "telegram-secret-value-123"
    email = "tester@example.org"
    log_dir = tmp_path / "logs"
    redactor = setup_logging(log_dir)
    redactor.add_secret(secret)
    logger = logging.getLogger("apply_sathi.test")
    logger.info("token %s", secret)
    logger.info("contact %s", email)
    try:
        raise RuntimeError(f"auth failed for {secret}")
    except RuntimeError:
        logger.exception("request failed")
    for handler in logging.getLogger().handlers:
        handler.flush()
    log_text = (log_dir / LOG_FILE_NAME).read_text(encoding="utf-8")
    assert secret not in log_text
    assert email not in log_text
    assert "[SECRET]" in log_text
    assert "[EMAIL]" in log_text
