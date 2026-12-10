"""Read the user's resume PDF as plain text for Claude, without contact details."""

from pathlib import Path

from pypdf import PdfReader

from apply_sathi.redaction import redact

MIN_RESUME_CHARS = 200


class ResumeError(Exception):
    """The resume could not be read or has no usable text."""


def extract_resume_text(path: Path) -> str:
    try:
        reader = PdfReader(path)
        raw = "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as exc:  # pypdf raises assorted types (ValueError, KeyError, ...) on bad files
        raise ResumeError(f"cannot read resume {path}: {exc}") from exc
    lines = (" ".join(line.split()) for line in redact(raw).splitlines())
    text = "\n".join(line for line in lines if line)
    if len(text) < MIN_RESUME_CHARS:
        raise ResumeError(
            f"resume {path} has too little text ({len(text)} chars); is it a scanned image?"
        )
    return text
