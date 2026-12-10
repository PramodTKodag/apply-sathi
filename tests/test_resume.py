from pathlib import Path

import pytest
from pypdf import PdfReader

from apply_sathi.resume import ResumeError, extract_resume_text
from pdf_fixture import make_text_pdf

LINES = [
    "Jane Doe - Senior Software Engineer",
    "jane.doe@example.com | +91 9876543210",
    "Eight years building Python and Django services for payments and lending.",
    "Led a team of five engineers shipping wallet infrastructure on Ethereum.",
    "Built React and Next.js dashboards used by thousands of merchants every day.",
]


def test_extracts_text_without_contact_details(tmp_path: Path) -> None:
    pdf = tmp_path / "resume.pdf"
    pdf.write_bytes(make_text_pdf(LINES))
    text = extract_resume_text(pdf)
    assert "Senior Software Engineer" in text
    assert "wallet infrastructure" in text
    assert "example.com" not in text
    assert "9876543210" not in text


def test_grouped_international_phone_is_removed(tmp_path: Path) -> None:
    pdf = tmp_path / "resume.pdf"
    pdf.write_bytes(make_text_pdf([*LINES, "Mobile +91 98765 43210"]))
    text = extract_resume_text(pdf)
    assert "98765" not in text
    assert "43210" not in text


def test_short_text_is_rejected(tmp_path: Path) -> None:
    pdf = tmp_path / "resume.pdf"
    pdf.write_bytes(make_text_pdf(["Jane Doe"]))
    with pytest.raises(ResumeError, match="too little text"):
        extract_resume_text(pdf)


def test_unreadable_file_is_rejected(tmp_path: Path) -> None:
    pdf = tmp_path / "resume.pdf"
    pdf.write_bytes(b"not a pdf")
    with pytest.raises(ResumeError, match="cannot read"):
        extract_resume_text(pdf)


@pytest.mark.parametrize("error", [ValueError("bad stream"), KeyError("/Root")])
def test_any_pypdf_failure_is_a_resume_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    pdf = tmp_path / "resume.pdf"
    pdf.write_bytes(make_text_pdf(LINES))

    def failing_pages(_reader: PdfReader) -> list[object]:
        raise error

    monkeypatch.setattr(PdfReader, "pages", property(failing_pages))
    with pytest.raises(ResumeError, match="cannot read"):
        extract_resume_text(pdf)
