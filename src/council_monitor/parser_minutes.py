"""Minutes PDF text extraction.

Maroondah Council Minutes PDFs are compact narrative documents (~15-25 pages)
with no table of contents — just motions, public question time, and carried/lost
resolutions. Extracting cleaned full text directly is both simpler and more
reliable than TOC-based splitting, and fits in a single LLM summarisation call.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pdfplumber

log = logging.getLogger(__name__)

# Matches running header line like: "COUNCIL MEETING MINUTES 3 23 NOVEMBER 2026"
_HEADER_RE = re.compile(
    r"^\s*(?:ORDINARY\s+|STATUTORY\s+)?COUNCIL\s+MEETING\s+MINUTES\s+\d+\s+\d{1,2}\s+[A-Z]+\s+\d{4}\s*$",
    re.IGNORECASE,
)


def clean_minutes_text(raw_pages: list[str]) -> str:
    """Strip repeating headers and excess blank lines from extracted minutes pages."""
    cleaned_pages: list[str] = []
    for idx, page_text in enumerate(raw_pages, start=1):
        lines = []
        for line in (page_text or "").splitlines():
            if _HEADER_RE.match(line):
                continue
            lines.append(line.rstrip())
        body = "\n".join(lines).strip()
        if body:
            cleaned_pages.append(f"[Page {idx}]\n{body}")
    return "\n\n".join(cleaned_pages)


def extract_minutes_text(pdf_path: Path, max_chars: int = 80_000) -> tuple[str, int]:
    """Extract cleaned text and page count from a Maroondah Minutes PDF."""
    raw_pages: list[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        page_count = len(pdf.pages)
        for page in pdf.pages:
            raw_pages.append(page.extract_text() or "")

    text = clean_minutes_text(raw_pages)
    if len(text) > max_chars:
        log.warning(
            "Minutes PDF %s text (%d chars) exceeds limit (%d); truncating",
            pdf_path.name, len(text), max_chars,
        )
        text = text[:max_chars] + "\n[truncated]"
    return text, page_count
