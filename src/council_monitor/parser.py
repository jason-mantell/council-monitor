"""Document extraction: agenda item list from PDF, page slicing for attachments."""

import logging
import re
from pathlib import Path
from typing import Optional

import pdfplumber

from .models import AgendaItem

log = logging.getLogger(__name__)

# Maroondah agenda format (ORDER OF BUSINESS):
#
#   Director Corporate
#   1. Attendance Report 4
#   2. Reports of Councillor Briefings 6
#   Director City Growth & Precincts
#   1. Adoption of the Creative Maroondah Strategy 2026-2030 10
#
# Director names vary; items are "N. Title  page" or "N. Title\nCont'd page"

_DIRECTOR_RE = re.compile(
    r"^Director\s+(.+)$",
    re.IGNORECASE | re.MULTILINE,
)

# "1. Some Title 12" — page number is the bare last token when ≤ 3 digits
_DIRECTOR_ITEM_RE = re.compile(
    r"^(\d+)\.\s+(.+)$",
    re.MULTILINE,
)

# In Camera section items (no page numbers)
_IN_CAMERA_RE = re.compile(
    r"(?:In Camera|CONFIDENTIAL)[^\n]*\n((?:Director[^\n]*\n(?:\d+\.[^\n]+\n?)*)+)",
    re.IGNORECASE,
)

# Body item headers: "SOME TITLE  ITEM N" or "SOME TITLE\nCont'd  ITEM N"
_BODY_ITEM_HEADER_RE = re.compile(
    r"^(.+?)\s+ITEM\s+(\d+)\s*$",
    re.MULTILINE,
)

# Procedural items to skip (low value for residents)
_SKIP_TITLES = {
    "prayer and councillor pledge", "acknowledgment of country",
    "apologies", "declaration of interests", "confirmation of minutes",
    "public questions", "late items", "requests for leave of absence",
    "attendance report", "reports of councillor briefings",
    "councillor representation reports", "in camera",
}

# Top-level agenda sections that can contain numbered sub-items (not under a Director)
# Maps lowercase section name → short code used in item_no
_TOP_LEVEL_SECTIONS: dict[str, str | None] = {
    "documents for sealing": "DS",
    "motions to review": "MR",
    "officers' reports": None,   # items here are under Director sub-sections
    "officers reports": None,
}

# Lines that look like PDF page footers — never absorb as title continuation
_FOOTER_RE = re.compile(r"COUNCIL\s+MEETING\s+AGENDA", re.IGNORECASE)


def extract_agenda_items(meeting_id: int, pdf_path: Path) -> list[AgendaItem]:
    """Parse a Maroondah agenda PDF and return a list of AgendaItem."""
    items: list[AgendaItem] = []

    try:
        with pdfplumber.open(pdf_path) as pdf:
            oob_text = _find_order_of_business(pdf)
            if oob_text:
                items = _parse_order_of_business(meeting_id, oob_text)

            if not items:
                log.warning("ORDER OF BUSINESS not found, falling back to full-text scan")
                full_text = "\n".join(p.extract_text() or "" for p in pdf.pages[:20])
                items = _parse_order_of_business(meeting_id, full_text)

            if items:
                _enrich_item_text(items, pdf)

    except Exception as exc:
        log.error("Failed to parse agenda PDF %s: %s", pdf_path, exc)

    log.info("Extracted %d agenda items from %s", len(items), pdf_path.name)
    return items


def _find_order_of_business(pdf) -> str:
    """Return the text of the ORDER OF BUSINESS page(s)."""
    oob_pages = []
    in_oob = False
    for page in pdf.pages[:10]:
        text = page.extract_text() or ""
        if re.search(r"ORDER OF BUSINESS", text, re.IGNORECASE):
            in_oob = True
        if in_oob:
            oob_pages.append(text)
        if len(oob_pages) >= 2:
            break
    return "\n".join(oob_pages)


def _parse_order_of_business(meeting_id: int, text: str) -> list[AgendaItem]:
    """
    Parse the ORDER OF BUSINESS section into AgendaItem objects.

    Handles two kinds of sub-item sections:
      - Director sections:  "Director City Growth & Precincts" → "1. Item 20"
      - Named sections:     "8. Documents for Sealing" → "1. Item 20"
    """
    items = []
    seen_titles: set[str] = set()
    lines = text.splitlines()

    current_director = ""             # active Director name, or ""
    current_section_code: str | None = None  # active named-section code, or None

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        # --- Director header (e.g. "Director City Growth & Precincts") ---
        dm = _DIRECTOR_RE.match(line)
        if dm:
            current_director = dm.group(1).strip()
            current_section_code = None
            i += 1
            continue

        if current_director:
            # Inside a Director block.
            # A known top-level section name ends the Director block.
            tl = re.match(r"^\d+\.\s+(.+)$", line)
            if tl and tl.group(1).strip().lower() in _TOP_LEVEL_SECTIONS:
                current_director = ""
                current_section_code = _TOP_LEVEL_SECTIONS[tl.group(1).strip().lower()]
                i += 1
                continue

            # Otherwise treat numbered lines as sub-items
            im = _DIRECTOR_ITEM_RE.match(line)
            if im:
                i = _consume_item(items, seen_titles, lines, i, im,
                                  _director_abbrev(current_director), meeting_id)
                continue

        elif current_section_code is not None:
            # Inside a named section (e.g. Documents for Sealing).
            # Another known section name ends it.
            tl = re.match(r"^\d+\.\s+(.+)$", line)
            if tl and tl.group(1).strip().lower() in _TOP_LEVEL_SECTIONS:
                current_section_code = _TOP_LEVEL_SECTIONS[tl.group(1).strip().lower()]
                i += 1
                continue

            im = _DIRECTOR_ITEM_RE.match(line)
            if im:
                i = _consume_item(items, seen_titles, lines, i, im,
                                  current_section_code, meeting_id)
                continue

        else:
            # Top level — look for section starters
            tl = re.match(r"^\d+\.\s+(.+)$", line)
            if tl:
                section_title = tl.group(1).strip().lower()
                if section_title in _TOP_LEVEL_SECTIONS:
                    current_section_code = _TOP_LEVEL_SECTIONS[section_title]

        i += 1

    return items


def _consume_item(
    items: list,
    seen_titles: set,
    lines: list[str],
    i: int,
    im,
    section_code: str,
    meeting_id: int,
) -> int:
    """Parse one sub-item from `lines[i]`, appending to `items`. Returns next index."""
    sub_num = im.group(1)
    raw_title = im.group(2).strip()

    # Absorb a wrapped continuation line
    if i + 1 < len(lines):
        next_line = lines[i + 1].strip()
        if (next_line
                and not _DIRECTOR_RE.match(next_line)
                and not re.match(r"^\d+\.", next_line)
                and not _FOOTER_RE.search(next_line)):
            raw_title = raw_title + " " + next_line
            i += 1

    title, page_start = _split_title_page(raw_title)

    skip = (
        title.lower() in _SKIP_TITLES
        or any(title.lower().startswith(s) for s in _SKIP_TITLES)
        or len(title) <= 4
        or title.lower() in seen_titles
        or _FOOTER_RE.search(title)
    )
    if not skip:
        seen_titles.add(title.lower())
        items.append(AgendaItem(
            meeting_id=meeting_id,
            item_no=f"{section_code}.{sub_num}",
            title=title,
            page_start=page_start,
        ))
    return i + 1


def _director_abbrev(director_name: str) -> str:
    """Produce a short abbreviation from a director name."""
    # "Corporate" -> "DC", "City Growth & Precincts" -> "DG", "Assets & Leisure" -> "DA"
    words = re.sub(r"[&]", "", director_name).split()
    if not words:
        return "D"
    # Use first letters of first two meaningful words
    meaningful = [w for w in words if len(w) > 2]
    if len(meaningful) >= 2:
        return "D" + meaningful[0][0].upper() + meaningful[1][0].upper()
    return "D" + meaningful[0][0].upper() if meaningful else "D" + words[0][0].upper()


def _enrich_item_text(items: list[AgendaItem], pdf) -> None:
    """Extract body text for each item using page references."""
    total_pages = len(pdf.pages)

    # Build a page-sorted copy so we can compute end pages
    page_items = [it for it in items if it.page_start is not None]
    page_items.sort(key=lambda it: it.page_start)

    for i, item in enumerate(page_items):
        start_idx = item.page_start - 1
        if start_idx < 0 or start_idx >= total_pages:
            continue

        if i + 1 < len(page_items):
            end_idx = min(page_items[i + 1].page_start - 1, total_pages)
        else:
            end_idx = min(start_idx + 5, total_pages)

        end_idx = max(end_idx, start_idx + 1)
        item.page_end = end_idx

        chunks = []
        for page in pdf.pages[start_idx:end_idx]:
            text = page.extract_text()
            if text:
                chunks.append(text)
        item.extracted_text = "\n".join(chunks)[:8000]


def _clean_title(title: str) -> str:
    return re.sub(r"[\s.]+$", "", title).strip()


def _split_title_page(raw: str) -> tuple[str, Optional[int]]:
    """Split 'Some Title 42' into ('Some Title', 42). Page must be ≤ 3 digits."""
    m = re.match(r"^(.+?)\s+(\d{1,3})\s*$", raw)
    if m:
        return _clean_title(m.group(1)), int(m.group(2))
    return _clean_title(raw), None


# ---------------------------------------------------------------------------
# Attachment PDF parsing
# ---------------------------------------------------------------------------

# Index page format:
#   DIRECTOR CORPORATE
#   2. Reports of Councillor Briefings
#   Attachment 1: Some Description ......... 3
_ATT_DIRECTOR_RE = re.compile(r"^DIRECTOR\s+(.+)$", re.IGNORECASE)
_ATT_ITEM_RE = re.compile(r"^(\d+)\.\s+(.+)$")
# Handles dot leaders: "Attachment 1: Title .......... 3"
_ATT_LINE_RE = re.compile(r"^Attachment\s+(\d+):\s+(.+?)\s*\.{2,}\s*(\d{1,3})\s*$", re.IGNORECASE)
# Fallback — no dot leaders, title only (continuation handling done in parser)
_ATT_LINE_NOPG_RE = re.compile(r"^Attachment\s+(\d+):\s+(.+)$", re.IGNORECASE)


def extract_attachment_items(meeting_id: int, pdf_path: Path, max_pages_per_att: int = 4) -> list[AgendaItem]:
    """
    Parse the attachments PDF index and return AgendaItems — one per attachment.

    Uses the structured index on page 2 to get titles and page ranges, then
    extracts the first `max_pages_per_att` pages of each attachment as body text.
    """
    items: list[AgendaItem] = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
            raw_items = _parse_attachment_index(pdf)
            # Compute end pages from start of next attachment
            for i, entry in enumerate(raw_items):
                if entry["page_start"] is None:
                    continue
                if i + 1 < len(raw_items) and raw_items[i + 1]["page_start"]:
                    end = min(raw_items[i + 1]["page_start"] - 1, total_pages)
                else:
                    end = total_pages
                entry["page_end"] = end

            # Build AgendaItems with extracted text
            for entry in raw_items:
                if entry["page_start"] is None:
                    continue
                start_idx = entry["page_start"] - 1
                end_idx = min(entry.get("page_end", start_idx + max_pages_per_att), total_pages)
                # Cap preview to max_pages_per_att pages for classifier
                preview_end = min(start_idx + max_pages_per_att, end_idx)
                chunks = []
                for page in pdf.pages[start_idx:preview_end]:
                    t = page.extract_text()
                    if t:
                        chunks.append(t)
                item = AgendaItem(
                    meeting_id=meeting_id,
                    item_no=f"ATT.{entry['director_abbrev']}{entry['agenda_item_no']}.{entry['att_no']}",
                    title=entry["title"],
                    page_start=entry["page_start"],
                    page_end=end_idx,
                    extracted_text="\n".join(chunks)[:8000],
                )
                items.append(item)
    except Exception as exc:
        log.error("Failed to parse attachment PDF %s: %s", pdf_path, exc)

    log.info("Extracted %d attachment items from %s", len(items), pdf_path.name)
    return items


def _parse_attachment_index(pdf) -> list[dict]:
    """Parse the attachment index page (page 2) into a list of dicts."""
    # Find the index page — it has "ATTACHMENTS" as a header AND "Attachment N:" entries
    index_text = ""
    for page in pdf.pages[:5]:
        t = page.extract_text() or ""
        if (re.search(r"^ATTACHMENTS\s*$", t, re.MULTILINE | re.IGNORECASE)
                and re.search(r"^Attachment\s+\d+:", t, re.MULTILINE | re.IGNORECASE)):
            index_text = t
            break

    if not index_text:
        return []

    entries = []
    current_director_abbrev = ""
    current_agenda_item_no = "0"
    lines = index_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()

        dm = _ATT_DIRECTOR_RE.match(line)
        if dm:
            current_director_abbrev = _director_abbrev(dm.group(1).strip())
            i += 1
            continue

        im = _ATT_ITEM_RE.match(line)
        if im and not _ATT_LINE_RE.match(line) and not _ATT_LINE_NOPG_RE.match(line):
            current_agenda_item_no = im.group(1)
            i += 1
            continue

        am = _ATT_LINE_RE.match(line)
        if not am:
            # Try the no-page variant and peek at next line for the page number
            am_np = _ATT_LINE_NOPG_RE.match(line)
            if am_np and i + 1 < len(lines):
                pg_m = re.match(r"^(.+?)\s+(\d{1,3})\s*$", am_np.group(2) + " " + lines[i + 1].strip())
                if pg_m:
                    att_no = am_np.group(1)
                    title = _clean_title(pg_m.group(1))
                    page_start = int(pg_m.group(2))
                    i += 2
                    entries.append({
                        "director_abbrev": current_director_abbrev,
                        "agenda_item_no": current_agenda_item_no,
                        "att_no": att_no,
                        "title": title,
                        "page_start": page_start,
                    })
                    continue
            i += 1
            continue

        att_no = am.group(1)
        title = _clean_title(am.group(2))
        page_start = int(am.group(3))
        entries.append({
            "director_abbrev": current_director_abbrev,
            "agenda_item_no": current_agenda_item_no,
            "att_no": att_no,
            "title": title,
            "page_start": page_start,
        })
        i += 1

    return entries
