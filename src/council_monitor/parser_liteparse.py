"""LiteParse-backed parser. Same interface as parser.py but uses spatial layout.

Subprocesses the `lit` CLI (from the @llamaindex/liteparse npm package) which
produces JSON with per-textItem (text, x, y, width, height, fontSize). Item
extraction then becomes x-coordinate bucketing rather than regex on flattened
text.

The two public functions mirror parser.py:
    extract_agenda_items(meeting_id, pdf_path) -> list[AgendaItem]
    extract_attachment_items(meeting_id, pdf_path) -> list[AgendaItem]
"""

import json
import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from .models import AgendaItem

log = logging.getLogger(__name__)

# Tolerance (PDF points) for grouping textItems into a single y-line.
_Y_LINE_TOLERANCE = 3.0

# x-coordinate buckets (PDF points) on Maroondah agenda PDFs.
# These are stable across the meetings we've inspected; if a future template
# shifts them, only these constants need updating.
_PAGE_NUMBER_X_MIN = 480       # right-aligned page numbers in TOC
_TOP_LEVEL_NUMBER_X_MAX = 90   # "1." at left margin (numbered top-level items)
_SECTION_X_MIN = 95            # section headings + sub-item numbers live here
_SECTION_X_MAX = 120           # ...up to here
_SUBITEM_TITLE_X_MIN = 120     # sub-item titles + their wrapped continuations

# Top-level sections that contain numbered sub-items not under a "Director"
_TOP_LEVEL_SECTIONS: dict[str, str | None] = {
    "documents for sealing": "DS",
    "motions to review": "MR",
    "officers' reports": None,    # nests Director sub-sections
    "officers reports": None,
}

_SKIP_TITLES = {
    "prayer and councillor pledge", "acknowledgment of country",
    "apologies", "declaration of interests", "confirmation of minutes",
    "public questions", "late items", "requests for leave of absence",
    "attendance report", "reports of councillor briefings",
    "councillor representation reports", "in camera",
}


# ---------------------------------------------------------------------------
# Subprocess wrapper
# ---------------------------------------------------------------------------

def _find_lit() -> str:
    path = shutil.which("lit")
    if path:
        return path
    raise RuntimeError(
        "`lit` CLI not found in PATH. Install LiteParse via "
        "`brew install run-llama/liteparse/llamaindex-liteparse` or "
        "`npm i -g @llamaindex/liteparse`."
    )


def _normalize_liteparse_output(data: dict) -> dict:
    """Normalize LiteParse v2 snake_case (`text_items`) and v1 camelCase (`textItems`)."""
    for page in data.get("pages", []):
        if "textItems" not in page and "text_items" in page:
            page["textItems"] = page["text_items"]
    return data


def run_liteparse(pdf_path: Path, max_pages: Optional[int] = None) -> dict:
    """Subprocess `lit parse` and return the parsed JSON."""
    lit = _find_lit()
    cmd = [lit, "parse", str(pdf_path), "--format", "json", "--no-ocr", "-q"]
    if max_pages is not None:
        cmd += ["--max-pages", str(max_pages)]
    log.info("Running lit parse on %s (max_pages=%s)", pdf_path.name, max_pages)
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(
            f"lit parse exited with code {result.returncode}: {result.stderr.strip()}"
        )
    return _normalize_liteparse_output(json.loads(result.stdout))


# ---------------------------------------------------------------------------
# Spatial helpers
# ---------------------------------------------------------------------------

def _group_into_lines(text_items: list[dict]) -> list[list[dict]]:
    """Group textItems into y-lines, sorted top-to-bottom, left-to-right."""
    if not text_items:
        return []
    items = sorted(text_items, key=lambda t: (t["y"], t["x"]))
    lines: list[list[dict]] = []
    current: list[dict] = [items[0]]
    for ti in items[1:]:
        if abs(ti["y"] - current[0]["y"]) <= _Y_LINE_TOLERANCE:
            current.append(ti)
        else:
            current.sort(key=lambda t: t["x"])
            lines.append(current)
            current = [ti]
    current.sort(key=lambda t: t["x"])
    lines.append(current)
    return lines


def _is_page_number(cell: dict) -> bool:
    return cell["x"] >= _PAGE_NUMBER_X_MIN and cell["text"].strip().isdigit()


def _extract_page_number(line: list[dict]) -> Optional[int]:
    for c in reversed(line):
        if _is_page_number(c):
            return int(c["text"].strip())
    return None


def _line_text_excluding_page(line: list[dict]) -> str:
    return " ".join(c["text"] for c in line if not _is_page_number(c)).strip()


def _starts_with_number(text: str) -> Optional[str]:
    """Return the leading 'N.' if present, else None."""
    m = re.match(r"^(\d+)\.$", text.strip())
    return m.group(1) if m else None


_ABBREV_STOPWORDS = {"director", "acting", "chief", "the", "of", "and", "officer", "officers"}


def _section_code(name: str) -> str:
    """Return the canonical short code for a section heading.

    Known top-level sections (Documents for Sealing, etc.) get their fixed
    code from `_TOP_LEVEL_SECTIONS`; everything else gets a deterministic
    abbreviation built from the first letters of meaningful words.
    """
    cleaned = re.sub(r"[&]", "", name).strip()
    lower = cleaned.lower()
    if lower in _TOP_LEVEL_SECTIONS and _TOP_LEVEL_SECTIONS[lower]:
        return _TOP_LEVEL_SECTIONS[lower]  # type: ignore[return-value]

    words = [w for w in cleaned.split() if w.lower() not in _ABBREV_STOPWORDS and len(w) > 1]
    if not words:
        return "D"
    if len(words) >= 2:
        return "D" + words[0][0].upper() + words[1][0].upper()
    return "D" + words[0][0].upper()


def _clean_title(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip(" .")


# ---------------------------------------------------------------------------
# Agenda extraction
# ---------------------------------------------------------------------------

def extract_agenda_items(meeting_id: int, pdf_path: Path) -> list[AgendaItem]:
    """Parse a Maroondah agenda PDF using LiteParse spatial output."""
    try:
        data = run_liteparse(pdf_path)
    except Exception as exc:
        log.error("LiteParse failed on %s: %s", pdf_path, exc)
        return []

    oob_pages = [p for p in data["pages"] if "ORDER OF BUSINESS" in p["text"].upper()]
    if not oob_pages:
        log.warning("No ORDER OF BUSINESS page found in %s", pdf_path.name)
        return []

    items = _parse_oob_pages(meeting_id, oob_pages)
    if items:
        _enrich_item_text(items, data)
    log.info("LiteParse extracted %d agenda items from %s", len(items), pdf_path.name)
    return items


def _parse_oob_pages(meeting_id: int, pages: list[dict]) -> list[AgendaItem]:
    items: list[AgendaItem] = []
    seen: set[str] = set()
    current_director = ""
    current_section_code: str | None = None

    # Flatten all pages into a single sequence of y-lines
    all_lines: list[list[dict]] = []
    for page in pages:
        all_lines.extend(_group_into_lines(page["textItems"]))

    i = 0
    while i < len(all_lines):
        line = all_lines[i]
        first = line[0]
        text = _line_text_excluding_page(line)

        if not text or "COUNCIL MEETING" in text.upper():
            i += 1
            continue

        # Top-level numbered item ("1.", "2.", ...): may start a section
        if first["x"] < _TOP_LEVEL_NUMBER_X_MAX and _starts_with_number(first["text"]):
            title = _clean_title(text[len(first["text"]):])
            lower = title.lower()
            if lower in _TOP_LEVEL_SECTIONS:
                current_section_code = _TOP_LEVEL_SECTIONS[lower]
                current_director = ""
            i += 1
            continue

        # Section heading: at x≈100 column, no leading number
        # ("Director Assets & Leisure", "Chief Financial Officer")
        # Always resets current_section_code — Director sections can appear
        # after Documents/Motions blocks (e.g. In-Camera Director sections).
        if (
            _SECTION_X_MIN <= first["x"] < _SECTION_X_MAX
            and not _starts_with_number(first["text"])
            and len(text) > 4
        ):
            current_director = text
            current_section_code = None
            i += 1
            continue

        # Sub-item within a Director / section block: "N." at section column
        if (
            _SECTION_X_MIN <= first["x"] < _SECTION_X_MAX
            and _starts_with_number(first["text"])
            and (current_director or current_section_code is not None)
        ):
            sub_num = _starts_with_number(first["text"])
            title = _clean_title(text[len(first["text"]):])
            page_no = _extract_page_number(line)

            # Absorb wrapped continuation lines (text at x≥120, no number)
            j = i + 1
            while j < len(all_lines):
                nxt = all_lines[j]
                nxt_first = nxt[0]
                if (
                    nxt_first["x"] >= _SUBITEM_TITLE_X_MIN
                    and not _starts_with_number(nxt_first["text"])
                ):
                    cont_text = _line_text_excluding_page(nxt)
                    if cont_text:
                        title = _clean_title(title + " " + cont_text)
                    if page_no is None:
                        page_no = _extract_page_number(nxt)
                    j += 1
                else:
                    break

            if not _should_skip(title) and title.lower() not in seen:
                seen.add(title.lower())
                code = current_section_code or _section_code(current_director)
                items.append(AgendaItem(
                    meeting_id=meeting_id,
                    item_no=f"{code}.{sub_num}",
                    title=title,
                    page_start=page_no,
                ))
            i = j
            continue

        i += 1

    return items


def _should_skip(title: str) -> bool:
    low = title.lower()
    return (
        low in _SKIP_TITLES
        or any(low.startswith(s) for s in _SKIP_TITLES)
        or len(title) <= 4
    )


def _enrich_item_text(items: list[AgendaItem], data: dict) -> None:
    """Populate extracted_text on each item using its page_start/end."""
    pages = data["pages"]
    total = len(pages)
    page_items = [it for it in items if it.page_start is not None]
    page_items.sort(key=lambda it: it.page_start)

    for i, item in enumerate(page_items):
        start_idx = item.page_start - 1
        if start_idx < 0 or start_idx >= total:
            continue
        if i + 1 < len(page_items):
            end_idx = min(page_items[i + 1].page_start - 1, total)
        else:
            end_idx = min(start_idx + 5, total)
        end_idx = max(end_idx, start_idx + 1)
        item.page_end = end_idx
        chunks = [pages[j].get("text", "") for j in range(start_idx, end_idx)]
        item.extracted_text = "\n".join(chunks)[:8000]


# ---------------------------------------------------------------------------
# Attachment extraction
# ---------------------------------------------------------------------------

def extract_attachment_items(meeting_id: int, pdf_path: Path, max_pages_per_att: int = 4) -> list[AgendaItem]:
    """Parse the attachments PDF index using LiteParse spatial output."""
    try:
        data = run_liteparse(pdf_path)
    except Exception as exc:
        log.error("LiteParse failed on %s: %s", pdf_path, exc)
        return []

    pages = data["pages"]
    total_pages = len(pages)

    # Find the index page — has "ATTACHMENTS" header AND "Attachment N:" entries
    index_page = None
    for p in pages[:5]:
        text_upper = p["text"].upper()
        if "ATTACHMENTS" in text_upper and re.search(r"Attachment\s+\d+:", p["text"], re.IGNORECASE):
            index_page = p
            break

    if index_page is None:
        log.warning("No attachment index page found in %s", pdf_path.name)
        return []

    raw_entries = _parse_attachment_index(index_page)

    # Compute end pages
    for i, entry in enumerate(raw_entries):
        if entry["page_start"] is None:
            continue
        if i + 1 < len(raw_entries) and raw_entries[i + 1]["page_start"]:
            entry["page_end"] = min(raw_entries[i + 1]["page_start"] - 1, total_pages)
        else:
            entry["page_end"] = total_pages

    items: list[AgendaItem] = []
    for entry in raw_entries:
        if entry["page_start"] is None:
            continue
        start_idx = entry["page_start"] - 1
        end_idx = min(entry.get("page_end", start_idx + max_pages_per_att), total_pages)
        preview_end = min(start_idx + max_pages_per_att, end_idx)
        chunks = [pages[j].get("text", "") for j in range(start_idx, preview_end)]
        items.append(AgendaItem(
            meeting_id=meeting_id,
            item_no=f"ATT.{entry['director_abbrev']}{entry['agenda_item_no']}.{entry['att_no']}",
            title=entry["title"],
            page_start=entry["page_start"],
            page_end=end_idx,
            extracted_text="\n".join(chunks)[:8000],
        ))

    log.info("LiteParse extracted %d attachment items from %s", len(items), pdf_path.name)
    return items


def _parse_attachment_index(page: dict) -> list[dict]:
    """Extract attachment entries from the spatial layout of the index page.

    Layout (x-coordinate buckets observed on Maroondah ATT PDFs):
        x≈64   : section heading (UPPERCASE) e.g. 'DIRECTOR ASSETS & LEISURE'
        x≈78   : top-level item number e.g. '2.'
        x≈106  : item title or 'Attachment N:' label
        x≈191  : attachment title text
        x≥480  : page number (right-aligned)
    """
    entries: list[dict] = []
    current_section_code = ""
    current_agenda_item_no = "0"

    lines = _group_into_lines(page["textItems"])
    i = 0
    while i < len(lines):
        line = lines[i]
        first = line[0]
        text = _line_text_excluding_page(line)
        first_x = first["x"]

        # Section heading at x≈64, all caps
        if first_x < 75 and not _starts_with_number(first["text"]):
            # Use full line text (excluding page nums) as section name
            if text.isupper() and len(text) > 4:
                current_section_code = _section_code(text)
            i += 1
            continue

        # Top-level item number "N." at x≈78 (no Attachment label on this line)
        if 75 <= first_x < 95 and _starts_with_number(first["text"]):
            # The rest of the line is the item title, stash item number
            current_agenda_item_no = _starts_with_number(first["text"])
            i += 1
            continue

        # "Attachment N:" line at x≈106
        att_label_match = re.match(r"Attachment\s+(\d+):\s*$", first["text"], re.IGNORECASE)
        if att_label_match and first_x >= 95:
            att_no = att_label_match.group(1)
            # Attachment title = remaining cells on this line (sans page no)
            title_cells = [c for c in line[1:] if not _is_page_number(c)]
            title = _clean_title(" ".join(c["text"] for c in title_cells))
            page_no = _extract_page_number(line)
            # If page number missing, look at the next y-line — title may have wrapped
            j = i + 1
            while page_no is None and j < len(lines):
                next_line = lines[j]
                # A new "Attachment N:" or section heading ends the wrap
                first2 = next_line[0]
                if (
                    re.match(r"Attachment\s+\d+:", first2["text"], re.IGNORECASE)
                    or (first2["x"] < 75 and not _starts_with_number(first2["text"]))
                    or _starts_with_number(first2["text"])
                ):
                    break
                # Append continuation text + check for page no
                page_no = _extract_page_number(next_line)
                cont_text = " ".join(c["text"] for c in next_line if not _is_page_number(c))
                # Strip any dot-leader run
                cont_text = re.sub(r"\.{2,}", "", cont_text).strip()
                if cont_text:
                    title = _clean_title(title + " " + cont_text)
                j += 1
            # Strip dot-leader runs
            title = re.sub(r"\.{2,}", "", title).strip(" .")
            entries.append({
                "director_abbrev": current_section_code,
                "agenda_item_no": current_agenda_item_no,
                "att_no": att_no,
                "title": title,
                "page_start": page_no,
            })
            i = j if j > i + 1 else i + 1
            continue

        i += 1

    return entries
