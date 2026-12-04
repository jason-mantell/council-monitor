"""Render and write DigestResult to Markdown (and a JSON sidecar)."""

import json
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

from .locations import google_maps_url, linkify_locations_markdown
from .models import DigestResult


def digest_stem(result: DigestResult) -> str:
    suffix = "minutes" if result.doc_type == "minutes" else "council"
    return f"{result.meeting.id}-{result.meeting.date_str}-{result.meeting.meeting_type.lower()}-{suffix}"


def render_digest_markdown(result: DigestResult) -> str:
    """Render a DigestResult to its canonical Markdown string."""
    generated_iso = result.generated_at.astimezone().isoformat(timespec="seconds")
    is_minutes = result.doc_type == "minutes"
    title_suffix = "Minutes & Outcomes" if is_minutes else "Agenda Preview"
    section_heading = "## Key Outcomes" if is_minutes else "## Key Items"
    decisions_label = "**Outcome / Resolutions:**" if is_minutes else "**Decisions / Proposals:**"

    all_locations: list[str] = []
    for item in result.high_interest:
        for loc in item.locations:
            if loc not in all_locations:
                all_locations.append(loc)

    lines = [
        "---",
        f"meeting_date: {result.meeting.date_str}",
        f"meeting_type: {result.meeting.type_label}",
        f"meeting_id: {result.meeting.id}",
        f"doc_type: {result.doc_type}",
        f"items_reviewed: {result.items_reviewed}",
        f"high_interest: {len(result.high_interest)}",
        f"generated: {generated_iso}",
        "---",
        "",
        f"# {result.meeting.type_label} ({title_suffix}) — {result.meeting.date.strftime('%d %B %Y')}",
        "",
        "## Executive Summary",
        "",
        linkify_locations_markdown(result.executive_summary, all_locations),
        "",
    ]

    if result.high_interest:
        lines += [section_heading, ""]
        for item in result.high_interest:
            meta = f"score {item.score:.2f}"
            if item.rating:
                meta += f" · {item.rating}"
            lines += [
                f"### {item.item_no}. {item.title}",
                "",
                f"*{meta}*",
                "",
            ]
            if item.summary:
                lines += [linkify_locations_markdown(item.summary, item.locations), ""]
            if item.decisions:
                lines += [decisions_label, ""]
                for d in item.decisions:
                    lines.append(f"- {linkify_locations_markdown(d, item.locations)}")
                lines.append("")
            if item.locations:
                loc_links = " · ".join(f"[{loc}]({google_maps_url(loc)})" for loc in item.locations)
                lines += [f"**Maps:** {loc_links}", ""]
            if item.page_start:
                lines += [f"*Pages {item.page_start}–{item.page_end or '?'}*", ""]

    if result.skipped:
        lines += ["## Other Items", ""]
        for item in result.skipped:
            summary_snippet = f" — {item.summary[:80]}..." if item.summary else ""
            lines.append(f"- **{item.item_no}** {item.title} *(score: {item.score:.2f})*{summary_snippet}")
        lines.append("")

    lines += [
        "## Source",
        "",
        f"- Agenda: [{result.meeting.agenda_url}]({result.meeting.agenda_url})",
    ]
    if result.meeting.minutes_url:
        lines.append(f"- Minutes: [{result.meeting.minutes_url}]({result.meeting.minutes_url})")
    if result.meeting.attachments_url:
        lines.append(f"- Attachments: [{result.meeting.attachments_url}]({result.meeting.attachments_url})")

    return "\n".join(lines)


def write_digest(result: DigestResult, digest_dir: Path) -> Path:
    digest_dir.mkdir(parents=True, exist_ok=True)
    out_path = digest_dir / f"{digest_stem(result)}.md"
    out_path.write_text(render_digest_markdown(result), encoding="utf-8")
    return out_path


def write_digest_json(result: DigestResult, digest_dir: Path) -> Path:
    """Write a structured JSON sidecar alongside the markdown digest.

    Intended as the canonical input for downstream consumers (social posters,
    feeds, dashboards) so they don't have to reverse-parse the markdown.
    """
    digest_dir.mkdir(parents=True, exist_ok=True)
    out_path = digest_dir / f"{digest_stem(result)}.json"

    payload = asdict(result)
    payload["meeting"]["type_label"] = result.meeting.type_label
    payload["meeting"]["date_str"] = result.meeting.date_str

    out_path.write_text(json.dumps(payload, default=_json_default, indent=2), encoding="utf-8")
    return out_path


def _json_default(value: Any) -> str:
    if isinstance(value, datetime):
        return value.astimezone().isoformat(timespec="seconds")
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
