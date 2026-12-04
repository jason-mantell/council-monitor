"""Email notifications via Gmail SMTP (built-in smtplib, zero extra dependencies)."""

from __future__ import annotations

import html
import logging
import os
import smtplib
from email.message import EmailMessage
from typing import Optional

from .models import DigestResult

log = logging.getLogger(__name__)

GMAIL_SMTP_HOST = "smtp.gmail.com"
GMAIL_SMTP_PORT = 465


def build_email_subject(result: DigestResult) -> str:
    kind = "Minutes & Outcomes" if result.doc_type == "minutes" else "Agenda Preview"
    date_label = result.meeting.date.strftime("%d %b %Y")
    return f"[Maroondah Council] {result.meeting.type_label} {kind} — {date_label}"


def render_email_plain(result: DigestResult) -> str:
    kind = "Minutes & Outcomes" if result.doc_type == "minutes" else "Agenda Preview"
    lines = [
        f"{result.meeting.type_label} ({kind}) — {result.meeting.date.strftime('%d %B %Y')}",
        "=" * 64,
        "",
        "EXECUTIVE SUMMARY",
        result.executive_summary,
        "",
    ]

    if result.high_interest:
        lines.append("KEY OUTCOMES" if result.doc_type == "minutes" else "KEY ITEMS")
        lines.append("-" * 64)
        for item in result.high_interest:
            tag = f" [{item.rating}]" if item.rating else ""
            lines.append(f"\n{item.item_no}. {item.title}{tag} (score {item.score:.2f})")
            if item.summary:
                lines.append(f"  {item.summary}")
            for d in item.decisions:
                lines.append(f"  - {d}")
        lines.append("")

    if result.skipped:
        lines.append(f"Other items reviewed: {len(result.skipped)}")
        for item in result.skipped[:15]:
            lines.append(f"  • {item.item_no} {item.title}")
        lines.append("")

    lines.append("SOURCES")
    lines.append(f"  Agenda: {result.meeting.agenda_url}")
    if result.meeting.minutes_url:
        lines.append(f"  Minutes: {result.meeting.minutes_url}")
    if result.meeting.attachments_url:
        lines.append(f"  Attachments: {result.meeting.attachments_url}")

    return "\n".join(lines)


def render_email_html(result: DigestResult) -> str:
    esc = html.escape
    is_minutes = result.doc_type == "minutes"
    kind = "Minutes &amp; Outcomes" if is_minutes else "Agenda Preview"
    badge_bg = "#14532d" if is_minutes else "#1e3a8a"

    summary_paras = "".join(
        f"<p style='margin:0 0 12px;line-height:1.6;color:#1f2937;'>{esc(p.strip())}</p>"
        for p in result.executive_summary.split("\n\n")
        if p.strip()
    )

    items_html = []
    rating_colors = {
        "High": ("#991b1b", "#fee2e2"),
        "Medium": ("#92400e", "#fef3c7"),
        "Low": ("#374151", "#f3f4f6"),
    }
    for item in result.high_interest:
        fg, bg = rating_colors.get(item.rating, ("#374151", "#f3f4f6"))
        badge = (
            f"<span style='display:inline-block;padding:2px 8px;border-radius:999px;"
            f"font-size:12px;font-weight:600;color:{fg};background:{bg};margin-left:8px;'>"
            f"{esc(item.rating)}</span>"
            if item.rating
            else ""
        )
        decisions_html = ""
        if item.decisions:
            bullets = "".join(f"<li style='margin:4px 0;'>{esc(d)}</li>" for d in item.decisions)
            decisions_html = f"<ul style='margin:8px 0 0;padding-left:20px;color:#374151;'>{bullets}</ul>"

        items_html.append(
            f"<div style='border:1px solid #e5e7eb;border-radius:8px;padding:14px 16px;margin:0 0 12px;background:#ffffff;'>"
            f"<div style='font-size:15px;font-weight:600;color:#111827;margin-bottom:6px;'>"
            f"{esc(item.item_no)}. {esc(item.title)}{badge}</div>"
            f"<p style='margin:0;line-height:1.5;color:#374151;font-size:14px;'>{esc(item.summary or '')}</p>"
            f"{decisions_html}"
            f"</div>"
        )

    skipped_html = ""
    if result.skipped:
        rows = "".join(
            f"<li style='margin:3px 0;color:#4b5563;font-size:13px;'>"
            f"<strong>{esc(i.item_no)}</strong> {esc(i.title)}</li>"
            for i in result.skipped
        )
        skipped_html = (
            f"<h3 style='font-size:14px;color:#4b5563;margin:20px 0 8px;text-transform:uppercase;letter-spacing:0.04em;'>"
            f"Other Items ({len(result.skipped)})</h3>"
            f"<ul style='margin:0;padding-left:20px;'>{rows}</ul>"
        )

    source_links = [f"<a href='{esc(result.meeting.agenda_url)}' style='color:#1d4ed8;'>Agenda PDF</a>"]
    if result.meeting.minutes_url:
        source_links.append(f"<a href='{esc(result.meeting.minutes_url)}' style='color:#1d4ed8;'>Minutes PDF</a>")
    if result.meeting.attachments_url:
        source_links.append(
            f"<a href='{esc(result.meeting.attachments_url)}' style='color:#1d4ed8;'>Attachments PDF</a>"
        )

    section_title = "Key Outcomes" if is_minutes else "Key Items"
    return f"""\
<!doctype html>
<html>
<body style="margin:0;padding:20px;background:#f9fafb;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;">
  <div style="max-width:680px;margin:0 auto;background:#ffffff;border:1px solid #e5e7eb;border-radius:10px;overflow:hidden;">
    <div style="background:{badge_bg};color:#ffffff;padding:18px 24px;">
      <div style="font-size:12px;text-transform:uppercase;letter-spacing:0.06em;opacity:0.85;">Maroondah City Council · {kind}</div>
      <div style="font-size:20px;font-weight:700;margin-top:4px;">{esc(result.meeting.type_label)} — {esc(result.meeting.date.strftime('%d %B %Y'))}</div>
    </div>
    <div style="padding:22px 24px;">
      <h2 style="font-size:15px;color:#111827;margin:0 0 10px;text-transform:uppercase;letter-spacing:0.04em;">Executive Summary</h2>
      {summary_paras}
      <h2 style="font-size:15px;color:#111827;margin:22px 0 12px;text-transform:uppercase;letter-spacing:0.04em;">{section_title} ({len(result.high_interest)})</h2>
      {"".join(items_html) or "<p style='color:#6b7280;'>No high-interest items flagged.</p>"}
      {skipped_html}
      <div style="margin-top:24px;padding-top:14px;border-top:1px solid #e5e7eb;font-size:13px;color:#6b7280;">
        Sources: {" &nbsp;·&nbsp; ".join(source_links)}
      </div>
    </div>
  </div>
</body>
</html>
"""


def _resolve_gmail_credentials() -> tuple[Optional[str], Optional[str], Optional[str]]:
    sender = os.environ.get("GMAIL_ADDRESS", "").strip() or None
    password = os.environ.get("GMAIL_APP_PASSWORD", "").strip() or None
    recipient = os.environ.get("NOTIFY_TO", "").strip() or sender
    return sender, password, recipient


def send_digest_email(result: DigestResult) -> bool:
    """Send a digest email via Gmail SMTP. Returns True if sent, False if unconfigured."""
    sender, password, recipient = _resolve_gmail_credentials()
    if not sender or not password:
        log.info("Gmail SMTP credentials not configured (GMAIL_ADDRESS / GMAIL_APP_PASSWORD) — skipping email.")
        return False

    msg = EmailMessage()
    msg["Subject"] = build_email_subject(result)
    msg["From"] = f"Council Monitor <{sender}>"
    msg["To"] = recipient
    msg.set_content(render_email_plain(result))
    msg.add_alternative(render_email_html(result), subtype="html")

    with smtplib.SMTP_SSL(GMAIL_SMTP_HOST, GMAIL_SMTP_PORT, timeout=30) as smtp:
        smtp.login(sender, password)
        smtp.send_message(msg)

    log.info("Sent email notification to %s (%s)", recipient, msg["Subject"])
    return True


def send_test_email() -> bool:
    """Send a short test email to verify Gmail SMTP credentials."""
    sender, password, recipient = _resolve_gmail_credentials()
    if not sender or not password:
        raise RuntimeError("Set GMAIL_ADDRESS and GMAIL_APP_PASSWORD in .env or environment first.")

    msg = EmailMessage()
    msg["Subject"] = "[Maroondah Council] Council Monitor test email"
    msg["From"] = f"Council Monitor <{sender}>"
    msg["To"] = recipient
    msg.set_content(
        "Your council-monitor Gmail SMTP notification is working.\n\n"
        "You will receive digests here whenever new Maroondah City Council agendas or minutes are published."
    )

    with smtplib.SMTP_SSL(GMAIL_SMTP_HOST, GMAIL_SMTP_PORT, timeout=30) as smtp:
        smtp.login(sender, password)
        smtp.send_message(msg)
    return True
