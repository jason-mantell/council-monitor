"""Shared dataclasses for the council-monitor pipeline."""

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional


@dataclass
class Meeting:
    id: int
    date: date
    meeting_type: str          # "ORD" | "STA"
    agenda_url: str
    minutes_url: Optional[str] = None
    attachments_url: Optional[str] = None
    processed_at: Optional[datetime] = None
    digest_path: Optional[str] = None

    @property
    def type_label(self) -> str:
        return {"ORD": "Ordinary Council", "STA": "Statutory"}.get(self.meeting_type, self.meeting_type)

    @property
    def date_str(self) -> str:
        return self.date.strftime("%Y-%m-%d")


@dataclass
class AgendaItem:
    meeting_id: int
    item_no: str
    title: str
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    extracted_text: Optional[str] = None
    score: float = 0.0
    score_reason: str = ""
    summary: Optional[str] = None
    decisions: list[str] = field(default_factory=list)
    locations: list[str] = field(default_factory=list)
    rating: str = ""          # "High" | "Medium" | "Low"
    doc_type: str = "agenda"  # "agenda" | "attachment" | "minutes"


@dataclass
class DigestResult:
    meeting: Meeting
    items_reviewed: int
    high_interest: list[AgendaItem]
    skipped: list[AgendaItem]
    executive_summary: str
    generated_at: datetime = field(default_factory=datetime.now)
    doc_type: str = "agenda"  # "agenda" | "minutes"
