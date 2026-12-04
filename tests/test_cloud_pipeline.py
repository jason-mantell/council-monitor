"""Tests for batched analysis, minutes parsing, SQLite migration/idempotency, notifier, and CLI."""

import inspect
import json
import sqlite3
from datetime import date
from pathlib import Path

import pytest

from council_monitor.analyst import (
    Analyst,
    _parse_batch_response,
    _parse_minutes_response,
)
from council_monitor.cli import reprocess
from council_monitor.digest_writer import digest_stem, render_digest_markdown
from council_monitor.models import AgendaItem, DigestResult, Meeting
from council_monitor.notifier import build_email_subject, render_email_html, render_email_plain
from council_monitor.parser_minutes import clean_minutes_text
from council_monitor.state import StateDB, resolve_storage_backend


class _FakeLLM:
    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls: list[tuple[str, str, str]] = []

    def complete(self, system: str, user: str, model: str, *, json_mode: bool = False, timeout: float = 120.0) -> str:
        self.calls.append((system, user, model))
        if not self.responses:
            raise AssertionError("Unexpected extra LLM call")
        return self.responses.pop(0)

    def close(self) -> None:
        pass


def _sample_meeting() -> Meeting:
    return Meeting(
        id=3174,
        date=date(2026, 11, 23),
        meeting_type="ORD",
        agenda_url="https://maroondah.infocouncil.biz/Open/2026/11/ORD_23112026_AGN_3174.PDF",
        minutes_url="https://maroondah.infocouncil.biz/Open/2026/11/ORD_23112026_MIN_3174.PDF",
    )


class TestBatchedAnalyst:
    def test_parse_batch_response(self):
        payload = json.dumps({
            "items": [
                {
                    "item_no": "DCG.1",
                    "score": 0.9,
                    "score_reason": "Local planning permit",
                    "summary": "Permit for townhouses on Main Street.",
                    "decisions": ["Approve permit"],
                    "rating": "High",
                },
                {
                    "item_no": "DS.1",
                    "score": 0.1,
                    "score_reason": "Routine sealing",
                    "summary": "Administrative document sealing.",
                    "decisions": [],
                    "rating": "low",
                },
            ]
        })
        parsed = _parse_batch_response(f"```json\n{payload}\n```")
        assert parsed["DCG.1"]["score"] == 0.9
        assert parsed["DCG.1"]["rating"] == "High"
        assert parsed["DS.1"]["rating"] == "Low"

    def test_analyse_items_batched_falls_back_for_missing_item(self):
        items = [
            AgendaItem(meeting_id=1, item_no="1.1", title="Central Park", extracted_text="Park upgrade."),
            AgendaItem(meeting_id=1, item_no="1.2", title="Budget Review", extracted_text="Q1 financials."),
        ]
        # Batch response omits item 1.2 -> should trigger single-item fallback for 1.2 only
        batch_resp = json.dumps({
            "items": [{
                "item_no": "1.1",
                "score": 0.85,
                "score_reason": "Local park upgrade",
                "summary": "Upgrade to Central Park facilities.",
                "decisions": ["Fund upgrade"],
                "rating": "High",
            }]
        })
        single_resp = json.dumps({
            "summary": "Quarterly budget is on track.",
            "decisions": ["Note report"],
            "rating": "Medium",
            "score": 0.55,
            "score_reason": "Council budget",
        })
        fake = _FakeLLM([batch_resp, single_resp])
        analyst = Analyst("item-m", "digest-m", max_tokens_per_item=1000, llm_client=fake)
        scored = analyst.analyse_items_batched(items, keywords=["parks", "budget"], topics=["finance"])

        assert len(fake.calls) == 2
        assert scored[0].item_no == "1.1"
        assert scored[0].score == 0.85
        assert scored[1].item_no == "1.2"
        assert scored[1].score == 0.55
        assert scored[1].rating == "Medium"


class TestMinutesParsingAndSummary:
    def test_clean_minutes_strips_running_headers(self):
        pages = [
            "Council Meeting Minutes\nMonday 23 November 2026",
            "COUNCIL MEETING MINUTES 2 23 NOVEMBER 2026\nMOVED CR GORDON\nCARRIED",
        ]
        cleaned = clean_minutes_text(pages)
        assert "COUNCIL MEETING MINUTES 2 23 NOVEMBER 2026" not in cleaned
        assert "MOVED CR GORDON" in cleaned
        assert "[Page 2]" in cleaned

    def test_parse_minutes_response(self):
        resp = json.dumps({
            "executive_summary": "Council approved the Main Street parking changes.",
            "outcomes": [
                {
                    "item_no": "124/26",
                    "title": "Main Street Parking Review",
                    "score": 0.88,
                    "score_reason": "Local parking",
                    "rating": "High",
                    "summary": "Approved updated parking restrictions.",
                    "decisions": ["Carried unanimously"],
                }
            ],
        })
        summary, outcomes = _parse_minutes_response(resp, meeting_id=3174)
        assert "Main Street" in summary
        assert len(outcomes) == 1
        assert outcomes[0].doc_type == "minutes"
        assert outcomes[0].item_no == "124/26"
        assert outcomes[0].rating == "High"


class TestStateDB:
    def test_migrates_legacy_schema_and_tracks_agenda_and_minutes_separately(self, tmp_path: Path):
        db_path = tmp_path / "legacy.db"
        conn = sqlite3.connect(str(db_path))
        conn.executescript(
            """
            CREATE TABLE meetings (
                id INTEGER PRIMARY KEY,
                date TEXT NOT NULL,
                type TEXT NOT NULL,
                processed_at TEXT,
                digest_path TEXT
            );
            CREATE TABLE items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                meeting_id INTEGER NOT NULL,
                item_no TEXT NOT NULL,
                title TEXT NOT NULL,
                score REAL DEFAULT 0.0,
                summary TEXT
            );
            """
        )
        conn.commit()
        conn.close()

        meeting = _sample_meeting()
        with StateDB(db_path) as db:
            assert not db.is_agenda_seen(meeting.id)
            assert not db.is_minutes_seen(meeting.id)

            db.mark_seen(meeting, digest_path="/tmp/agenda.md")
            assert db.is_agenda_seen(meeting.id)
            assert not db.is_minutes_seen(meeting.id)

            db.mark_minutes_seen(meeting, digest_path="/tmp/minutes.md")
            assert db.is_minutes_seen(meeting.id)

            # save_items must be idempotent (no duplicate rows on re-run)
            items = [AgendaItem(meeting_id=meeting.id, item_no="DAL.1", title="Parking", score=0.8, rating="High")]
            db.save_items(items, doc_type="agenda")
            db.save_items(items, doc_type="agenda")
            assert len(db.get_items(meeting.id, doc_type="agenda")) == 1

            # minutes items stored separately from agenda items
            min_items = [AgendaItem(meeting_id=meeting.id, item_no="124/26", title="Parking carried", score=0.9)]
            db.save_items(min_items, doc_type="minutes")
            assert len(db.get_items(meeting.id, doc_type="agenda")) == 1
            assert len(db.get_items(meeting.id, doc_type="minutes")) == 1

    def test_resolve_storage_backend_auto(self, monkeypatch):
        monkeypatch.delenv("MONGODB_URI", raising=False)
        assert resolve_storage_backend({"storage": {"backend": "auto"}}) == "sqlite"
        monkeypatch.setenv("MONGODB_URI", "mongodb+srv://example")
        assert resolve_storage_backend({"storage": {"backend": "auto"}}) == "mongodb"


class TestDigestAndNotifier:
    def test_minutes_digest_and_email_rendering(self):
        meeting = _sample_meeting()
        item = AgendaItem(
            meeting_id=meeting.id,
            item_no="124/26",
            title="Main Street Parking <Amended>",
            score=0.88,
            rating="High",
            summary="Council resolved to trial 2P parking.",
            decisions=["Motion carried 8-1"],
            doc_type="minutes",
        )
        result = DigestResult(
            meeting=meeting,
            items_reviewed=1,
            high_interest=[item],
            skipped=[],
            executive_summary="Parking changes passed.\n\nWatch for Q2 review.",
            doc_type="minutes",
        )
        assert digest_stem(result).endswith("-minutes")
        md = render_digest_markdown(result)
        assert "Minutes & Outcomes" in md
        assert "doc_type: minutes" in md

        subj = build_email_subject(result)
        assert "Minutes & Outcomes" in subj
        plain = render_email_plain(result)
        assert "Motion carried 8-1" in plain
        html_body = render_email_html(result)
        assert "&lt;Amended&gt;" in html_body  # properly HTML-escaped
        assert "Minutes PDF" in html_body


def test_reprocess_command_has_parser_parameter():
    sig = inspect.signature(reprocess)
    assert "parser" in sig.parameters


def test_interest_env_overrides(monkeypatch, tmp_path: Path):
    from council_monitor.config import load_config

    monkeypatch.setenv("INTEREST_FOCUS", "North Ward residents")
    monkeypatch.setenv("INTEREST_KEYWORDS", "bike lanes, library, rates")
    monkeypatch.setenv("INTEREST_TOPICS", "transport, finance")

    cfg = load_config(tmp_path / "missing.toml")
    assert cfg["interests"]["focus_area"] == "North Ward residents"
    assert cfg["interests"]["keywords"] == ["bike lanes", "library", "rates"]
    assert cfg["interests"]["topics"] == ["transport", "finance"]


def test_liteparse_v2_snake_case_normalization():
    from council_monitor.parser_liteparse import _normalize_liteparse_output

    v2 = {"pages": [{"page": 1, "text": "hi", "text_items": [{"text": "hi", "x": 10, "y": 20}]}]}
    out = _normalize_liteparse_output(v2)
    assert out["pages"][0]["textItems"] == [{"text": "hi", "x": 10, "y": 20}]


class TestLocationsAndMapsLinks:
    def test_google_maps_url_appends_region_when_missing(self):
        from council_monitor.locations import google_maps_url

        url = google_maps_url("42 Main Street, East Ward")
        assert url.startswith("https://www.google.com/maps/search/?api=1&query=")
        assert "Maroondah" in url
        assert "42+Main+Street" in url

        url_with_vic = google_maps_url("Central Park, East Ward VIC")
        assert "Maroondah" not in url_with_vic

    def test_linkify_markdown_and_html_safely(self):
        from council_monitor.locations import linkify_locations_html, linkify_locations_markdown

        prose = "Council approved works at 42 Main Street & <script>Central Park</script>."
        locs = ["42 Main Street, East Ward", "Central Park"]

        md = linkify_locations_markdown(prose, locs)
        assert "[42 Main Street](https://www.google.com/maps/search/?api=1&query=" in md
        assert "[Central Park](https://www.google.com/maps/search/?api=1&query=" in md

        html_out = linkify_locations_html(prose, locs)
        assert "&lt;script&gt;" in html_out
        assert "<script>" not in html_out
        assert "<a href='https://www.google.com/maps/search/?api=1&amp;query=" in html_out
        assert ">42 Main Street</a>" in html_out

    def test_digest_and_email_include_map_links(self):
        meeting = _sample_meeting()
        item = AgendaItem(
            meeting_id=meeting.id,
            item_no="DAL.1",
            title="Main Street Parking",
            score=0.9,
            rating="High",
            summary="Proposed 2P parking on Main Street near Central Park.",
            decisions=["Trial parking along Main Street"],
            locations=["Main Street, East Ward", "Central Park"],
        )
        result = DigestResult(
            meeting=meeting,
            items_reviewed=1,
            high_interest=[item],
            skipped=[],
            executive_summary="Changes planned for Main Street.",
        )
        md = render_digest_markdown(result)
        assert "**Maps:**" in md
        assert "[Main Street](https://www.google.com/maps/search/" in md

        html_email = render_email_html(result)
        assert "&#128205; Main Street, East Ward" in html_email
        assert "https://www.google.com/maps/search/" in html_email

        plain_email = render_email_plain(result)
        assert "Map (Main Street, East Ward): https://www.google.com/maps/search/" in plain_email

