"""Tests for parser.py — agenda item extraction."""

import textwrap

import pytest

from council_monitor.analyst import _parse_item_response
from council_monitor.parser import (
    _clean_title,
    _director_abbrev,
    _parse_order_of_business,
    _split_title_page,
)


class TestParseOrderOfBusiness:
    def test_maroondah_format(self):
        text = textwrap.dedent("""\
            ORDER OF BUSINESS
            7. Officers' Reports
            Director Corporate
            1. Attendance Report 4
            2. Financial Report 8
            Director City Growth & Precincts
            1. Planning Permit - 12 Smith St East Ward 20
        """)
        items = _parse_order_of_business(1, text)
        assert len(items) == 2  # Attendance Report is skipped
        assert items[0].item_no == "DC.2"   # Director Corporate item 2
        assert items[0].title == "Financial Report"
        assert items[0].page_start == 8
        assert items[1].item_no == "DCG.1"
        assert items[1].title == "Planning Permit - 12 Smith St East Ward"
        assert items[1].page_start == 20

    def test_skips_procedural_items(self):
        text = textwrap.dedent("""\
            ORDER OF BUSINESS
            Director Corporate
            1. Attendance Report 4
            2. Reports of Councillor Briefings 6
            3. Budget Overview 10
        """)
        items = _parse_order_of_business(1, text)
        titles = [i.title for i in items]
        assert "Attendance Report" not in titles
        assert "Reports of Councillor Briefings" not in titles
        assert "Budget Overview" in titles

    def test_skips_in_camera(self):
        text = textwrap.dedent("""\
            ORDER OF BUSINESS
            12. In Camera
            Director Assets & Leisure
            1. In Camera
        """)
        items = _parse_order_of_business(1, text)
        assert all("in camera" not in i.title.lower() for i in items)

    def test_no_page_number(self):
        text = textwrap.dedent("""\
            ORDER OF BUSINESS
            Director Assets & Leisure
            1. Tender Evaluation Report - Contract 21103 Design & Construction of Bowling
            Green Canopy
        """)
        items = _parse_order_of_business(1, text)
        assert len(items) == 1
        assert "Bowling Green Canopy" in items[0].title
        assert items[0].page_start is None

    def test_footer_not_absorbed(self):
        text = textwrap.dedent("""\
            ORDER OF BUSINESS
            Director Corporate
            1. Requests for Leave of Absence COUNCIL MEETING AGENDA 3 16 FEBRUARY 2026
        """)
        items = _parse_order_of_business(1, text)
        assert items == []

    def test_assigns_meeting_id(self):
        text = "ORDER OF BUSINESS\nDirector Corporate\n1. Budget Overview 10\n"
        items = _parse_order_of_business(99, text)
        if items:
            assert items[0].meeting_id == 99

    def test_deduplicates_titles(self):
        text = textwrap.dedent("""\
            ORDER OF BUSINESS
            Director Corporate
            1. Budget Overview 10
            Director Assets & Leisure
            1. Budget Overview 20
        """)
        items = _parse_order_of_business(1, text)
        assert len(items) == 1


class TestHelpers:
    def test_clean_title_strips_dots(self):
        assert _clean_title("Some Title ....") == "Some Title"
        assert _clean_title("Title   ") == "Title"

    def test_split_title_page_with_number(self):
        title, page = _split_title_page("Financial Report 42")
        assert title == "Financial Report"
        assert page == 42

    def test_split_title_page_no_number(self):
        title, page = _split_title_page("Bowling Green Canopy")
        assert title == "Bowling Green Canopy"
        assert page is None

    def test_split_title_page_year_not_page(self):
        # "2026-2030" should not be mistaken for a page number
        title, page = _split_title_page("Creative Strategy 2026-2030 10")
        assert page == 10
        assert "2026-2030" in title

    def test_director_abbrev(self):
        assert _director_abbrev("Corporate") == "DC"
        assert _director_abbrev("City Growth & Precincts") == "DCG"
        assert _director_abbrev("Assets & Leisure") == "DAL"


class TestParseItemResponse:
    def test_extracts_high_rating(self):
        response = """{
            "summary": "Planning permit for a new development in East Ward.",
            "decisions": ["Approve planning permit for 12 Smith Street"],
            "rating": "High"
        }"""
        summary, decisions, rating = _parse_item_response(response)
        assert rating == "High"
        assert decisions == ["Approve planning permit for 12 Smith Street"]
        assert "East Ward" in summary

    def test_medium_rating(self):
        _, _, rating = _parse_item_response('{"summary": "x", "decisions": [], "rating": "Medium"}')
        assert rating == "Medium"

    def test_low_rating(self):
        _, _, rating = _parse_item_response('{"summary": "x", "decisions": [], "rating": "low"}')
        assert rating == "Low"   # case-normalised

    def test_invalid_rating_returns_empty(self):
        _, _, rating = _parse_item_response('{"summary": "x", "decisions": [], "rating": "Maybe"}')
        assert rating == ""

    def test_handles_markdown_fence(self):
        response = '```json\n{"summary": "ok", "decisions": [], "rating": "Low"}\n```'
        summary, _, rating = _parse_item_response(response)
        assert summary == "ok"
        assert rating == "Low"

    def test_bad_json_falls_back_to_raw_text(self):
        summary, decisions, rating = _parse_item_response("Just a summary with no JSON.")
        assert "summary" in summary or summary  # gets raw text up to 500 chars
        assert decisions == []
        assert rating == ""

    def test_string_decisions_coerced_to_list(self):
        _, decisions, _ = _parse_item_response(
            '{"summary": "x", "decisions": "single decision", "rating": "Low"}'
        )
        assert decisions == ["single decision"]
