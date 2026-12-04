"""Tests for classifier.py — keyword fallback and JSON parsing."""

import pytest

from council_monitor.classifier import Classifier
from council_monitor.models import AgendaItem

KEYWORDS = ["east ward", "north precinct", "planning permit", "rates", "infrastructure"]
TOPICS = ["planning and environment", "finance"]


def _make_classifier(**kwargs) -> Classifier:
    defaults = dict(
        backend="ollama",
        keywords=KEYWORDS,
        topics=TOPICS,
        fallback_to_keywords=True,
        ollama_url="http://localhost:11434/v1/chat/completions",
        ollama_model="llama3.2",
    )
    defaults.update(kwargs)
    return Classifier(**defaults)


def _item(title: str, text: str = "") -> AgendaItem:
    return AgendaItem(meeting_id=1, item_no="5.1", title=title, extracted_text=text)


class TestKeywordFallback:
    def setup_method(self):
        self.clf = _make_classifier()

    def test_keyword_hit_scores_above_zero(self):
        score, reason = self.clf._keyword_score("Planning Permit - East Ward", "")
        assert score > 0.0
        assert "east ward" in reason.lower() or "planning permit" in reason.lower()

    def test_no_hit_scores_zero(self):
        score, reason = self.clf._keyword_score("Councillor Report", "")
        assert score == 0.0

    def test_multiple_hits_increase_score(self):
        score1, _ = self.clf._keyword_score("East Ward", "")
        score2, _ = self.clf._keyword_score("East Ward North Precinct Infrastructure", "")
        assert score2 > score1

    def test_score_capped_at_one(self):
        title = " ".join(KEYWORDS)
        score, _ = self.clf._keyword_score(title, title)
        assert score <= 1.0

    def test_topic_match_scores(self):
        score, reason = self.clf._keyword_score("Annual Finance Report", "finance review")
        assert score > 0.0

    def teardown_method(self):
        self.clf.close()


class TestJsonParsing:
    def setup_method(self):
        self.clf = _make_classifier()

    def test_plain_json(self):
        result = self.clf._parse_json_response('{"score": 0.7, "reason": "keyword match"}')
        assert result["score"] == 0.7

    def test_markdown_fenced(self):
        result = self.clf._parse_json_response('```json\n{"score": 0.5, "reason": "ok"}\n```')
        assert result["score"] == 0.5

    def test_json_with_surrounding_text(self):
        result = self.clf._parse_json_response('Here is the result: {"score": 0.3, "reason": "low"}')
        assert result["score"] == 0.3

    def teardown_method(self):
        self.clf.close()


class TestScoreItem:
    def test_fallback_used_when_ollama_unavailable(self):
        clf = _make_classifier(
            ollama_url="http://127.0.0.1:1/never-reachable",
            fallback_to_keywords=True,
        )
        item = _item("East Ward Planning Permit Review")
        result = clf.score_item(item)
        assert result.score > 0.0
        assert "fallback" in result.score_reason.lower()
        clf.close()

    def test_raises_when_fallback_disabled_and_ollama_down(self):
        clf = _make_classifier(
            ollama_url="http://127.0.0.1:1/never-reachable",
            fallback_to_keywords=False,
        )
        item = _item("Any item")
        with pytest.raises(Exception):
            clf.score_item(item)
        clf.close()
