"""Interest scoring with three backends: Claude (Haiku), local Ollama, or pure keywords."""

import json
import logging
import re
from typing import Any

import httpx

from .claude_cli import call_claude
from .models import AgendaItem

log = logging.getLogger(__name__)

VALID_BACKENDS = ("claude", "ollama", "keywords")

_CLASSIFIER_SYSTEM = (
    "You are a relevance classifier for Australian local government meeting agendas. "
    "Return only a JSON object: {\"score\": 0.0-1.0, \"reason\": \"one line\"}. "
    "Do not explain. Do not add any other text."
)

_CLASSIFIER_USER = """\
Agenda item: {title}

{description}

Keywords of interest: {keywords}
Topics of interest: {topics}

Score how relevant this item is to a resident interested in the above keywords and topics.\
"""


class Classifier:
    def __init__(
        self,
        backend: str,
        keywords: list[str],
        topics: list[str],
        fallback_to_keywords: bool = True,
        claude_model: str = "claude-haiku-4-5",
        ollama_url: str = "http://localhost:11434/v1/chat/completions",
        ollama_model: str = "llama3.2",
        ollama_timeout: float = 120.0,
    ):
        if backend not in VALID_BACKENDS:
            raise ValueError(f"backend must be one of {VALID_BACKENDS}, got {backend!r}")
        self.backend = backend
        self.fallback_to_keywords = fallback_to_keywords
        self.keywords = [k.lower() for k in keywords]
        self.topics = [t.lower() for t in topics]
        self.claude_model = claude_model
        self.ollama_url = ollama_url
        self.ollama_model = ollama_model
        self._http = httpx.Client(timeout=ollama_timeout) if backend == "ollama" else None

    def score_item(self, item: AgendaItem) -> AgendaItem:
        """Assign score and reason to item in place; returns the item."""
        description = item.extracted_text or ""

        if self.backend == "keywords":
            item.score, item.score_reason = self._keyword_score(item.title, description)
            return item

        try:
            if self.backend == "claude":
                item.score, item.score_reason = self._claude_score(item.title, description)
            else:
                item.score, item.score_reason = self._ollama_score(item.title, description)
        except Exception as exc:
            if self.fallback_to_keywords:
                log.warning("%s backend unavailable (%s) — using keyword fallback", self.backend, exc)
                score, reason = self._keyword_score(item.title, description)
                item.score = score
                item.score_reason = reason + " [keyword fallback]"
            else:
                raise
        return item

    def score_items(self, items: list[AgendaItem]) -> list[AgendaItem]:
        for item in items:
            self.score_item(item)
        return sorted(items, key=lambda i: i.score, reverse=True)

    def _build_user_msg(self, title: str, description: str) -> str:
        return _CLASSIFIER_USER.format(
            title=title,
            description=description[:1000] if description else "(no description)",
            keywords=", ".join(self.keywords[:20]),
            topics=", ".join(self.topics),
        )

    def _claude_score(self, title: str, description: str) -> tuple[float, str]:
        user_msg = self._build_user_msg(title, description)
        content = call_claude(_CLASSIFIER_SYSTEM, user_msg, self.claude_model, timeout=60.0)
        return self._parse_score(content)

    def _ollama_score(self, title: str, description: str) -> tuple[float, str]:
        user_msg = self._build_user_msg(title, description)
        payload = {
            "model": self.ollama_model,
            "messages": [
                {"role": "system", "content": _CLASSIFIER_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "stream": False,
        }
        resp = self._http.post(self.ollama_url, json=payload)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"].strip()
        return self._parse_score(content)

    def _parse_score(self, content: str) -> tuple[float, str]:
        data = self._parse_json_response(content)
        score = float(data.get("score", 0.0))
        reason = str(data.get("reason", ""))
        return max(0.0, min(1.0, score)), reason

    def _parse_json_response(self, text: str) -> dict[str, Any]:
        # Strip markdown code fences if present
        text = re.sub(r"```(?:json)?|```", "", text).strip()
        # Try to extract first JSON object
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            return json.loads(m.group(0))
        return json.loads(text)

    def _keyword_score(self, title: str, description: str) -> tuple[float, str]:
        combined = (title + " " + description).lower()
        hits = [k for k in self.keywords if k in combined]
        topic_hits = [t for t in self.topics if t in combined]

        if not hits and not topic_hits:
            return 0.0, "no keyword matches"

        # Score: 0.3 base per keyword hit, 0.2 per topic hit, capped at 1.0
        score = min(1.0, len(hits) * 0.3 + len(topic_hits) * 0.2)
        matched = ", ".join(hits[:3] + topic_hits[:2])
        return score, f"matched: {matched}"

    def close(self) -> None:
        if self._http is not None:
            self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
