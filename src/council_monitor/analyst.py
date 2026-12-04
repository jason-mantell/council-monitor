"""LLM analysis: batched single-pass scoring & item analysis, meeting digest, and minutes outcomes."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from typing import Optional

from .llm import ClaudeCLIClient, LLMClient
from .models import AgendaItem, DigestResult, Meeting

log = logging.getLogger(__name__)

_ITEM_SYSTEM = (
    "You are analysing a Maroondah City Council agenda item for {focus_area}. "
    "Return ONLY a JSON object with this exact shape: "
    '{"summary": "2-3 sentence plain-prose summary", '
    '"decisions": ["decision or proposal", "..."], '
    '"locations": ["specific street address, park, reserve, or venue with suburb e.g. Pitt Street, Ringwood"], '
    '"rating": "High" | "Medium" | "Low", '
    '"score": 0.0, '
    '"score_reason": "one short line"}. '
    "decisions is a list of short strings (use [] if none). "
    "locations is a list of specific physical places/addresses/parks/venues mentioned (use [] for council-wide or non-location items). "
    "score is a float from 0.0 to 1.0 reflecting relevance to the resident's interests. "
    "rating reflects relevance to {focus_area} based on the provided keywords and topics. "
    "Do not add any text outside the JSON. Do not use markdown."
)

_ITEM_USER = """\
Agenda item {number}: {title}

Resident interests:
- Focus area: {focus_area}
- Keywords: {keywords}
- Topics: {topics}

{text}\
"""

_BATCH_SYSTEM = (
    "You are analysing Maroondah City Council agenda items for {focus_area}. "
    "Return ONLY a JSON object with this exact shape:\n"
    '{"items": [\n'
    '  {\n'
    '    "item_no": "exact item_no string from input",\n'
    '    "score": 0.0,\n'
    '    "score_reason": "one short line explaining relevance",\n'
    '    "summary": "2-3 sentence plain-prose summary",\n'
    '    "decisions": ["decision or proposal", "..."],\n'
    '    "locations": ["specific street address, park, reserve, or venue with suburb"],\n'
    '    "rating": "High" | "Medium" | "Low"\n'
    '  }\n'
    ']}\n'
    "Rules:\n"
    "- Include EVERY item from the input exactly once, preserving its exact item_no.\n"
    "- score is a float between 0.0 and 1.0 based on the resident's keywords, topics, and focus area.\n"
    "- decisions is a list of concise strings (use [] if none).\n"
    "- locations is a list of specific physical places/addresses/parks/venues mentioned (use [] for council-wide items).\n"
    "- rating is High, Medium, or Low.\n"
    "- Return ONLY valid JSON with no markdown or extra commentary."
)

_BATCH_USER = """\
Resident interests:
- Focus area: {focus_area}
- Keywords: {keywords}
- Topics: {topics}

Analyse the following {n} agenda items:

{items_block}\
"""

_DIGEST_SYSTEM = (
    "You are producing a short resident briefing on a Maroondah City Council meeting agenda. "
    "Write in plain prose paragraphs only — no markdown headers, no bullet lists, no bold labels. "
    "Be concise. The reader does not want minutes; they want to know what matters to them."
)

_DIGEST_USER = """\
{meeting_type} meeting {date} (Agenda Preview).
Audience focus: {focus_area}.

The following {n} agenda items were analysed:

{item_summaries}

Write 2-3 plain prose paragraphs (no headers, no bullets) covering:
1. The most significant proposals and decisions coming up.
2. Any direct impact on {focus_area}.
3. Anything notable to watch or submit feedback on.
Skip items with no material outcome. Do not repeat item titles or numbers.\
"""

_MINUTES_SYSTEM = (
    "You are summarising the official minutes of a Maroondah City Council meeting for "
    "{focus_area}. Return ONLY a JSON object with this exact shape:\n"
    '{\n'
    '  "executive_summary": "2-3 plain prose paragraphs (no markdown headers, no bullets) '
    'explaining what Council actually decided, any surprises/amendments/deferrals, '
    'notable public questions, and direct impacts on the target audience.",\n'
    '  "outcomes": [\n'
    '    {\n'
    '      "item_no": "resolution or motion number e.g. 123/26 or topic label",\n'
    '      "title": "short clear title of the outcome",\n'
    '      "score": 0.8,\n'
    '      "score_reason": "one short line",\n'
    '      "rating": "High" | "Medium" | "Low",\n'
    '      "summary": "2-3 sentences on what happened and why it matters",\n'
    '      "decisions": ["Carried/Amended/Deferred outcome..."],\n'
    '      "locations": ["specific street address, park, reserve, or venue with suburb"]\n'
    '    }\n'
    '  ]\n'
    '}\n'
    "Rules:\n"
    "- Focus on substantive resolutions, planning/infrastructure/budget outcomes, and notable Public Question Time items.\n"
    "- Skip procedural housekeeping (confirmation of minutes, extensions of time, apologies, councillor attendance) unless controversial.\n"
    "- Return ONLY valid JSON with no markdown fences or extra text."
)

_MINUTES_USER = """\
{meeting_type} meeting minutes — {date}.

Resident interests:
- Focus area: {focus_area}
- Keywords: {keywords}
- Topics: {topics}
{agenda_context}
Minutes text:

{minutes_text}\
"""


def _strip_md_headers(text: str) -> str:
    """Convert any markdown headers an LLM emits to plain text."""
    lines = []
    for line in text.splitlines():
        stripped = line.lstrip("#").strip()
        lines.append(stripped if line.startswith("#") else line)
    return "\n".join(lines)


class Analyst:
    def __init__(
        self,
        item_model: str,
        digest_model: str,
        max_tokens_per_item: int,
        llm_client: Optional[LLMClient] = None,
        batch_max_chars: int = 24_000,
        batch_max_items: int = 8,
        focus_area: str = "local residents",
    ):
        self.item_model = item_model
        self.digest_model = digest_model
        self.max_tokens_per_item = max_tokens_per_item
        self._owns_client = llm_client is None
        self.llm: LLMClient = llm_client if llm_client is not None else ClaudeCLIClient()
        self.batch_max_chars = batch_max_chars
        self.batch_max_items = batch_max_items
        self.focus_area = focus_area or "local residents"

    def _item_excerpt(self, item: AgendaItem, max_chars: Optional[int] = None) -> str:
        text = item.extracted_text or "(no extracted text available)"
        limit = max_chars if max_chars is not None else self.max_tokens_per_item * 4
        if len(text) > limit:
            text = text[:limit] + "\n[truncated]"
        return text

    def analyse_item(
        self,
        item: AgendaItem,
        keywords: Optional[list[str]] = None,
        topics: Optional[list[str]] = None,
        update_score: bool = False,
    ) -> AgendaItem:
        """Run LLM analysis on a single item; populates summary, decisions, rating (and optionally score)."""
        prompt = _ITEM_USER.format(
            number=item.item_no,
            title=item.title,
            focus_area=self.focus_area,
            keywords=", ".join((keywords or [])[:20]) or "(none)",
            topics=", ".join(topics or []) or "(none)",
            text=self._item_excerpt(item),
        )

        system = _ITEM_SYSTEM.replace("{focus_area}", self.focus_area)
        response_text = self.llm.complete(system, prompt, self.item_model, json_mode=True)
        summary, decisions, rating, score, score_reason, locations = _parse_item_response_full(
            response_text, item.item_no
        )
        item.summary = summary
        item.decisions = decisions
        item.locations = locations
        item.rating = rating
        if update_score and score is not None:
            item.score = score
            if score_reason:
                item.score_reason = score_reason
        return item

    def _pack_batches(self, items: list[AgendaItem]) -> list[list[AgendaItem]]:
        """Group items into character- and count-bounded batches."""
        per_item_cap = min(self.max_tokens_per_item * 4, max(3000, self.batch_max_chars // 2))
        batches: list[list[AgendaItem]] = []
        current: list[AgendaItem] = []
        current_chars = 0

        for item in items:
            excerpt_len = min(len(item.extracted_text or ""), per_item_cap) + len(item.title) + 120
            if current and (
                len(current) >= self.batch_max_items
                or current_chars + excerpt_len > self.batch_max_chars
            ):
                batches.append(current)
                current = []
                current_chars = 0
            current.append(item)
            current_chars += excerpt_len

        if current:
            batches.append(current)
        return batches

    def analyse_items_batched(
        self,
        items: list[AgendaItem],
        keywords: list[str],
        topics: list[str],
        *,
        update_scores: bool = True,
        on_batch_done=None,
    ) -> list[AgendaItem]:
        """Score and analyse all items in a small number of batched LLM calls."""
        if not items:
            return []

        per_item_cap = min(self.max_tokens_per_item * 4, max(3000, self.batch_max_chars // 2))
        batches = self._pack_batches(items)
        log.info("Analysing %d items in %d batch(es)", len(items), len(batches))

        for batch_idx, batch in enumerate(batches, start=1):
            blocks = []
            for item in batch:
                blocks.append(
                    f"=== ITEM {item.item_no} ===\n"
                    f"Title: {item.title}\n"
                    f"Text:\n{self._item_excerpt(item, max_chars=per_item_cap)}"
                )

            prompt = _BATCH_USER.format(
                focus_area=self.focus_area,
                keywords=", ".join(keywords[:20]),
                topics=", ".join(topics),
                n=len(batch),
                items_block="\n\n".join(blocks),
            )

            try:
                batch_system = _BATCH_SYSTEM.replace("{focus_area}", self.focus_area)
                raw_resp = self.llm.complete(batch_system, prompt, self.item_model, json_mode=True)
                parsed_map = _parse_batch_response(raw_resp)
            except Exception as exc:
                log.warning("Batch %d/%d failed (%s) — falling back to single-item calls", batch_idx, len(batches), exc)
                parsed_map = {}

            missing: list[AgendaItem] = []
            for item in batch:
                entry = parsed_map.get(item.item_no) or parsed_map.get(item.item_no.strip())
                if entry is None:
                    missing.append(item)
                    continue
                item.summary = entry["summary"]
                item.decisions = entry["decisions"]
                item.locations = entry["locations"]
                item.rating = entry["rating"]
                if update_scores and entry["score"] is not None:
                    item.score = entry["score"]
                    item.score_reason = entry["score_reason"]

            for item in missing:
                log.info("Item %s missing from batch %d response; analysing individually", item.item_no, batch_idx)
                self.analyse_item(item, keywords=keywords, topics=topics, update_score=update_scores)

            if on_batch_done:
                on_batch_done(batch_idx, len(batches), batch)

        return sorted(items, key=lambda i: i.score, reverse=True)

    def produce_digest(
        self,
        meeting: Meeting,
        items: list[AgendaItem],
        skipped: list[AgendaItem],
    ) -> DigestResult:
        """Produce executive summary and wrap everything into a DigestResult."""
        summaries = []
        for item in items:
            if not item.summary:
                self.analyse_item(item)
            decisions_text = (
                "\n".join(f"- {d}" for d in item.decisions) if item.decisions else "- (none listed)"
            )
            summaries.append(
                f"**{item.item_no}. {item.title}** [{item.rating or 'Unrated'}]\n"
                f"{item.summary or '(no summary)'}\n"
                f"Decisions:\n{decisions_text}\n"
            )

        digest_prompt = _DIGEST_USER.format(
            meeting_type=meeting.type_label,
            date=meeting.date.strftime("%d %B %Y"),
            focus_area=self.focus_area,
            n=len(items),
            item_summaries="\n---\n".join(summaries) or "(no items)",
        )

        log.info("Producing meeting digest for %s", meeting.date_str)
        executive_summary = _strip_md_headers(
            self.llm.complete(_DIGEST_SYSTEM, digest_prompt, self.digest_model)
        )

        return DigestResult(
            meeting=meeting,
            items_reviewed=len(items) + len(skipped),
            high_interest=items,
            skipped=skipped,
            executive_summary=executive_summary,
            generated_at=datetime.now(),
            doc_type="agenda",
        )

    def produce_minutes_digest(
        self,
        meeting: Meeting,
        minutes_text: str,
        keywords: list[str],
        topics: list[str],
        threshold: float = 0.3,
        prior_agenda_items: Optional[list[dict]] = None,
    ) -> DigestResult:
        """Summarise a full Minutes PDF in a single LLM call into a DigestResult(doc_type='minutes')."""
        agenda_context = ""
        if prior_agenda_items:
            lines = [
                f"- {it.get('item_no', '?')}: {it.get('title', '')}"
                for it in prior_agenda_items[:25]
            ]
            agenda_context = "\nAgenda items from earlier preview:\n" + "\n".join(lines) + "\n"

        prompt = _MINUTES_USER.format(
            meeting_type=meeting.type_label,
            date=meeting.date.strftime("%d %B %Y"),
            focus_area=self.focus_area,
            keywords=", ".join(keywords[:20]),
            topics=", ".join(topics),
            agenda_context=agenda_context,
            minutes_text=minutes_text,
        )

        log.info("Producing minutes digest for %s", meeting.date_str)
        minutes_system = _MINUTES_SYSTEM.replace("{focus_area}", self.focus_area)
        raw_resp = self.llm.complete(minutes_system, prompt, self.digest_model, json_mode=True)
        executive_summary, outcomes = _parse_minutes_response(raw_resp, meeting.id)

        outcomes.sort(key=lambda i: i.score, reverse=True)
        high = [i for i in outcomes if i.score >= threshold]
        low = [i for i in outcomes if i.score < threshold]
        if not high and low:
            high, low = low, []

        return DigestResult(
            meeting=meeting,
            items_reviewed=len(outcomes),
            high_interest=high,
            skipped=low,
            executive_summary=_strip_md_headers(executive_summary),
            generated_at=datetime.now(),
            doc_type="minutes",
        )

    def close(self) -> None:
        if self._owns_client:
            self.llm.close()

    def __enter__(self) -> Analyst:
        return self

    def __exit__(self, *_) -> None:
        self.close()


def _extract_json_payload(text: str) -> str:
    cleaned = re.sub(r"```(?:json)?|```", "", text).strip()
    m = re.search(r"(\{.*\}|\[.*\])", cleaned, re.DOTALL)
    return m.group(1) if m else cleaned


def _coerce_decisions(raw_val) -> list[str]:
    if not raw_val:
        return []
    if isinstance(raw_val, str):
        return [raw_val.strip()] if raw_val.strip() else []
    return [str(d).strip() for d in raw_val if str(d).strip()]


def _coerce_rating(raw_val) -> str:
    rating = str(raw_val or "").strip().capitalize()
    return rating if rating in ("High", "Medium", "Low") else ""


def _coerce_score(raw_val) -> Optional[float]:
    if raw_val is None or raw_val == "":
        return None
    try:
        return max(0.0, min(1.0, float(raw_val)))
    except (TypeError, ValueError):
        return None


def _parse_item_response_full(
    text: str, item_no: str = "?"
) -> tuple[str, list[str], str, Optional[float], str, list[str]]:
    """Parse single-item JSON response including optional score, score_reason, and locations."""
    cleaned = re.sub(r"```(?:json)?|```", "", text).strip()
    payload = _extract_json_payload(cleaned)
    try:
        raw = json.loads(payload)
        if not isinstance(raw, dict):
            raise ValueError("expected JSON object")
    except (json.JSONDecodeError, ValueError) as exc:
        log.warning("Item %s: JSON parse failed (%s) — using raw text as summary", item_no, exc)
        return cleaned[:500], [], "", None, "", []

    summary = str(raw.get("summary", "")).strip()
    decisions = _coerce_decisions(raw.get("decisions"))
    locations = _coerce_decisions(raw.get("locations"))
    rating = _coerce_rating(raw.get("rating"))
    score = _coerce_score(raw.get("score"))
    score_reason = str(raw.get("score_reason", "")).strip()
    return summary, decisions, rating, score, score_reason, locations


def _parse_item_response(text: str, item_no: str = "?") -> tuple[str, list[str], str]:
    """Parse the JSON object returned for a single item. Backwards-compatible 3-tuple."""
    summary, decisions, rating, _, _, _ = _parse_item_response_full(text, item_no)
    return summary, decisions, rating


def _parse_batch_response(text: str) -> dict[str, dict]:
    """Parse batched JSON response into a dict keyed by item_no."""
    payload = _extract_json_payload(text)
    raw = json.loads(payload)
    entries = raw.get("items", []) if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        return {}

    result: dict[str, dict] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        item_no = str(entry.get("item_no", "")).strip()
        if not item_no:
            continue
        result[item_no] = {
            "summary": str(entry.get("summary", "")).strip(),
            "decisions": _coerce_decisions(entry.get("decisions")),
            "locations": _coerce_decisions(entry.get("locations")),
            "rating": _coerce_rating(entry.get("rating")),
            "score": _coerce_score(entry.get("score")),
            "score_reason": str(entry.get("score_reason", "")).strip(),
        }
    return result


def _parse_minutes_response(text: str, meeting_id: int) -> tuple[str, list[AgendaItem]]:
    """Parse minutes JSON response into (executive_summary, list[AgendaItem])."""
    cleaned = re.sub(r"```(?:json)?|```", "", text).strip()
    payload = _extract_json_payload(cleaned)
    try:
        raw = json.loads(payload)
        if not isinstance(raw, dict):
            raise ValueError("expected JSON object")
    except (json.JSONDecodeError, ValueError) as exc:
        log.warning("Minutes JSON parse failed (%s) — using raw text as summary", exc)
        return cleaned[:2000], []

    executive_summary = str(raw.get("executive_summary", "")).strip()
    outcomes_raw = raw.get("outcomes") or []
    outcomes: list[AgendaItem] = []

    for idx, entry in enumerate(outcomes_raw, start=1):
        if not isinstance(entry, dict):
            continue
        item_no = str(entry.get("item_no") or f"MIN.{idx}").strip()
        title = str(entry.get("title") or f"Resolution {idx}").strip()
        score = _coerce_score(entry.get("score"))
        rating = _coerce_rating(entry.get("rating"))
        if score is None:
            score = {"High": 0.85, "Medium": 0.5, "Low": 0.15}.get(rating, 0.5)
        outcomes.append(
            AgendaItem(
                meeting_id=meeting_id,
                item_no=item_no,
                title=title,
                score=score,
                score_reason=str(entry.get("score_reason", "")).strip(),
                summary=str(entry.get("summary", "")).strip(),
                decisions=_coerce_decisions(entry.get("decisions")),
                locations=_coerce_decisions(entry.get("locations")),
                rating=rating,
                doc_type="minutes",
            )
        )

    return executive_summary, outcomes
