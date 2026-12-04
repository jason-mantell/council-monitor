"""Deterministic Google Maps link generation and safe inline location linkifying."""

from __future__ import annotations

import html
import re
from urllib.parse import quote_plus

_MAPS_SEARCH_BASE = "https://www.google.com/maps/search/?api=1&query="


def google_maps_url(place: str, region_hint: str = "Maroondah VIC, Australia") -> str:
    """Build a Google Maps search URL for a place name or street address (no API key needed)."""
    cleaned = place.strip()
    lower = cleaned.lower()
    if "australia" in lower or " vic" in lower or lower.endswith("vic"):
        query = cleaned
    else:
        query = f"{cleaned}, {region_hint}"
    return _MAPS_SEARCH_BASE + quote_plus(query)


def _location_match_variants(place: str) -> list[str]:
    """Return candidate substrings to match in prose (e.g. both full 'Pitt St, Ringwood VIC' and 'Pitt St')."""
    base = place.strip()
    if not base:
        return []
    variants = [base]
    # Also try stripping trailing ', VIC' / ', Victoria' / ', Australia'
    stripped = re.sub(r",?\s*(?:VIC|Victoria)(?:,?\s*Australia)?\s*$", "", base, flags=re.IGNORECASE).strip()
    if stripped and stripped not in variants:
        variants.append(stripped)
    # Also try the portion before the first comma if it's specific enough (>= 6 chars)
    if "," in stripped:
        head = stripped.split(",", 1)[0].strip()
        if len(head) >= 6 and head not in variants:
            variants.append(head)
    return variants


def linkify_locations_markdown(text: str, locations: list[str]) -> str:
    """Replace the first mention of each location in prose with a Markdown Google Maps link."""
    if not text or not locations:
        return text

    # Build (variant, url) pairs sorted longest-first to avoid partial shadowing
    pairs: list[tuple[str, str, str]] = []
    for loc in locations:
        url = google_maps_url(loc)
        for v in _location_match_variants(loc):
            pairs.append((v, url, loc))
    pairs.sort(key=lambda t: len(t[0]), reverse=True)

    linked_locs: set[str] = set()
    # Use placeholders so earlier links don't get matched again by shorter variants
    placeholders: dict[str, str] = {}
    out = text

    for variant, url, canonical in pairs:
        if canonical in linked_locs:
            continue
        pattern = re.compile(rf"(?<!\w)({re.escape(variant)})(?!\w)", re.IGNORECASE)
        match = pattern.search(out)
        if match:
            token = f"@@LOC{len(placeholders)}@@"
            placeholders[token] = f"[{match.group(1)}]({url})"
            out = out[: match.start()] + token + out[match.end() :]
            linked_locs.add(canonical)

    for token, replacement in placeholders.items():
        out = out.replace(token, replacement)
    return out


def linkify_locations_html(text: str, locations: list[str]) -> str:
    """HTML-escape prose and wrap the first mention of each location in an <a> Google Maps link."""
    if not text:
        return ""
    if not locations:
        return html.escape(text)

    pairs: list[tuple[str, str, str]] = []
    for loc in locations:
        url = google_maps_url(loc)
        for v in _location_match_variants(loc):
            pairs.append((v, url, loc))
    pairs.sort(key=lambda t: len(t[0]), reverse=True)

    linked_locs: set[str] = set()
    placeholders: dict[str, str] = {}
    out = text

    for variant, url, canonical in pairs:
        if canonical in linked_locs:
            continue
        pattern = re.compile(rf"(?<!\w)({re.escape(variant)})(?!\w)", re.IGNORECASE)
        match = pattern.search(out)
        if match:
            token = f"@@LOC{len(placeholders)}@@"
            safe_label = html.escape(match.group(1))
            safe_url = html.escape(url, quote=True)
            placeholders[token] = (
                f"<a href='{safe_url}' style='color:#1d4ed8;text-decoration:underline;'>{safe_label}</a>"
            )
            out = out[: match.start()] + token + out[match.end() :]
            linked_locs.add(canonical)

    escaped = html.escape(out)
    for token, replacement in placeholders.items():
        escaped = escaped.replace(token, replacement)
    return escaped
