"""HTTP layer: fetch index, parse meeting listing, download PDFs."""

import logging
import re
import time
from datetime import date
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser

import httpx

from .models import Meeting

log = logging.getLogger(__name__)

USER_AGENT = "council-monitor/0.1 (resident digest tool; +https://github.com/jason-mantell/council-monitor)"
RATE_LIMIT_SECONDS = 2.0

# Matches: RedirectToDoc.aspx?URL=Open/2026/04/ORD_27042026_AGN_3167.PDF
# Also handles _EMBEDDED.PDF and other optional suffixes before .PDF
_HREF_PATTERN = re.compile(
    r'RedirectToDoc\.aspx\?URL=(Open/(\d{4})/(\d{2})/(ORD|STA)_(\d{2})(\d{2})(\d{4})_(AGN|MIN|ATT)_(\d+)(?:_[A-Z]+)?\.PDF)',
    re.IGNORECASE,
)


def _extract_viewstate(html: str) -> tuple[str, str, str]:
    """Pull __VIEWSTATE, __EVENTVALIDATION, __VIEWSTATEGENERATOR from a page."""
    def _val(name: str) -> str:
        m = re.search(rf'id="{name}"\s+value="([^"]*)"', html)
        return m.group(1) if m else ""
    return _val("__VIEWSTATE"), _val("__EVENTVALIDATION"), _val("__VIEWSTATEGENERATOR")


class Scraper:
    def __init__(self, base_url: str, cache_dir: Path):
        self.base_url = base_url.rstrip("/") + "/"
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last_request: float = 0.0
        self._robots: Optional[RobotFileParser] = None
        self._client = httpx.Client(
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
            timeout=60.0,
        )

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request
        if elapsed < RATE_LIMIT_SECONDS:
            time.sleep(RATE_LIMIT_SECONDS - elapsed)
        self._last_request = time.monotonic()

    def _check_robots(self, url: str) -> bool:
        if self._robots is None:
            self._robots = RobotFileParser()
            robots_url = urljoin(self.base_url, "/robots.txt")
            try:
                self._throttle()
                resp = self._client.get(robots_url)
                if resp.status_code == 200:
                    self._robots.parse(resp.text.splitlines())
                else:
                    self._robots.allow_all = True
            except Exception:
                self._robots.allow_all = True
        return self._robots.can_fetch(USER_AGENT, url)

    def fetch_index(self, year: Optional[int] = None) -> str:
        """
        Fetch the meeting index HTML.
        Without a year, GET returns the current year listing.
        With a year, POST with the ASP.NET viewstate to filter by that year.
        """
        url = self.base_url
        if not self._check_robots(url):
            raise PermissionError(f"robots.txt disallows fetching {url}")

        if year is None:
            self._throttle()
            log.info("Fetching index %s (current year)", url)
            resp = self._client.get(url)
            resp.raise_for_status()
            return resp.text

        # For a historical year we need the viewstate from a GET first, then POST
        self._throttle()
        log.info("Fetching index %s for year %d", url, year)
        get_resp = self._client.get(url)
        get_resp.raise_for_status()
        viewstate, evval, vsg = _extract_viewstate(get_resp.text)

        self._throttle()
        data = {
            "__EVENTTARGET": "btnView",
            "__EVENTARGUMENT": "",
            "__VIEWSTATE": viewstate,
            "__VIEWSTATEGENERATOR": vsg,
            "__EVENTVALIDATION": evval,
            "ddlCommittee": "0",   # All meeting types
            "ddlYear": str(year),
            "ddlMonth": "0",       # All months
            "btnView": "View",
            "hdnSortColumn": "Date",
            "hdnSortOrder": "1",
        }
        log.info("POSTing year filter: %d", year)
        post_resp = self._client.post(url, data=data)
        post_resp.raise_for_status()
        return post_resp.text

    def parse_meetings(self, html: str) -> list[Meeting]:
        """Extract Meeting objects from the index HTML."""
        meetings: dict[int, dict] = {}

        for m in _HREF_PATTERN.finditer(html):
            # groups: open_path, year, month, mtype, dd, mm, yyyy, doctype, mid_str
            open_path, _year, _month, mtype, dd, mm, yyyy, doctype, mid_str = m.groups()
            mid = int(mid_str)
            try:
                meeting_date = date(int(yyyy), int(mm), int(dd))
            except ValueError:
                continue

            url = self.base_url.rstrip("/") + "/" + open_path

            if mid not in meetings:
                meetings[mid] = {
                    "id": mid,
                    "date": meeting_date,
                    "meeting_type": mtype.upper(),
                    "agenda_url": None,
                    "minutes_url": None,
                    "attachments_url": None,
                }

            dt = doctype.upper()
            if dt == "AGN" and not meetings[mid]["agenda_url"]:
                meetings[mid]["agenda_url"] = url
            elif dt == "MIN" and not meetings[mid]["minutes_url"]:
                meetings[mid]["minutes_url"] = url
            elif dt == "ATT" and not meetings[mid]["attachments_url"]:
                meetings[mid]["attachments_url"] = url

        result = []
        for data in meetings.values():
            if data["agenda_url"]:
                result.append(Meeting(**data))
        result.sort(key=lambda m: m.date, reverse=True)
        return result

    def _cache_path(self, url: str) -> Path:
        # derive a stable filename from the URL tail
        tail = url.split("/Open/", 1)[-1].replace("/", "_")
        return self.cache_dir / tail

    def download_pdf(self, url: str, force: bool = False) -> Path:
        """Download a PDF to cache; return local path. Skips if already cached."""
        dest = self._cache_path(url)
        if dest.exists() and not force:
            log.debug("Cache hit: %s", dest)
            return dest

        if not self._check_robots(url):
            raise PermissionError(f"robots.txt disallows fetching {url}")

        self._throttle()
        log.info("Downloading %s", url)
        with self._client.stream("GET", url) as resp:
            resp.raise_for_status()
            dest.write_bytes(resp.read())
        log.info("Saved %s (%d bytes)", dest.name, dest.stat().st_size)
        return dest

    def close(self) -> None:
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
