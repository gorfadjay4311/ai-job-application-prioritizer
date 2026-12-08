"""Jobicy job source adapter.

Jobicy publishes a free, keyless remote-jobs API. It adds sectors the two
core boards rarely carry (sales, admin and virtual assistance, customer
support, healthcare), so the category explorer has real listings to show.
Jobicy asks for attribution: every posting links back to its Jobicy page and
the app footer names Jobicy as a data source.
"""

from __future__ import annotations

import html as html_lib
import json
import re
from datetime import datetime, timezone
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from jobfeed.schema import JobPosting, make_id
from jobfeed.sources.arbeitnow import clean_company_name


def _as_text(value: Any) -> str:
    """Join list fields (Jobicy sends some as lists, some as strings)."""
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value if v)
    return "" if value is None else str(value)


class JobicyAdapter:
    """Adapter for the Jobicy remote jobs API (v2)."""

    name = "jobicy"
    _ENDPOINT = "https://jobicy.com/api/v2/remote-jobs"
    _TIMEOUT_SECONDS = 10
    _MAX_COUNT = 100  # the API's own upper limit per request

    @staticmethod
    def _strip_html(raw: str) -> str:
        if not raw:
            return ""
        text = re.sub(r"<[^>]+>", " ", raw)
        text = html_lib.unescape(text)
        return re.sub(r"\s+", " ", text).strip()

    def _salary(self, item: dict[str, Any]) -> str:
        low, high = item.get("annualSalaryMin"), item.get("annualSalaryMax")
        cur = item.get("salaryCurrency") or ""
        if low and high:
            return f"{low}-{high} {cur}".strip()
        return ""

    def _parse_job(self, item: dict[str, Any], fetched_at: str) -> JobPosting:
        native_id = str(item.get("id", ""))
        title = self._strip_html(_as_text(item.get("jobTitle")))
        description_text = self._strip_html(
            _as_text(item.get("jobDescription")) or _as_text(item.get("jobExcerpt"))
        )
        company = clean_company_name(
            self._strip_html(_as_text(item.get("companyName"))), title, description_text
        )
        url = _as_text(item.get("url"))
        content_hash = str(hash("|".join([title, company, description_text])))
        return JobPosting(
            id=make_id(self.name, native_id),
            source=self.name,
            title=title,
            company=company,
            location_text=_as_text(item.get("jobGeo")),
            remote=True,  # Jobicy lists remote jobs only
            country_hint="",
            description_text=description_text,
            description_is_truncated=False,
            url=url,
            apply_url=url,
            posted_at=_as_text(item.get("pubDate")),
            fetched_at=fetched_at,
            employment_type=_as_text(item.get("jobType")),
            salary=self._salary(item),
            content_hash=content_hash,
            attribution_text=f"Jobicy - {url}",
            category=self._strip_html(_as_text(item.get("jobIndustry"))),
        )

    def fetch(self, max_items: int) -> list[JobPosting]:
        """Fetch up to max_items jobs. Never raises; returns [] on failure."""
        fetched_at = datetime.now(timezone.utc).isoformat()
        count = max(1, min(int(max_items or 0) or 1, self._MAX_COUNT))
        try:
            req = Request(f"{self._ENDPOINT}?count={count}", headers={"User-Agent": "JobFeed/1.0"})
            with urlopen(req, timeout=self._TIMEOUT_SECONDS) as response:
                if response.status != 200:
                    return []
                data = json.loads(response.read().decode("utf-8"))
            results: list[JobPosting] = []
            for item in (data.get("jobs") or [])[:max_items]:
                try:
                    job = self._parse_job(item, fetched_at)
                except Exception:
                    continue
                if job.title:
                    results.append(job)
            return results
        except (URLError, HTTPError, json.JSONDecodeError, TimeoutError, ValueError, OSError, AttributeError):
            return []
