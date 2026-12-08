"""Remotive job source adapter."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

from jobfeed.schema import JobPosting, make_id
from jobfeed.sources.arbeitnow import clean_company_name
from jobfeed.sources.base import SourceAdapter


class RemotiveAdapter:
    """Adapter for Remotive job board API."""

    name = "remotive"
    _ENDPOINT = "https://remotive.com/api/remote-jobs"
    _TIMEOUT_SECONDS = 10

    def _strip_html(self, html: str) -> str:
        """Strip HTML tags from text.

        Args:
            html: Text possibly containing HTML tags.

        Returns:
            Plain text with HTML tags removed.
        """
        if not html:
            return ""
        # Remove HTML tags
        text = re.sub(r"<[^>]+>", " ", html)
        # Collapse whitespace
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _parse_job(self, item: dict[str, Any], fetched_at: str) -> JobPosting:
        """Parse a single job item from the API response.

        Args:
            item: Raw job data from API.
            fetched_at: ISO timestamp when the data was fetched.

        Returns:
            JobPosting object.
        """
        native_id = str(item.get("id", ""))
        title = item.get("title", "")
        company = item.get("company_name", "")
        location_text = item.get("candidate_required_location", "")
        remote = True  # Remotive is always remote
        country_hint = ""  # Not provided by Remotive
        description_html = item.get("description", "")
        description_text = self._strip_html(description_html)
        # Same guard as Arbeitnow: a role title in company_name is replaced.
        company = clean_company_name(company, title, description_text)
        url = item.get("url", "")
        apply_url = url  # Remotive doesn't have separate apply URL
        posted_at = item.get("publication_date", "")
        employment_type = item.get("job_type", "")
        salary = item.get("salary", "")

        # Generate a content hash for deduplication
        content_parts = [title, company, description_text]
        content_hash = str(hash("|".join(content_parts)))

        # Attribution text
        attribution_text = f"Remotive - {url}"

        return JobPosting(
            id=make_id(self.name, native_id),
            source=self.name,
            title=title,
            company=company,
            location_text=location_text,
            remote=remote,
            country_hint=country_hint,
            description_text=description_text,
            description_is_truncated=False,
            url=url,
            apply_url=apply_url,
            posted_at=posted_at,
            fetched_at=fetched_at,
            employment_type=employment_type,
            salary=salary,
            content_hash=content_hash,
            attribution_text=attribution_text,
            category=str(item.get("category") or ""),
        )

    def fetch(self, max_items: int) -> list[JobPosting]:
        """Fetch job postings from Remotive API.

        Args:
            max_items: Maximum number of items to fetch.

        Returns:
            List of JobPosting objects. Returns [] on any failure.
        """
        fetched_at = datetime.now(timezone.utc).isoformat()

        try:
            req = Request(
                self._ENDPOINT,
                headers={"User-Agent": "JobFeed/1.0"},
            )
            with urlopen(req, timeout=self._TIMEOUT_SECONDS) as response:
                if response.status != 200:
                    return []
                data = json.loads(response.read().decode("utf-8"))

            jobs_data = data.get("jobs", [])
            results: list[JobPosting] = []
            for item in jobs_data[:max_items]:
                try:
                    results.append(self._parse_job(item, fetched_at))
                except Exception:
                    # Skip malformed items but continue processing others
                    continue
            return results

        except (URLError, HTTPError, json.JSONDecodeError, TimeoutError, ValueError, OSError):
            # Never raise - return empty list on any failure
            return []