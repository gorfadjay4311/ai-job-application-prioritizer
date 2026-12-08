"""Arbeitnow job source adapter."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

from jobfeed.schema import JobPosting, make_id
from jobfeed.sources.base import SourceAdapter

COMPANY_NOT_LISTED = "Company not listed"

# Arbeitnow sometimes sends a job title in company_name (checked 8 Dec 2026:
# four Harmattan AI postings arrive with company_name "Signal Processing
# Engineer (RF Processing & Analytics)", and the same text is in Arbeitnow's
# own URL slug, so the source data is wrong, not this parser). A company name
# that contains a role noun as a whole word ("Engineer", not "Engineering")
# and no legal-entity suffix is treated as a role title.
_ROLE_NOUN = re.compile(
    r"\b(?:engineers?|developers?|programmers?|scientists?|analysts?|designers?|"
    r"managers?|architects?|specialists?|consultants?|technicians?|interns?|"
    r"internship|werkstudent\w*|praktikant\w*)\b|\((?:m/w/d|m/f/d|f/m/d|w/m/d|gn)\)",
    re.IGNORECASE,
)
_LEGAL_SUFFIX = re.compile(
    r"\b(?:gmbh|ag|se|kg|ug|inc|llc|ltd|limited|plc|bv|b\.v|sas|sarl|s\.a|sa|"
    r"srl|oy|ab|as|aps|corp|corporation|co|group|gruppe)\b\.?",
    re.IGNORECASE,
)
# "About Us Harmattan AI is a ..." at the start of the description.
_ABOUT_COMPANY = re.compile(
    r"^\s*About\s+(?:Us|the\s+Company)\s*:?\s+"
    r"(?P<name>[A-Z0-9][\w&.'-]*(?:\s+[A-Z0-9][\w&.'-]*){0,3})\s+(?:is|are)\b"
)


def looks_like_role_title(company: str, title: str = "") -> bool:
    """Return True when a company field reads like a job title.

    True when it equals the job title, or names a role noun (engineer,
    developer, manager, ...) and carries no legal-entity suffix (GmbH, Inc,
    Ltd, ...). "Salland Engineering" and "Unique Engineering" are companies.
    """
    company = (company or "").strip()
    if not company:
        return False
    if title and company.casefold() == title.strip().casefold():
        return True
    return bool(_ROLE_NOUN.search(company)) and not _LEGAL_SUFFIX.search(company)


def clean_company_name(company: str, title: str, description_text: str) -> str:
    """Return a usable company name for a posting.

    The name is kept unless it looks like a role title. Then the employer
    is read from an "About Us <Name> is ..." opening in the description, and
    failing that the result is COMPANY_NOT_LISTED. The listing URL is no help
    as a fallback: it is always on arbeitnow.com, and its slug repeats the
    bad company field.
    """
    company = (company or "").strip()
    if not looks_like_role_title(company, title):
        return company
    m = _ABOUT_COMPANY.match(description_text or "")
    if m and not looks_like_role_title(m.group("name"), title):
        return m.group("name")
    return COMPANY_NOT_LISTED


class ArbeitnowAdapter:
    """Adapter for Arbeitnow job board API."""

    name = "arbeitnow"
    _ENDPOINT = "https://www.arbeitnow.com/api/job-board-api"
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
        native_id = item.get("slug", "")
        title = item.get("title", "")
        company = item.get("company_name", "")
        location_text = item.get("location", "")
        remote = bool(item.get("remote", False))
        country_hint = item.get("country", "")
        description_html = item.get("description", "")
        description_text = self._strip_html(description_html)
        company = clean_company_name(company, title, description_text)
        url = item.get("url", "")
        apply_url = item.get("application_url", "")
        posted_at = item.get("created_at", "")
        employment_type = ", ".join(item.get("job_types", [])) if item.get("job_types") else ""
        salary = item.get("salary", "")

        # Generate a content hash for deduplication
        content_parts = [title, company, description_text]
        content_hash = str(hash("|".join(content_parts)))

        # Attribution text
        attribution_text = f"Data provided by Arbeitnow (https://www.arbeitnow.com)"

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
            category=", ".join(str(t) for t in (item.get("tags") or []) if t),
        )

    def fetch(self, max_items: int) -> list[JobPosting]:
        """Fetch job postings from Arbeitnow API.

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

            jobs_data = data.get("data", [])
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