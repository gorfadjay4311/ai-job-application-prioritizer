"""Schema for live job feed data."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class JobPosting:
    """A single job posting from any source.

    All fields are strings except remote (bool) and description_is_truncated (bool).
    Dates are stored as ISO 8601 strings for simplicity and JSON compatibility.
    """
    id: str
    source: str
    title: str
    company: str
    location_text: str
    remote: bool
    country_hint: str
    description_text: str
    description_is_truncated: bool
    url: str
    apply_url: str
    posted_at: str
    fetched_at: str
    employment_type: str
    salary: str
    content_hash: str
    attribution_text: str


def make_id(source: str, native_id: str) -> str:
    """Create a globally unique ID from source and native ID.

    Args:
        source: The source identifier (e.g., "arbeitnow").
        native_id: The native ID from the source API.

    Returns:
        A string in the format "source:native_id".
    """
    return f"{source}:{native_id}"