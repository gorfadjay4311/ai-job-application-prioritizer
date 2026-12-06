"""Base protocol for job source adapters."""

from __future__ import annotations

from typing import Protocol, List

from jobfeed.schema import JobPosting


class SourceAdapter(Protocol):
    """Protocol for job source adapters.

    All adapters must implement a `name` attribute and a `fetch` method.
    The fetch method must NEVER raise an exception - it should wrap everything
    in try/except and return [] on failure.
    """

    name: str

    def fetch(self, max_items: int) -> List[JobPosting]:
        """Fetch job postings from the source.

        Args:
            max_items: Maximum number of items to fetch.

        Returns:
            List of JobPosting objects. Returns [] on any failure.
        """
        ...