"""Filtering utilities for job feed."""

from __future__ import annotations

import re


# Keywords that indicate senior/experienced roles (exclude these)
_SENIOR_KEYWORDS = {
    "senior", "staff", "principal", "lead", "manager", "director",
    "head", "vp", "vice president", "chief", "architect", "fellow"
}

# Keywords that indicate early career roles (keep these)
_JUNIOR_KEYWORDS = {
    "intern", "graduate", "trainee", "junior", "entry", "entry-level",
    "entry level", "apprentice", "new grad", "new-grad", "associate",
    "freshman", "fresh-grad", "fresh grad", "recent grad", "recent-grad"
}

# Regex pattern for years of experience requirements
# Matches patterns like "4+ years", "5 years", "10+ years", "3-5 years", etc.
_YEARS_EXPERIENCE_PATTERN = re.compile(
    r"\b(?:[4-9]|[1-9][0-9])\s*\+\s*years?\b",
    re.IGNORECASE
)


def is_early_career(title: str, description: str) -> bool:
    """Determine if a job is early-career friendly.

    Args:
        title: Job title.
        description: Job description text.

    Returns:
        True if the job appears to be early-career, False otherwise.
    """
    if not title:
        return False

    title_lower = title.lower()
    desc_lower = (description or "").lower()

    # Exclude: titles with senior/experienced keywords
    for keyword in _SENIOR_KEYWORDS:
        if keyword in title_lower:
            return False

    # Keep: titles with junior/entry keywords
    for keyword in _JUNIOR_KEYWORDS:
        if keyword in title_lower:
            return True

    # Exclude: description mentions 4+ years or 10-99+ years experience
    if _YEARS_EXPERIENCE_PATTERN.search(desc_lower):
        return False

    # Default: not early career (be conservative)
    return False