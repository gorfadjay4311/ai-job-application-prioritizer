"""Filtering utilities for job feed."""

from __future__ import annotations

import re

# Regex pattern for years of experience requirements
# Matches "4 years", "4+ years", "10 years", "3-5 years", etc.
_YEARS_EXPERIENCE_PATTERN = re.compile(
    r"\b(?:[4-9]|[1-9][0-9])\s*\+?\s*(?:years?|yrs?)\b",
    re.IGNORECASE
)

def is_early_career(title: str, description: str) -> bool:
    title_lower = title.lower()
    
    # 1. Keep if it's explicitly early career
    keep_keywords = ["intern", "graduate", "trainee", "junior", "entry", "new grad"]
    if any(k in title_lower for k in keep_keywords):
        return True
        
    # 2. Drop extreme seniority (VP, Director, Principal, Staff, Manager)
    drop_keywords = ["staff", "principal", "director", "vp", "head", "chief", "manager"]
    if any(k in title_lower for k in drop_keywords):
        return False
        
    # 3. Drop if description requires strictly 4+ years
    if _YEARS_EXPERIENCE_PATTERN.search(description):
        return False
        
    # 4. Keep "Senior" and "Lead" because they often mean 3+ years in tech
    return True