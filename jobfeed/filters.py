"""Filtering utilities for job feed."""

from __future__ import annotations

import html
import re

# Regex pattern for years of experience requirements.
# Matches "4 years", "4+ years", "10 years", "3-5 years" (via its upper bound), etc.
# It does NOT match "4 year degree" / "4-year degree" (education, not experience)
# or "15 years ago" / "15 years old" (company age), which used to drop
# perfectly good junior postings.
_YEARS_EXPERIENCE_PATTERN = re.compile(
    r"\b(?:[4-9]|[1-9][0-9])\s*\+?\s*(?:years?|yrs?)\b"
    r"(?!\s+(?:degree|program|programme|ago|old)\b)",
    re.IGNORECASE,
)

# Title keywords are matched as whole words, so "intern" does not fire inside
# "International", "head" inside "Headless", "vp" inside "VPN" or "staff"
# inside "Staffing". The pooled evaluation is unaffected: it scores a fixed,
# already-labelled job pool (data/pool_to_label.csv) and never calls this filter.
_KEEP_TITLE = re.compile(
    r"\b(?:intern|interns|internship|graduate|trainee|junior|entry|new grad)\b",
    re.IGNORECASE,
)
_DROP_TITLE = re.compile(
    r"\b(?:staff|principal|director|vp|head|chief|manager)\b",
    re.IGNORECASE,
)


def is_early_career(title: str, description: str) -> bool:
    """Return True when a posting looks reachable for an early-career candidate.

    Order: explicit early-career title words keep the job; senior titles drop
    it; a 4+ years experience requirement in the description drops it;
    everything else (including "Senior" and "Lead") is kept.
    """
    title = title or ""
    description = description or ""

    # 1. Keep if it's explicitly early career
    if _KEEP_TITLE.search(title):
        return True

    # 2. Drop extreme seniority (VP, Director, Principal, Staff, Manager)
    if _DROP_TITLE.search(title):
        return False

    # 3. Drop if description requires strictly 4+ years
    if _YEARS_EXPERIENCE_PATTERN.search(description):
        return False

    # 4. Keep "Senior" and "Lead" because they often mean 3+ years in tech
    return True


# ---------------------------------------------------------------------------
# English-only filter
# ---------------------------------------------------------------------------
# The README puts non-English postings out of scope: the skill ontology and the
# SBERT model are English, and French elisions such as "C'est" used to look
# like skills. This is a cheap stopword vote, not a language model.
#
# Words that are common in more than one of these languages and also in
# English ("in", "an", "a", "will", "also", "so") are left out of every set,
# so they cannot tip the vote. Overlaps between the non-English sets (French
# and Spanish "de", "la", "que") do not matter, because English is compared
# with each other language separately.
_EN_STOPWORDS = frozenset("""
the and of to is are with for you your we our this that on be as have from
at by or it its they their who what which can not but if all has been were
was more about into than these those would should could must
""".split())

_DE_STOPWORDS = frozenset("""
der die das und mit für wir sie ist ein eine einen einem zu den dem des von
auf nicht oder bei auch im sich werden wird unsere unser unseren du dich dein
deine ihre ihr bist sind haben über nach wie zum zur dass
""".split())

_FR_STOPWORDS = frozenset("""
le la les et des du une est nous vous pour avec dans sur qui que au aux ce
cette ou pas sont notre nos votre vos tu ton ta tes toi un en de été être
""".split())

_ES_STOPWORDS = frozenset("""
el la los las y del con para por una es en que su sus nuestro nuestra
nuestros como más al se lo tu tus un de te este esta estos somos eres
""".split())

_ENGLISH_CHECK_CHARS = 400   # description prefix used for the vote
_ENGLISH_MIN_HITS = 4        # fewer stopword hits than this: too little evidence
_TAG = re.compile(r"<[^>]+>")
_WORD = re.compile(r"[^\W\d_]+")


def _language_tokens(text: str) -> list[str]:
    """Lower-case word tokens with HTML tags and entities removed."""
    text = html.unescape(html.unescape(text))  # feeds are often double-escaped
    text = _TAG.sub(" ", text)
    # Split French elisions ("l'équipe", "C’est") into separate words.
    text = text.replace("'", " ").replace("\u2019", " ")
    return [t.lower() for t in _WORD.findall(text)]


def is_probably_english(text: str, description: str = "") -> bool:
    """Guess whether a posting is written in English.

    Judged on ``text`` (normally the job title) plus the first 400 characters
    of ``description``. Each token is checked against small stopword sets for
    English, German, French and Spanish; the posting counts as English unless
    one of the other languages has strictly more hits than English.

    Returns True when unsure: empty or very short text, or fewer than four
    stopword hits in total, keeps the job. The filter only removes postings
    that clearly read as German, French or Spanish.
    """
    sample = f"{text or ''} {(description or '')[:_ENGLISH_CHECK_CHARS]}"
    tokens = _language_tokens(sample)
    if not tokens:
        return True

    en = sum(t in _EN_STOPWORDS for t in tokens)
    other = max(
        sum(t in _DE_STOPWORDS for t in tokens),
        sum(t in _FR_STOPWORDS for t in tokens),
        sum(t in _ES_STOPWORDS for t in tokens),
    )
    if en + other < _ENGLISH_MIN_HITS:
        return True
    return en >= other
