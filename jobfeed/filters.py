"""Filtering utilities for job feed."""

from __future__ import annotations

import html
import re

# Regex pattern for years of experience requirements.
# Matches "4 years", "4+ years", "10 years", "3-5 years" (via its upper bound),
# "5 or more years", "5 (five) years", "minimum of 6 years", etc.
# It does NOT match "4 year degree" / "4-year degree" (education, not experience)
# or "15 years ago" / "15 years old" (company age), which used to drop
# perfectly good junior postings.
_YEAR_WORD = r"(?:years?|yrs?)\b"
_OR_MORE = r"(?:\s*\+)?\s*(?:or\s+more\s+|plus\s+)?"
_PAREN_NUM = r"(?:\s*\(\s*(?:\d{1,2}|[a-z]+)\s*\+?\s*\))?"
_NOT_EXPERIENCE = r"(?!\s+(?:degree|program|programme|ago|old)\b)"
_YEARS_DIGITS = (
    r"\b(?:[4-9]|[1-9][0-9])" + _PAREN_NUM + _OR_MORE + r"\s*" + _YEAR_WORD
    + _NOT_EXPERIENCE
)

# Written numbers four to ten ("at least five years"). A bare "ten years" is
# common in company history ("for ten years we have..."), so a written number
# only counts when a qualifier comes first ("at least", "minimum (of)", "min.")
# or the word "experience" follows within 40 characters of the same sentence.
# "over" and "more than" are not qualifiers on their own: "for more than ten
# years we have..." is company history.
_WRITTEN = r"(?:four|five|six|seven|eight|nine|ten)"
_QUALIFIER = r"\b(?:at\s+least|minimum(?:\s+of)?|min\.?)\s+"
_YEARS_WRITTEN = (
    r"(?:" + _QUALIFIER + _WRITTEN + _PAREN_NUM + _OR_MORE + r"\s*" + _YEAR_WORD
    + _NOT_EXPERIENCE + r"|\b" + _WRITTEN + _PAREN_NUM + _OR_MORE + r"\s*"
    + _YEAR_WORD + _NOT_EXPERIENCE + r"(?=[^.]{0,40}?\bexperience\b))"
)
_YEARS_EXPERIENCE_PATTERN = re.compile(
    _YEARS_DIGITS + "|" + _YEARS_WRITTEN,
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
# Technical-role filter
# ---------------------------------------------------------------------------
# The ranking only looks at skills and text similarity, so a sales or office
# job that names one tool ("Redis", "Excel") can score a 100% skill match. The
# title decides whether the role is technical at all. Whole-word,
# case-insensitive, same style as _KEEP_TITLE / _DROP_TITLE.
#
# Order in is_technical_role:
#   1. Sales-context title words (account, sales, SDR, business development)
#      drop the job even when a technical noun is present: "Account Solutions
#      Architect", "Sales Engineer", "AI Sales Representative".
#   2. Annotation, data-entry and writing gigs drop the job even with "AI" or
#      "Data" in the title ("AI Content Writer", "AI Data Annotator"), unless
#      the title also names an engineer, developer, programmer or scientist.
#   3. A technical noun in the title keeps the job: "Support Engineer",
#      "Marketing Data Analyst", "QA Tester".
#   4. A non-technical role word drops the job.
#   5. Pre-sales titles ("Solutions Architect", "Solutions Engineer") whose
#      description reads like a sales job are dropped (see _PRESALES_SIGNALS).
#   6. Everything else is kept: the filter only removes clearly
#      non-technical titles.
_SALES_CONTEXT_TITLE = re.compile(
    r"\b(?:sales|pre-?sales|account|accounts|sdr|bdr|business\s+development|"
    r"business\s+developer)\b",
    re.IGNORECASE,
)
_TECH_TITLE = re.compile(
    r"\b(?:engineers?|developers?|programmers?|scientists?|ml|machine\s+learning|"
    r"ai|devops|devsecops|sre|architects?|firmware|embedded|qa|test|tester|"
    r"testing|security|cybersecurity|"
    r"(?:data|bi|business\s+intelligence|analytics)\s+analysts?)\b",
    re.IGNORECASE,
)
_NONTECH_TITLE = re.compile(
    r"\b(?:sales|sdr|bdr|business\s+development|account\s+executives?|"
    r"account\s+managers?|executives?|recruiters?|recruiting|recruitment|"
    r"talent|hr|human\s+resources|people\s+partner|people\s+operations|"
    r"marketing|marketer|content|moderators?|copywriter|writer|"
    r"(?:product|ux|ui|graphic|visual|brand|interaction|motion|web|service)"
    r"(?:\s*/\s*(?:ux|ui))?\s+designers?|"
    r"customer\s+(?:success|support|service|care|experience)|"
    r"(?:office|executive|virtual|administrative|personal)\s+assistant|"
    r"receptionist|accountant|accounting|bookkeeper|bookkeeping|payroll|"
    r"legal|lawyer|paralegal|counsel|community\s+manager|community|"
    r"partnerships?|social\s+media|product\s+owner|product\s+specialist|"
    r"produktspezialist\w*|annotation|annotator|data\s+entry|"
    r"transcriptionist)\b",
    re.IGNORECASE,
)
# Gig work that remote boards list under "AI" titles. Beats the AI/ML/analyst
# override, but not a builder noun (_BUILDER_TITLE).
_GIG_TITLE = re.compile(
    r"\b(?:annotation|annotator|annotators|data\s+entry|labell?ing|writer|"
    r"copywriter|transcriptionist|transcription)\b",
    re.IGNORECASE,
)
_BUILDER_TITLE = re.compile(
    r"\b(?:engineers?|developers?|programmers?|scientists?)\b", re.IGNORECASE
)
# Pre-sales technical titles: a technical noun, but often a sales job.
_PRESALES_TITLE = re.compile(
    r"\b(?:solutions?|consulting)\s+(?:architects?|architecture|engineers?|consultants?)\b",
    re.IGNORECASE,
)
# Distinct phrases that only a sales job description uses. Two or more
# different ones mark a pre-sales title as a sales job.
_PRESALES_SIGNALS = re.compile(
    r"\b(?:pre-?sales|quota|account\s+executives?|clos(?:e|ing)\s+deals?|"
    r"prospects?|sales\s+cycles?|deal\s+cycles?|revenue\s+targets?)\b",
    re.IGNORECASE,
)
_PRESALES_MIN_SIGNALS = 2


def is_technical_role(title: str, description: str = "") -> bool:
    """Return True unless the title is clearly a non-technical role.

    Examples dropped: "Sales Development Representative", "Remote Office
    Assistant", "Account Solutions Architect", "Partnerships Manager",
    "Finance Data Annotation Quality Analyst", "Product Designer", "Content
    Reviewer". Examples kept: "Support Engineer", "Marketing Data Analyst",
    "Security Analyst", "PCB Designer", "Design Engineer", and any title with
    no role word at all.

    The description is only read for pre-sales titles ("Solutions
    Architect"), which are dropped when it uses at least two distinct sales
    phrases (pre-sales, quota, prospects, close deals, account executives,
    sales cycle, revenue targets).
    """
    title = title or ""
    if _SALES_CONTEXT_TITLE.search(title):
        return False
    if _PRESALES_TITLE.search(title):
        # Normalise spelling so "pre-sales"/"presales", "prospect"/"prospects"
        # and "close"/"closing deals" each count once.
        signals = {
            re.sub(r"[\s-]+", "", m.lower()).replace("closing", "close").rstrip("s")
            for m in _PRESALES_SIGNALS.findall(description or "")
        }
        if len(signals) >= _PRESALES_MIN_SIGNALS:
            return False
    if _GIG_TITLE.search(title) and not _BUILDER_TITLE.search(title):
        return False
    if _TECH_TITLE.search(title):
        return True
    if _NONTECH_TITLE.search(title):
        return False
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
