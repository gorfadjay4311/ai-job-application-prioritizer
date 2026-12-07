"""Tests for filtering utilities.

Rules for ``is_early_career`` since commit 5afd73d ("tune early-career filter"):

1. Keep if the title contains an explicit early-career keyword
   (intern, graduate, trainee, junior, entry, new grad). This check runs first.
2. Drop if the title contains an extreme-seniority keyword
   (staff, principal, director, vp, head, chief, manager).
3. Drop if the description asks for 4 or more years (``4 years``, ``4+ years``,
   ``10 yrs``, the upper bound of ``3-5 years``).
4. Otherwise keep. "Senior", "Lead", "Architect" and generic titles are kept on
   purpose, because in tech those titles often mean about 3 years.

Title keywords match as whole words (case-insensitive). A few cases where
that used to misfire are covered by regression tests at the end of this file.
"""

from __future__ import annotations

import pytest

from jobfeed.filters import is_early_career, is_probably_english


# Each tuple: (title, description, expected_result, description_of_case)
EARLY_CAREER_TEST_CASES = [
    # Rule 1: early-career keywords in the title are kept
    ("Junior Python Developer", "We need a junior dev.", True, "junior in title"),
    ("Entry Level Software Engineer", "Entry level position.", True, "entry level in title"),
    ("Graduate Trainee Program", "For recent grads.", True, "graduate trainee in title"),
    ("Intern - Frontend", "Summer internship.", True, "intern in title"),
    ("Junior Data Scientist", "Entry position.", True, "junior in title (data)"),
    ("New Grad Software Engineer", "For new graduates.", True, "new grad in title"),
    ("Trainee Developer", "Training program.", True, "trainee in title"),
    ("Entry-Level Backend Engineer", "Entry level.", True, "entry-level in title"),
    ("Junior DevOps Engineer", "Junior role.", True, "junior in title (devops)"),
    # Rule 1 beats rules 2 and 3: the keep check runs first
    ("Senior Junior Developer", "Entry level tasks.", True, "junior keyword wins over senior"),
    ("Junior Developer", "5+ years experience preferred.", True, "junior keyword wins over years"),
    ("Graduate Engineering Manager Program", "", True, "graduate keyword wins over manager"),

    # Not in either keyword list and no years requirement: kept by default
    ("Apprentice Developer", "Learn on the job.", True, "apprentice kept by default"),
    ("Associate Engineer", "Associate level.", True, "associate kept by default"),
    ("Fresh Grad Engineer", "Recent graduate.", True, "fresh grad kept by default"),

    # Rule 2: extreme seniority in the title is dropped
    ("Staff Engineer", "Lead projects.", False, "staff in title"),
    ("Principal Software Engineer", "10+ years experience.", False, "principal in title"),
    ("Engineering Manager", "Manage team.", False, "manager in title"),
    ("Product Manager", "", False, "manager in title, empty description"),
    ("Director of Engineering", "Director role.", False, "director in title"),
    ("Head of Engineering", "Head of dept.", False, "head in title"),
    ("VP Engineering", "VP role.", False, "vp in title"),
    ("Chief Technology Officer", "CTO role.", False, "chief in title"),

    # Rule 4: Senior, Lead and Architect are no longer dropped by title alone
    ("Senior", "", True, "just senior"),
    ("Senior Software Engineer", "3+ years of experience.", True, "senior with 3+ years kept"),
    ("Lead Developer", "Lead the team.", True, "lead in title kept"),
    ("Software Architect", "Architect role.", True, "architect in title kept"),

    # Rule 3: a 4+ year requirement in the description is dropped, whatever the title
    ("Senior Python Developer", "5+ years experience required.", False, "senior with 5+ years"),
    ("Lead Developer", "6+ years building APIs.", False, "lead with 6+ years"),
    ("Python Developer", "Requires 5+ years of experience.", False, "5+ years in description"),
    ("Software Engineer", "Must have 10+ years experience.", False, "10+ years in description"),
    ("Developer", "At least 4+ years Python.", False, "4+ years in description"),
    ("Engineer", "8+ years of professional experience.", False, "8+ years in description"),
    ("Developer", "4 years of experience.", False, "4 years without plus"),
    ("Developer", "5 yrs exp.", False, "yrs abbreviation"),
    ("Developer", "3-5 years experience.", False, "range whose upper bound is 4+"),

    # Under 4 years is not a drop signal
    ("Developer", "3 years experience.", True, "3 years kept"),
    ("Developer", "3+ years experience.", True, "3+ years kept"),
    ("Developer", "1-2 years experience.", True, "1-2 years kept"),

    # Generic titles with no signals are kept (rule 4)
    ("Python Developer", "We use Python and Django.", True, "no signals"),
    ("Software Engineer", "Full stack development.", True, "generic title"),
    ("Data Analyst", "SQL and Python required.", True, "generic title"),
    ("Backend Engineer", "Build APIs with Go.", True, "generic title"),

    # Edge cases
    ("Junior", "", True, "just junior"),
    ("Intern", "", True, "just intern"),
    ("", "Entry level position.", True, "empty title falls through to default keep"),
    ("", "", True, "empty title and description"),
]


@pytest.mark.parametrize("title,description,expected,case_desc", EARLY_CAREER_TEST_CASES)
def test_is_early_career(title: str, description: str, expected: bool, case_desc: str) -> None:
    """Test is_early_career with various inputs."""
    result = is_early_career(title, description)
    assert result == expected, f"Failed for case: {case_desc} (title='{title}', desc='{description[:50]}')"


class TestIsEarlyCareerEdgeCases:
    """Additional edge case tests."""

    def test_case_insensitive(self) -> None:
        """Title keywords and the years pattern ignore case."""
        assert is_early_career("JUNIOR DEVELOPER", "") is True
        assert is_early_career("Entry Level", "") is True
        assert is_early_career("STAFF ENGINEER", "") is False
        assert is_early_career("engineering MANAGER", "") is False
        assert is_early_career("Developer", "5+ YEARS EXPERIENCE") is False

    def test_senior_keyword_no_longer_drops(self) -> None:
        """Senior was removed from the drop list in 5afd73d."""
        assert is_early_career("Senior Engineer", "") is True
        assert is_early_career("Seniority Analyst", "") is True

    def test_years_pattern_variations(self) -> None:
        """Various ways of writing a 4+ year requirement are all dropped."""
        assert is_early_career("Developer", "Need 5+ years exp.") is False
        assert is_early_career("Developer", "Minimum 10+ years.") is False
        assert is_early_career("Developer", "At least 4+ years experience.") is False
        assert is_early_career("Developer", "4 + years experience.") is False
        assert is_early_career("Developer", "10 yrs in industry.") is False

    def test_years_pattern_not_triggered_by_lower(self) -> None:
        """1-3 years is not a drop signal, so a plain title is kept."""
        assert is_early_career("Developer", "1+ years experience.") is True
        assert is_early_career("Developer", "2+ years experience.") is True
        assert is_early_career("Developer", "3+ years experience.") is True
        assert is_early_career("Developer", "3 years experience.") is True

    def test_years_pattern_ignores_hyphenated_and_three_digit(self) -> None:
        """'4-year degree' (hyphen) and three-digit numbers do not match."""
        assert is_early_career("Software Engineer", "4-year degree in CS.") is True
        assert is_early_career("Software Engineer", "Serving 100 years of tradition.") is True


class TestYearsPatternWrittenAndQualified:
    """Senior titles are kept, so the years pattern must catch 5+ years however
    it is written (added 2026-12-08)."""

    @pytest.mark.parametrize("description", [
        "You have at least five years of experience with Python.",
        "At least five years in backend development.",
        "5 or more years of professional experience.",
        "A minimum of 6 years building distributed systems.",
        "Minimum of five (5) years of relevant experience.",
        "Five (5) years of relevant experience required.",
        "5 (five) years experience in embedded C.",
        "Ten years of professional experience in finance IT.",
        "min. seven years in a similar role.",
        "Eight+ years of hands-on experience.",
        "Over five years of experience with Kubernetes.",
    ])
    def test_senior_with_long_requirement_is_dropped(self, description: str) -> None:
        assert is_early_career("Senior Software Engineer", description) is False

    @pytest.mark.parametrize("description", [
        "",
        "At least three years of experience with Python.",
        "two years of experience is a plus.",
        "For ten years we have built tools for hospitals.",
        "For more than ten years we have shipped software.",
        "We were founded ten years ago.",
        "A five year plan for the platform.",
        "Our founders are five years old at heart.",
        "Ten-year roadmap. Experience with React is a plus.",
        "Requires a four year degree in CS.",
    ])
    def test_senior_without_long_requirement_is_kept(self, description: str) -> None:
        assert is_early_career("Senior Software Engineer", description) is True

    def test_lead_title_follows_same_rule(self) -> None:
        assert is_early_career("Lead Engineer", "at least five years of experience") is False
        assert is_early_career("Lead Engineer", "2+ years of experience") is True


class TestIsEarlyCareerWordBoundaries:
    """Regression tests for substring and regex false positives fixed on 2026-12-08.

    The filter used plain substring checks, so "International" counted as
    "intern", "Headless" as "head", "VPN" as "vp" and "Staffing" as "staff",
    and "4 year degree" / "15 years ago" counted as experience requirements.
    The pooled evaluation scores a fixed labelled pool and never calls this
    filter, so fixing it does not change any published metric.
    """

    def test_headless_is_not_head_of(self) -> None:
        assert is_early_career("Headless CMS Developer", "") is True

    def test_vpn_is_not_vp(self) -> None:
        assert is_early_career("VPN Engineer", "") is True

    def test_staffing_is_not_staff(self) -> None:
        assert is_early_career("Staffing Coordinator", "") is True

    def test_international_is_not_intern(self) -> None:
        assert is_early_career("International Sales Representative", "5+ years experience.") is False

    def test_four_year_degree_is_not_experience(self) -> None:
        assert is_early_career("Software Engineer", "Requires a 4 year degree in CS.") is True

    def test_company_age_is_not_experience(self) -> None:
        assert is_early_career("Software Engineer", "Founded 15 years ago, we build tools.") is True

    def test_none_description_does_not_crash(self) -> None:
        assert is_early_career("Junior Dev", None) is True  # type: ignore[arg-type]
        assert is_early_career("Developer", None) is True  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# is_probably_english: stopword vote on the title + first 400 description chars
# ---------------------------------------------------------------------------
_GERMAN = (
    "Remote Werkstudent:in AI, Automatisierung & Business Development (m/w/d)",
    "Wir sind ein junges Team aus Berlin und suchen dich zur Unterstützung "
    "unserer Automatisierungsprojekte. Du arbeitest eng mit dem Gründerteam "
    "zusammen und bist für die Umsetzung von KI-Workflows verantwortlich.",
)
_FRENCH = (
    "Formateur(trice) Paie",
    "C'est ce qui rend le poste unique : tu accompagnes nos clients dans la "
    "prise en main de la solution et tu animes des formations pour les "
    "équipes RH. Nous sommes une équipe de 40 personnes à Paris.",
)
_FRENCH_HTML = (
    "Support Engineer - Last Mile Delivery (f/m/d)",
    "&lt;p&gt;Notre mission est de rendre le sport accessible au plus grand "
    "nombre et de faire en sorte qu\u2019elle perdure. C\u2019est pourquoi nous "
    "recrutons un ingénieur support pour notre équipe logistique.&lt;/p&gt;",
)
_SPANISH = (
    "Mantén el contacto con AUTO1 Group",
    "¿Te interesa trabajar con nosotros? Déjanos tus datos y te avisaremos "
    "cuando tengamos una vacante que encaje con tu perfil. Somos una empresa "
    "líder en Europa para la compra y venta de coches usados.",
)
_ENGLISH = (
    "Junior Data Analyst",
    "We are looking for a junior analyst to join our team in London. You will "
    "build dashboards in Tableau, write SQL queries and work with the product "
    "team to answer questions about our customers.",
)
_ENGLISH_ASKS_FOR_GERMAN = (
    "Produktspezialist:in (German-speaking)",
    "You know SaaS, you like helping people get it right, and you'd rather have "
    "a real conversation than a hard sell. Do you speak German natively and "
    "want to help organisations get the most from a world-class platform?",
)


class TestIsProbablyEnglish:

    @pytest.mark.parametrize("title,description", [_GERMAN, _FRENCH, _FRENCH_HTML, _SPANISH],
                             ids=["german", "french", "french-html-curly", "spanish"])
    def test_non_english_postings_rejected(self, title: str, description: str) -> None:
        assert is_probably_english(title, description) is False

    def test_english_posting_kept(self) -> None:
        assert is_probably_english(*_ENGLISH) is True

    def test_english_text_with_german_title_kept(self) -> None:
        """Language of the text decides, not the language the job asks for."""
        assert is_probably_english(*_ENGLISH_ASKS_FOR_GERMAN) is True

    def test_single_argument_form(self) -> None:
        assert is_probably_english(" ".join(_SPANISH)) is False
        assert is_probably_english(" ".join(_ENGLISH)) is True

    @pytest.mark.parametrize("text", [
        "",
        "   ",
        "Python",
        "Développeur Python",          # too short to judge
        "Python, SQL, Django, Docker.",
        "12345 !!!",
    ])
    def test_short_or_empty_text_returns_true(self, text: str) -> None:
        assert is_probably_english(text) is True

    def test_none_inputs_return_true(self) -> None:
        assert is_probably_english(None, None) is True  # type: ignore[arg-type]

    def test_only_first_400_description_chars_are_judged(self) -> None:
        english_head = _ENGLISH[1] + " " * (400 - len(_ENGLISH[1]))
        assert is_probably_english("Analyst", english_head + _SPANISH[1] * 5) is True

