"""Screening rules added on 2026-12-08 after reading the live shortlist.

- is_technical_role drops sales, office, HR, marketing, design and gig titles,
  so "Sales Development Representative" cannot reach a shortlist with a 100%
  match on one named tool.
- run_funnel drops jobs with fewer than MIN_SPECIFIC_SKILLS recognised skills
  outside GENERIC_SKILLS (Excel, Git, Agile).
- score_jobs, which the pooled evaluation uses, applies neither rule.
"""

from __future__ import annotations

import pytest

from jobfeed.filters import is_technical_role
from jobfeed.funnel import (
    GENERIC_SKILLS,
    MIN_SPECIFIC_SKILLS,
    run_funnel,
    score_jobs,
    specific_skill_count,
)
from jobfeed.schema import JobPosting


def _job(id_: str, title: str, company: str, desc: str) -> JobPosting:
    return JobPosting(
        id=id_, source="test", title=title, company=company,
        location_text="Remote", remote=True, country_hint="",
        description_text=desc, description_is_truncated=False,
        url="https://example.com", apply_url="https://example.com",
        posted_at="2026-12-08", fetched_at="2026-12-08",
        employment_type="", salary="", content_hash="", attribution_text="",
    )


# ---------------------------------------------------------------------------
# is_technical_role
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("title", [
    # Seen on the live shortlist on 8 Dec 2026
    "Sales Development Representative - German speaking",
    "Remote Office Assistant",
    "Account Solutions Architect - Greenfield - France",
    "Partnerships Manager",
    "Finance Data Annotation Quality Analyst",
    "Senior ASO Executive",
    "Produktspezialist:in (German-speaking)",
    "Product Designer",
    "Content Reviewer - United States",
    # The rest of the drop list
    "SDR", "BDR (EMEA)", "Account Executive, Germany", "Account Manager",
    "Business Developer", "Technical Recruiter", "Talent Lead, Operations",
    "HR Generalist", "Senior People Partner", "Marketing Intern",
    "Content Writer", "Copywriter", "Freelance Writer",
    "Customer Success Associate", "Customer Support Specialist",
    "Customer Service Representative", "Executive Assistant",
    "Virtual Assistant", "Receptionist", "Accountant",
    "Part-time Senior Bookkeeper", "Payroll Specialist", "Junior Legal",
    "Paralegal", "Community Manager", "Social Media Intern",
    "Technical Product Owner", "UX/UI Designer",
    # Gig titles that carry "AI"
    "AI Content Writer", "AI Data Annotator",
    # Sales context beats a technical noun
    "Sales Engineer", "AI Sales Representative", "Presales Architect",
])
def test_non_technical_titles_dropped(title: str) -> None:
    assert is_technical_role(title, "") is False


@pytest.mark.parametrize("title", [
    "Software Engineer", "Junior Python Developer", "Programmer",
    "Data Scientist", "Data Analyst", "Marketing Data Analyst",
    "BI Analyst", "Business Intelligence Analyst", "ML Engineer",
    "Machine Learning Intern", "AI Engineer", "DevOps Engineer", "SRE",
    "Software Architect", "Firmware Engineer", "Embedded Systems Intern",
    "QA Analyst", "Test Automation Intern", "Security Analyst",
    # "support engineer" is kept even though "customer support" drops
    "Customer Support Engineer", "Technical Support Engineer",
    # A designer noun with a builder noun, or a hardware designer
    "Frontend Developer / Web Designer", "PCB Designer", "Design Engineer",
    "Data Annotation Engineer", "Content Engineer",
    # No role word at all: kept, the filter only removes clear cases
    "Founding Engineer @ AI Legal Tech (m/f/d)", "Graduate Programme 2027",
    "Electronics Technician", "",
])
def test_technical_titles_kept(title: str) -> None:
    assert is_technical_role(title, "") is True


def test_word_boundaries() -> None:
    """Role words match whole words only."""
    assert is_technical_role("Salesforce Developer", "") is True   # not "sales"
    assert is_technical_role("Hardware Engineer", "") is True      # not "hr"
    assert is_technical_role("Accountability Analyst", "") is True  # not "account"
    assert is_technical_role("Legalese Parser Engineer", "") is True


def test_case_insensitive() -> None:
    assert is_technical_role("SALES DEVELOPMENT REPRESENTATIVE", "") is False
    assert is_technical_role("software ENGINEER", "") is True


def test_none_inputs() -> None:
    assert is_technical_role(None, None) is True  # type: ignore[arg-type]


_PRESALES_DESC = (
    "You will partner with account executives on pre-sales calls, run demos "
    "for prospects and help close deals."
)
_ENGINEERING_DESC = (
    "Design cloud architecture for our platform, own the Kubernetes setup "
    "and review pull requests."
)


@pytest.mark.parametrize("title", [
    "Solutions Architect", "Solutions Architecture Lead",
    "Senior Solutions Engineer - London", "Consulting Architect - Security",
])
def test_presales_title_reads_description(title: str) -> None:
    assert is_technical_role(title, _PRESALES_DESC) is False
    assert is_technical_role(title, _ENGINEERING_DESC) is True


def test_presales_needs_two_distinct_signals() -> None:
    one = "This role supports pre-sales. Presales experience helps."
    assert is_technical_role("Solutions Architect", one) is True
    two = "This role supports pre-sales and owns a quota."
    assert is_technical_role("Solutions Architect", two) is False


def test_presales_description_ignored_for_other_titles() -> None:
    assert is_technical_role("Backend Engineer", _PRESALES_DESC) is True


# ---------------------------------------------------------------------------
# Thin evidence
# ---------------------------------------------------------------------------
def test_generic_skills_are_in_the_ontology() -> None:
    from backend.matching.skill_extractor import get_default_extractor

    ontology = get_default_extractor().ontology
    for skill in GENERIC_SKILLS:
        assert skill in ontology.skills, skill


def test_specific_skill_count() -> None:
    assert MIN_SPECIFIC_SKILLS == 2
    assert specific_skill_count([]) == 0
    assert specific_skill_count(["Excel", "Git", "Agile"]) == 0
    assert specific_skill_count(["Excel", "SQL"]) == 1
    assert specific_skill_count(["Python", "SQL", "Git"]) == 2
    assert specific_skill_count(["Python", "Python"]) == 1


RESUME = "Data Analyst\nSQL, Python, Tableau, Excel and Git. 1 year of experience."


def test_run_funnel_drops_generic_only_jobs() -> None:
    jobs = [
        _job("office", "Operations Coordinator", "A", "You know Excel, Git and Agile."),
        _job("one", "Reporting Coordinator", "B", "You know SQL and Excel."),
        _job("real", "Junior Data Analyst", "C", "You know SQL, Python, Tableau and Excel."),
    ]
    final, stats = run_funnel(RESUME, jobs, k=10)
    assert [j["id"] for j in final] == ["real"]
    assert stats["stage4_count"] == 3  # the thin-evidence drop happens after stage 4


def test_run_funnel_drops_non_technical_titles() -> None:
    desc = "You know SQL, Python, Tableau and Excel."
    jobs = [
        _job("sdr", "Sales Development Representative", "A", desc),
        _job("assist", "Remote Office Assistant", "B", desc),
        _job("ok", "Junior Data Analyst", "C", desc),
    ]
    final, stats = run_funnel(RESUME, jobs, k=10)
    assert [j["id"] for j in final] == ["ok"]
    assert stats["stage4_count"] == 1


def test_score_jobs_is_not_screened() -> None:
    """The pooled evaluation scores a fixed pool with score_jobs: no drops."""
    pipeline_jobs = [
        {"id": "sdr", "title": "Sales Development Representative",
         "description": "You know Redis."},
        {"id": "office", "title": "Remote Office Assistant",
         "description": "You know Excel."},
    ]
    scored = score_jobs(RESUME, pipeline_jobs)
    assert [s["id"] for s in scored] == ["sdr", "office"]


def test_company_cap_ignores_case_and_spaces() -> None:
    desc = "You know SQL, Python, Tableau and Excel."
    jobs = [
        _job("1", "Junior Data Analyst", "Harmattan AI", desc),
        _job("2", "Data Analyst", "Harmattan Ai", desc),
        _job("3", "BI Analyst", "harmattan ai ", desc),
    ]
    final, _ = run_funnel(RESUME, jobs, k=10)
    assert len(final) == 2
