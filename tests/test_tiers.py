"""Tests for the hybrid score, tiers and experience/title helpers in jobfeed.funnel."""

from __future__ import annotations

import pytest

from experiments.generate_pool import SAMPLE_RESUMES
from jobfeed.funnel import (
    MIN_SKILLS_FOR_TIER1,
    TIER_LABELS,
    WEIGHTS,
    classify_tier,
    experience_alignment,
    extract_required_years,
    extract_resume_title,
    extract_resume_years,
    extract_years,
    hybrid_score,
    run_funnel,
    score_jobs,
)
from jobfeed.schema import JobPosting
from jobfeed.skills_meta import VERDICT_ORDER


def _job(id: str, title: str, company: str, desc: str) -> JobPosting:
    return JobPosting(
        id=id, source="test", title=title, company=company,
        location_text="Remote", remote=True, country_hint="US",
        description_text=desc, description_is_truncated=False,
        url="https://test.com", apply_url="https://test.com",
        posted_at="2026-12-07", fetched_at="2026-12-07",
        employment_type="Full-time", salary="", content_hash="",
        attribution_text="Test",
    )


# --- classify_tier -----------------------------------------------------------

@pytest.mark.parametrize(
    "overlap,exp,tier",
    [
        (0.75, 1.0, 1),
        (1.0, 1.0, 1),
        (0.71, 1.0, 1),
        (0.70, 1.0, 2),   # exactly 0.70 is not > 0.70
        (0.40, 1.0, 2),   # exactly 0.40 is not < 0.40
        (0.39, 1.0, 3),
        (0.55, 1.0, 2),
        (0.90, 0.5, 2),   # strong skills, experience a year short
        (0.90, 0.0, 2),   # strong skills, experience far short
        (0.30, 0.5, 3),   # precedence: skills decide Tier 3 first
        (0.30, 1.0, 3),
        (0.0, 1.0, 3),
    ],
)
def test_classify_tier(overlap, exp, tier):
    assert classify_tier(overlap, exp) == tier


# --- Tier 1 confidence guard (n_required) ------------------------------------

def test_min_skills_for_tier1_is_three():
    assert MIN_SKILLS_FOR_TIER1 == 3


@pytest.mark.parametrize(
    "overlap,exp,n_required,tier",
    [
        (1.0, 1.0, 1, 2),     # "Remote Office Assistant": only Excel recognised
        (1.0, 1.0, 2, 2),     # two skills, both matched: still not trusted
        (1.0, 1.0, 3, 1),     # three skills is enough evidence
        (0.75, 1.0, 4, 1),
        (1.0, 1.0, 0, 2),     # zero skills never reaches Tier 1 (run_funnel drops it anyway)
        (0.30, 1.0, 1, 3),    # the guard caps at Tier 2, it never lifts Tier 3
        (0.90, 0.5, 5, 2),    # experience rule unchanged
        (1.0, 1.0, None, 1),  # None keeps the two-argument behaviour
    ],
)
def test_classify_tier_confidence_guard(overlap, exp, n_required, tier):
    assert classify_tier(overlap, exp, n_required) == tier


def test_classify_tier_two_argument_call_unchanged():
    assert classify_tier(1.0, 1.0) == 1
    assert classify_tier(1.0, 1.0, n_required=None) == 1


def test_score_jobs_caps_thin_jobs_at_tier2():
    """One recognised skill, fully matched, is Tier 2 rather than Top priority."""
    pool = [
        {"id": "thin", "title": "Remote Office Assistant",
         "description": "Keep our office running. Daily reporting in Excel."},
        {"id": "rich", "title": "Python Developer",
         "description": "Python, SQL, Django and Docker."},
    ]
    resume = RESUME + "\nSkills: Excel"
    by_id = {s["id"]: s for s in score_jobs(resume, pool)}
    assert by_id["thin"]["n_required"] == 1
    assert by_id["thin"]["skill_overlap"] == 1.0
    assert by_id["thin"]["experience_alignment"] > 0.5  # would be Tier 1 without the guard
    assert by_id["thin"]["tier"] == 2
    assert by_id["rich"]["n_required"] >= MIN_SKILLS_FOR_TIER1


def test_tier_labels():
    assert TIER_LABELS == {
        1: "Top priority",
        2: "Good fit, learn a skill",
        3: "Needs a few skills",
    }


# --- hybrid_score ------------------------------------------------------------

def test_weights_sum_to_one():
    assert WEIGHTS == {"skill_overlap": 0.40, "semantic": 0.30, "experience": 0.20, "title": 0.10}
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)
    assert hybrid_score(1, 1, 1, 1) == pytest.approx(1.0)
    assert hybrid_score(0, 0, 0, 0) == 0.0


def test_each_weight_isolated():
    assert hybrid_score(1, 0, 0, 0) == pytest.approx(0.40)
    assert hybrid_score(0, 1, 0, 0) == pytest.approx(0.30)
    assert hybrid_score(0, 0, 1, 0) == pytest.approx(0.20)
    assert hybrid_score(0, 0, 0, 1) == pytest.approx(0.10)
    assert hybrid_score(0.5, 0.6, 0.5, 0.2) == pytest.approx(0.2 + 0.18 + 0.1 + 0.02)


def test_hybrid_score_clips_inputs():
    assert hybrid_score(1.5, -0.2, 2.0, -1.0) == pytest.approx(0.40 + 0.20)


# --- extract_years -----------------------------------------------------------

@pytest.mark.parametrize(
    "text,expected",
    [
        ("4 years of experience", 4.0),
        ("3+ years with Python", 3.0),
        ("3-5 yrs experience", 3.0),
        ("3 – 5 years", 3.0),
        ("2 to 4 years", 2.0),
        ("1 year internship", 1.0),
        ("1.5 years", 1.5),
        ("two years of experience", 2.0),
    ],
)
def test_extract_years_finds_counts(text, expected):
    assert extract_years(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Strong Python 3 skills",
        "24/7 on-call support",
        "Salary $120,000 per year",
        "Pay: 50k a year",
        "A 4-year degree in CS",
        "Company founded 10 years ago",
        "Grew 3x in the past 5 years",
        "Over 100 years in business",
        "Since 2024 year on year growth",
        "",
    ],
)
def test_extract_years_false_positives(text):
    assert extract_years(text) is None


def test_extract_years_modes():
    text = "Python (3+ years), JavaScript (2 years), 5 years overall"
    assert extract_years(text) == 5.0
    assert extract_resume_years(text) == 5.0
    assert extract_years(text, mode="min") == 2.0
    assert extract_required_years("3-5 years of backend experience") == 3.0
    with pytest.raises(ValueError):
        extract_years(text, mode="avg")


# --- experience_alignment ----------------------------------------------------

@pytest.mark.parametrize(
    "resume,required,expected",
    [
        (None, None, 1.0),
        (2.0, None, 1.0),
        (3.0, 3.0, 1.0),
        (4.0, 3.0, 1.0),
        (2.0, 3.0, 0.5),
        (1.0, 1.5, 0.5),
        (1.0, 3.0, 0.0),
        (None, 1.0, 0.5),   # no years on resume counts as 0 (fresh graduate)
        (None, 2.0, 0.0),
    ],
)
def test_experience_alignment(resume, required, expected):
    assert experience_alignment(resume, required) == expected


# --- extract_resume_title ----------------------------------------------------

def test_extract_resume_title_personas():
    titles = {name: extract_resume_title(text) for name, text in SAMPLE_RESUMES.items()}
    assert titles == {
        "Software Developer Resume": "Software Developer",
        "ML / Data Scientist Resume": "Machine Learning Engineer",
        "Data Analyst Resume": "Data Analyst",
        "Frontend Developer Resume": "Frontend Engineer",
        "Embedded Systems Resume": "Embedded Systems Engineer",
    }


def test_extract_resume_title_edge_cases():
    assert extract_resume_title("") == ""
    assert extract_resume_title("Jane Doe\njane@x.com\nSkills: Python") == ""
    long_line = "Experienced Python developer with 4 years working on web apps and APIs"
    assert extract_resume_title("Bob\n" + long_line) == ""
    assert extract_resume_title("Title: Data Scientist\nMore") == "Data Scientist"
    # Only the first 5 non-empty lines are scanned.
    text = "a\nb\nc\nd\ne\nSoftware Engineer"
    assert extract_resume_title(text) == ""


def test_persona_years():
    assert extract_resume_years(SAMPLE_RESUMES["Software Developer Resume"]) == 4.0
    assert extract_resume_years(SAMPLE_RESUMES["Embedded Systems Resume"]) == 1.0


# --- score_jobs / run_funnel -------------------------------------------------

CONTRACT_KEYS = {
    "id", "title", "company", "url", "source", "priority_score", "semantic_score",
    "coverage", "matched_skills", "missing_skills", "hybrid_score", "tier",
    "tier_label", "skill_overlap", "experience_alignment", "resume_years",
    "required_years", "title_match", "missing_count", "effort_chance",
}

RESUME = "Python Developer\nPython SQL Django Docker, 2 years of experience."


def _pool() -> list[JobPosting]:
    return [
        _job("1", "Python Developer", "A", "Must know Python, SQL, Django and Docker."),
        _job("2", "Backend Developer", "B", "Python, SQL, Kubernetes, Kafka, Terraform, Go. 3 years experience."),
        _job("3", "Data Engineer", "C", "Python, SQL, Django. Need 3 years of experience."),
        _job("4", "Frontend Developer", "D", "React, TypeScript, CSS, HTML and Figma."),
        _job("5", "Junior Python Dev", "E", "Python SQL Docker Django Flask."),
    ]


def test_run_funnel_contract_keys_and_sorted():
    final, stats = run_funnel(RESUME, _pool(), k=10)
    assert final
    for item in final:
        assert CONTRACT_KEYS <= set(item)
        assert item["priority_score"] == item["hybrid_score"]
        assert 0.0 <= item["hybrid_score"] <= 1.0
        assert item["tier"] in (1, 2, 3)
        assert item["tier_label"] == TIER_LABELS[item["tier"]]
        assert item["missing_count"] == len(item["missing_skills"])
        for card in item["effort_chance"]:
            assert set(card) == {"skill", "effort_weeks", "demand", "verdict", "estimated"}
    keys = [(i["tier"], -i["hybrid_score"]) for i in final]
    assert keys == sorted(keys)
    assert set(stats) >= {"raw_count", "stage4_count", "final_count", "tier_counts"}
    assert sum(stats["tier_counts"].values()) == stats["final_count"] == len(final)


def test_run_funnel_tiers_expected():
    final, _ = run_funnel(RESUME, _pool(), k=10)
    by_id = {i["id"]: i for i in final}
    assert by_id["1"]["tier"] == 1
    # Full skill match but 3 years required vs 2 on resume -> experience 0.5 -> Tier 2.
    assert by_id["3"]["experience_alignment"] == 0.5
    assert by_id["3"]["tier"] == 2
    assert by_id["4"]["tier"] == 3
    assert final[0]["tier"] == 1


def test_score_is_stable_across_batches():
    """A job's hybrid score must not depend on the other jobs in the batch."""
    pool = [
        {"id": j.id, "title": j.title, "description": j.description_text} for j in _pool()
    ]
    full = {s["id"]: s["hybrid_score"] for s in score_jobs(RESUME, pool)}
    alone = score_jobs(RESUME, [pool[0]])[0]["hybrid_score"]
    assert alone == pytest.approx(full["1"], abs=1e-6)


def test_score_jobs_keeps_order_and_no_drops():
    pool = [
        {"id": "x", "title": "Software Engineer", "description": "Build cool things with our team."},
        {"id": "y", "title": "Python Developer", "description": "Python and SQL."},
    ]
    out = score_jobs(RESUME, pool)
    assert [s["id"] for s in out] == ["x", "y"]
    assert out[0]["n_required"] == 0 and out[0]["skill_overlap"] == 0.0
    assert out[0]["tier"] == 3


def test_effort_chance_quick_wins_first():
    final, _ = run_funnel(RESUME, _pool(), k=10)
    by_id = {i["id"]: i for i in final}
    cards = by_id["2"]["effort_chance"]
    assert {c["skill"] for c in cards} == set(by_id["2"]["missing_skills"])
    order = [VERDICT_ORDER[c["verdict"]] for c in cards]
    assert order == sorted(order)
