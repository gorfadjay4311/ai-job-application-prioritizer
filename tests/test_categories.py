"""Tests for the job category layer (jobfeed/categories.py)."""

from __future__ import annotations

from types import SimpleNamespace

from jobfeed.categories import (
    BY_SLUG,
    CATEGORIES,
    GROUPS,
    TECH_SLUGS,
    categorize,
    category_counts,
    jobs_in,
    suggest_categories,
)


def _job(title: str, category: str = "") -> dict:
    return {"id": title, "title": title, "category": category}


def test_every_category_has_a_known_group_and_unique_slug():
    slugs = [c.slug for c in CATEGORIES]
    assert len(slugs) == len(set(slugs))
    assert all(c.group in GROUPS for c in CATEGORIES)
    assert "data-entry" in BY_SLUG and "other" in BY_SLUG


def test_title_decides_before_the_source_hint():
    assert categorize(_job("Data Entry Clerk")).slug == "data-entry"
    assert categorize(_job("Customer Support Specialist")).slug == "customer-service"
    # The title wins over a misleading source tag.
    assert categorize(_job("Frontend Developer", "Sales")).slug == "frontend"


def test_source_hint_is_used_when_the_title_is_vague():
    assert categorize(_job("Team Member", "Marketing")).slug == "marketing"


def test_unknown_job_falls_back_to_other():
    assert categorize(_job("Chief Vibes Officer")).slug == "other"


def test_works_with_objects_as_well_as_dicts():
    job = SimpleNamespace(id="1", title="Machine Learning Engineer", category="")
    assert categorize(job).slug in TECH_SLUGS


def test_counts_and_filtering_agree():
    jobs = [_job("Data Entry Clerk"), _job("Data Entry Operator"), _job("Sales Executive")]
    counts = category_counts(jobs)
    assert counts["data-entry"] == 2 and counts["sales"] == 1
    assert len(jobs_in(jobs, ["data-entry"])) == 2
    assert jobs_in(jobs, []) == []


def test_suggestions_follow_the_resume_title():
    resume = "Frontend Developer\nReact, TypeScript, CSS. Built web apps in React."
    assert suggest_categories(resume)[0] == "frontend"


def test_generic_words_do_not_pull_in_a_non_technical_lane():
    # "design" here is circuit design, not graphic design.
    resume = ("Priya Patel\nEmbedded Systems Engineer\npriya@example.com\n"
              "Skills: PCB design, firmware in C, STM32, RTOS.")
    assert "graphic-design" not in suggest_categories(resume)


def test_non_technical_lane_suggested_when_the_title_names_it():
    resume = "Customer Service Representative\nHandled 60 tickets a day in Zendesk."
    assert suggest_categories(resume)[0] == "customer-service"
