"""Tests for dashboard insights (jobfeed/insights.py)."""

from __future__ import annotations

from jobfeed.insights import MINUTES_PER_POSTING, skill_payoff, time_saved


def test_time_saved_counts_only_skipped_postings():
    out = time_saved(200, 12)
    assert out["skipped"] == 188
    assert out["minutes"] == 188 * MINUTES_PER_POSTING
    assert out["hours"] == round(188 * MINUTES_PER_POSTING / 60, 1)


def test_time_saved_handles_odd_input():
    assert time_saved(0, 0)["minutes"] == 0
    assert time_saved(5, 50)["skipped"] == 0  # shortlist can't exceed the pool
    assert time_saved(None, None)["skipped"] == 0


def _job(matched, missing, tier, exp=1.0):
    return {"matched_skills": matched, "missing_skills": missing, "tier": tier,
            "n_required": len(matched) + len(missing), "experience_alignment": exp}


def test_skill_payoff_ranks_the_skill_that_moves_most_jobs_up():
    results = [
        _job(["Python", "SQL"], ["Docker"], 2),
        _job(["Python"], ["Docker", "AWS"], 3),
        _job(["Python", "SQL", "Git"], ["Kubernetes"], 2),
    ]
    rows = skill_payoff(results)
    skills = [r["skill"] for r in rows]
    assert skills[0] == "Docker"
    docker = rows[0]
    assert docker["jobs"] == 2
    assert docker["upgrades"] >= 1
    assert {"effort_weeks", "demand", "verdict", "estimated"} <= set(docker)


def test_skill_payoff_ignores_jobs_with_nothing_missing():
    assert skill_payoff([_job(["Python"], [], 1), "not a dict"]) == []


def test_skill_payoff_respects_the_limit():
    results = [_job([], [f"S{i}" for i in range(10)], 3)]
    assert len(skill_payoff(results, limit=4)) == 4
