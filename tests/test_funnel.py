import pytest
from jobfeed.schema import JobPosting
from jobfeed.funnel import run_funnel

def create_mock_job(id: str, title: str, company: str, desc: str) -> JobPosting:
    return JobPosting(
        id=id, source="test", title=title, company=company,
        location_text="Remote", remote=True, country_hint="US",
        description_text=desc, description_is_truncated=False,
        url="https://test.com", apply_url="https://test.com",
        posted_at="2026-12-07", fetched_at="2026-12-07",
        employment_type="Full-time", salary="", content_hash="",
        attribution_text="Test"
    )

def test_empty_pool():
    final, stats = run_funnel("Python developer", [])
    assert final == []
    assert stats["raw_count"] == 0
    assert stats["final_count"] == 0

def test_pool_smaller_than_k():
    jobs = [
        create_mock_job("1", "Python Dev", "Company A", "Need Python and SQL."),
        # Two non-generic skills (SQL, Tableau); Excel alone would not count.
        create_mock_job("2", "Data Analyst", "Company B", "Need SQL, Tableau and Excel.")
    ]
    final, stats = run_funnel("Python and SQL expert", jobs, k=10)
    assert len(final) == 2
    assert stats["raw_count"] == 2
    assert stats["stage4_count"] == 2

def test_company_cap():
    jobs = [
        create_mock_job("1", "Python Dev", "Google", "Need Python and SQL."),
        create_mock_job("2", "Python Dev 2", "Google", "Need Python and SQL."),
        create_mock_job("3", "Python Dev 3", "Google", "Need Python and SQL."),
        create_mock_job("4", "Python Dev 4", "Microsoft", "Need Python and SQL."),
    ]
    # All will match perfectly, but Google should be capped at 2
    final, stats = run_funnel("Python and SQL expert", jobs, k=10)
    assert len(final) == 3
    google_count = sum(1 for j in final if j["company"] == "Google")
    assert google_count == 2

def test_hard_drop_zero_skill_jobs():
    jobs = [
        # High semantic (context match) but zero skills -> Should be HARD DROPPED
        create_mock_job("1", "Software Engineer", "A", "Build cool things with our amazing team."),
        # Perfect skill coverage -> Should be kept
        create_mock_job("2", "Python Developer", "B", "Must know Python, SQL, Django, and Docker."),
    ]
    # Resume has Python/SQL/Django/Docker
    final, stats = run_funnel("Python SQL Django Docker", jobs, k=10)
    
    # Job 1 should be dropped (n_required == 0). Only Job 2 should remain.
    assert len(final) == 1
    assert final[0]["title"] == "Python Developer"