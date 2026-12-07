"""Tests for deduplication utilities."""

from __future__ import annotations

from datetime import datetime, timezone
from jobfeed.schema import JobPosting
from jobfeed.dedupe import deduplicate_jobs, _make_exact_key, _normalize_text


def _make_job(
    id: str,
    source: str,
    title: str,
    company: str,
    location_text: str,
    description_text: str,
    attribution_text: str = "",
) -> JobPosting:
    """Create a minimal JobPosting for testing."""
    now = datetime.now(timezone.utc).isoformat()
    return JobPosting(
        id=id,
        source=source,
        title=title,
        company=company,
        location_text=location_text,
        remote=False,
        country_hint="",
        description_text=description_text,
        description_is_truncated=False,
        url="",
        apply_url="",
        posted_at=now,
        fetched_at=now,
        employment_type="",
        salary="",
        content_hash="",
        attribution_text=attribution_text or f"Source: {source}",
    )


class TestNormalizeText:
    """Tests for _normalize_text helper."""

    def test_lowercase(self) -> None:
        assert _normalize_text("Hello World") == "hello world"

    def test_strips_punctuation(self) -> None:
        assert _normalize_text("Hello, World!") == "hello world"
        assert _normalize_text("Python/Django") == "python django"

    def test_collapses_whitespace(self) -> None:
        assert _normalize_text("Hello   World") == "hello world"
        assert _normalize_text("Hello\n\tWorld") == "hello world"

    def test_empty_string(self) -> None:
        assert _normalize_text("") == ""
        assert _normalize_text(None) == ""


class TestExactKey:
    """Tests for _make_exact_key helper."""

    def test_same_company_title_location(self) -> None:
        job1 = _make_job("1", "a", "Python Dev", "TechCorp", "Berlin", "desc")
        job2 = _make_job("2", "b", "python dev", "techcorp", "berlin", "desc")
        assert _make_exact_key(job1) == _make_exact_key(job2)

    def test_different_company(self) -> None:
        job1 = _make_job("1", "a", "Python Dev", "TechCorp", "Berlin", "desc")
        job2 = _make_job("2", "b", "Python Dev", "OtherCorp", "Berlin", "desc")
        assert _make_exact_key(job1) != _make_exact_key(job2)

    def test_different_location(self) -> None:
        job1 = _make_job("1", "a", "Python Dev", "TechCorp", "Berlin", "desc")
        job2 = _make_job("2", "b", "Python Dev", "TechCorp", "Munich", "desc")
        assert _make_exact_key(job1) != _make_exact_key(job2)


class TestDeduplicateJobs:
    """Tests for deduplicate_jobs function."""

    def test_empty_list(self) -> None:
        assert deduplicate_jobs([]) == []

    def test_single_job(self) -> None:
        job = _make_job("1", "arbeitnow", "Python Dev", "TechCorp", "Berlin", "Description")
        result = deduplicate_jobs([job])
        assert len(result) == 1
        assert result[0].id == "1"

    def test_exact_duplicate_keeps_longer_description(self) -> None:
        """Two jobs with same company/title/location - keep longer description."""
        job1 = _make_job(
            "1", "arbeitnow", "Python Dev", "TechCorp", "Berlin",
            "Short desc", "Arbeitnow"
        )
        job2 = _make_job(
            "2", "remotive", "Python Dev", "TechCorp", "Berlin",
            "Much longer description with more details about the role and requirements", "Remotive"
        )
        
        result = deduplicate_jobs([job1, job2])
        
        assert len(result) == 1
        assert result[0].id == "2"  # job2 has longer description
        assert "Arbeitnow" in result[0].attribution_text
        assert "Remotive" in result[0].attribution_text

    def test_exact_duplicate_different_source_merges_attribution(self) -> None:
        """Sources should be merged in attribution_text."""
        job1 = _make_job("1", "arbeitnow", "Python Dev", "TechCorp", "Berlin", "Desc", "Arbeitnow")
        job2 = _make_job("2", "remotive", "Python Dev", "TechCorp", "Berlin", "Desc", "Remotive")
        
        result = deduplicate_jobs([job1, job2])
        
        assert len(result) == 1
        assert "Arbeitnow" in result[0].attribution_text
        assert "Remotive" in result[0].attribution_text

    def test_distinct_jobs_all_kept(self) -> None:
        """Jobs with different companies should all be kept."""
        job1 = _make_job("1", "a", "Python Dev", "TechCorp", "Berlin", 
                         "Python developer with Django and PostgreSQL experience building REST APIs")
        job2 = _make_job("2", "b", "Java Dev", "OtherCorp", "Munich", 
                         "Java developer with Spring Boot and Microservices experience")
        job3 = _make_job("3", "c", "Go Dev", "ThirdCorp", "Hamburg", 
                         "Go developer with Kubernetes and Docker experience building cloud services")
        
        result = deduplicate_jobs([job1, job2, job3])
        
        assert len(result) == 3

    def test_near_duplicate_same_description_different_formatting(self) -> None:
        """Near-duplicates with same content but different formatting."""
        desc1 = "We are looking for a Python developer with Django experience. You will build APIs and work with PostgreSQL."
        desc2 = "We are looking for a Python developer with Django experience.  You will build APIs and work with PostgreSQL."  # Extra space
        
        job1 = _make_job("1", "arbeitnow", "Python Dev", "TechCorp", "Berlin", desc1, "Arbeitnow")
        job2 = _make_job("2", "remotive", "Python Dev", "OtherCorp", "Munich", desc2, "Remotive")
        
        result = deduplicate_jobs([job1, job2])
        
        # Should be detected as near-duplicate (similarity > 0.90)
        assert len(result) == 1
        assert "Arbeitnow" in result[0].attribution_text
        assert "Remotive" in result[0].attribution_text

    def test_near_duplicate_different_jobs_not_merged(self) -> None:
        """Jobs with different descriptions should not be merged."""
        job1 = _make_job("1", "a", "Python Dev", "TechCorp", "Berlin", "Python Django PostgreSQL API development", "A")
        job2 = _make_job("2", "b", "Java Dev", "OtherCorp", "Munich", "Java Spring Boot Microservices Kubernetes", "B")
        
        result = deduplicate_jobs([job1, job2])
        
        assert len(result) == 2

    def test_mixed_exact_and_near_duplicates(self) -> None:
        """Test with exact duplicates and near-duplicates mixed."""
        # Exact duplicate group (same company, title, location)
        job1a = _make_job("1a", "arbeitnow", "Python Dev", "TechCorp", "Berlin", "Short", "Arbeitnow")
        job1b = _make_job("1b", "remotive", "Python Dev", "TechCorp", "Berlin", "Longer description here", "Remotive")
        
        # Near duplicate group (different company but similar description)
        job2a = _make_job("2a", "arbeitnow", "Python Engineer", "StartupA", "Berlin", "Python Django REST API PostgreSQL", "Arbeitnow")
        job2b = _make_job("2b", "remotive", "Python Developer", "StartupB", "Munich", "Python Django REST API PostgreSQL", "Remotive")
        
        # Distinct job
        job3 = _make_job("3", "arbeitnow", "Data Scientist", "DataCorp", "Hamburg", "Python PyTorch Machine Learning", "Arbeitnow")
        
        result = deduplicate_jobs([job1a, job1b, job2a, job2b, job3])
        
        # Should have 3 unique jobs: 1 from exact group, 1 from near-dup group, 1 distinct
        assert len(result) == 3
        
        # Check attributions merged
        for job in result:
            if job.company == "TechCorp":
                assert "Arbeitnow" in job.attribution_text
                assert "Remotive" in job.attribution_text
            elif job.company in ("StartupA", "StartupB"):
                assert "Arbeitnow" in job.attribution_text
                assert "Remotive" in job.attribution_text

    def test_empty_description_handled(self) -> None:
        """Jobs with empty descriptions should not cause errors."""
        job1 = _make_job("1", "a", "Python Dev", "TechCorp", "Berlin", "", "A")
        job2 = _make_job("2", "b", "Java Dev", "OtherCorp", "Munich", "Some description", "B")
        
        result = deduplicate_jobs([job1, job2])
        
        assert len(result) == 2

    def test_case_insensitive_company_title(self) -> None:
        """Exact matching should be case-insensitive."""
        job1 = _make_job("1", "a", "PYTHON DEV", "TECHCORP", "BERLIN", "Desc", "A")
        job2 = _make_job("2", "b", "python dev", "techcorp", "berlin", "Desc", "B")
        
        result = deduplicate_jobs([job1, job2])
        
        assert len(result) == 1
        assert "A" in result[0].attribution_text
        assert "B" in result[0].attribution_text

    def test_punctuation_ignored_in_exact_match(self) -> None:
        """Punctuation should be ignored in exact matching."""
        job1 = _make_job("1", "a", "Python Dev", "TechCorp, Inc.", "Berlin", "Desc", "A")
        job2 = _make_job("2", "b", "Python Dev", "TechCorp Inc", "Berlin", "Desc", "B")
        
        result = deduplicate_jobs([job1, job2])
        
        assert len(result) == 1

    def test_keeps_longest_description_in_near_duplicate(self) -> None:
        """In near-duplicate group, keep the job with longest description."""
        # Short is a prefix of long, and the extra text adds one new content term,
        # so TF-IDF cosine similarity is ~0.956, clearly above the 0.90 threshold.
        base = "Python developer needed with Django Flask FastAPI PostgreSQL Redis AWS experience strong testing skills required build scalable web applications work talented team"
        short_desc = base
        long_desc = base + " Apply now."

        job1 = _make_job("1", "a", "Python Dev", "CorpA", "Berlin", short_desc, "A")
        job2 = _make_job("2", "b", "Python Engineer", "CorpB", "Munich", long_desc, "B")

        result = deduplicate_jobs([job1, job2])

        assert len(result) == 1
        assert result[0].id == "2"  # job2 has longer description
        assert "A" in result[0].attribution_text
        assert "B" in result[0].attribution_text

    def test_appended_paragraph_below_threshold_not_merged(self) -> None:
        """A prefix plus a paragraph of new terms drops below 0.90 and stays separate.

        This was the original fixture of the test above. Its similarity is ~0.80,
        so the 0.90 threshold correctly keeps the two postings apart.
        """
        base = "Python developer needed with Django Flask FastAPI PostgreSQL Redis AWS experience strong testing skills required build scalable web applications work talented team"
        long_desc = base + " additional details about the role and company culture more information here"

        job1 = _make_job("1", "a", "Python Dev", "CorpA", "Berlin", base, "A")
        job2 = _make_job("2", "b", "Python Engineer", "CorpB", "Munich", long_desc, "B")

        result = deduplicate_jobs([job1, job2])

        assert len(result) == 2