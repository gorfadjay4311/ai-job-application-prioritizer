"""Tests for the analysis pipeline (semantic + skill matching)."""

from __future__ import annotations

import pytest

# Import from backend
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from matching.pipeline import (
    analyze,
    split_job_blocks,
    EmptyDocumentError,
    JobAnalysis,
)
from matching.embeddings import embed_text
from matching.similarity import compute_cosine_similarity
from matching.skill_extractor import get_default_extractor


# ---------------------------------------------------------------------------
# Test EmptyDocumentError
# ---------------------------------------------------------------------------
class TestEmptyDocumentError:
    """Tests for EmptyDocumentError handling."""

    def test_blank_resume_raises(self) -> None:
        """Test that blank resume raises EmptyDocumentError."""
        jobs = [{"id": "j1", "title": "Job 1", "description": "Some description"}]
        with pytest.raises(EmptyDocumentError, match="Resume text is empty"):
            analyze("", jobs)

    def test_whitespace_resume_raises(self) -> None:
        """Test that whitespace-only resume raises EmptyDocumentError."""
        jobs = [{"id": "j1", "title": "Job 1", "description": "Some description"}]
        with pytest.raises(EmptyDocumentError, match="Resume text is empty"):
            analyze("   \n\t  ", jobs)

    def test_blank_job_description_raises(self) -> None:
        """Test that blank job description raises EmptyDocumentError with job title."""
        resume = "Python developer with SQL experience"
        jobs = [
            {"id": "j1", "title": "Python Developer", "description": "Valid description"},
            {"id": "j2", "title": "Data Analyst", "description": ""},
        ]
        with pytest.raises(EmptyDocumentError, match="Data Analyst"):
            analyze(resume, jobs)

    def test_whitespace_job_description_raises(self) -> None:
        """Test that whitespace-only job description raises EmptyDocumentError."""
        resume = "Python developer"
        jobs = [
            {"id": "j1", "title": "Frontend Dev", "description": "  \n\t  "},
        ]
        with pytest.raises(EmptyDocumentError, match="Frontend Dev"):
            analyze(resume, jobs)


# ---------------------------------------------------------------------------
# Test Ranking and Semantic Scores
# ---------------------------------------------------------------------------
class TestRanking:
    """Tests for ranking and semantic score ordering."""

    def test_ranks_are_1_to_n_and_non_increasing(self) -> None:
        """Test that ranks are 1..n and semantic_score is non-increasing."""
        resume = "Python developer with SQL and Docker experience"
        jobs = [
            {"id": "j1", "title": "Python Backend", "description": "Python, Django, PostgreSQL"},
            {"id": "j2", "title": "Data Analyst", "description": "SQL, Excel, Tableau, Python"},
            {"id": "j3", "title": "DevOps Engineer", "description": "Docker, Kubernetes, AWS, CI/CD"},
            {"id": "j4", "title": "Frontend Developer", "description": "React, TypeScript, JavaScript"},
        ]

        results = analyze(resume, jobs)

        assert len(results) == 4
        for i, analysis in enumerate(results):
            assert analysis.rank == i + 1
            if i > 0:
                # Semantic scores should be non-increasing (descending)
                assert results[i].semantic_score <= results[i - 1].semantic_score + 1e-10

    def test_ml_resume_ranks_ml_job_above_embedded(self) -> None:
        """Test that an ML resume ranks an ML job above an embedded-C job."""
        resume = (
            "Machine Learning Engineer with 3 years experience in PyTorch, "
            "TensorFlow, scikit-learn, BERT, CNN, and NLP. Published papers at NeurIPS."
        )
        jobs = [
            {"id": "j1", "title": "ML Engineer", "description": "PyTorch, TensorFlow, NLP, BERT, Deep Learning"},
            {"id": "j2", "title": "Embedded Engineer", "description": "C, C++, RTOS, Microcontrollers, ARM, Firmware"},
        ]

        results = analyze(resume, jobs)

        assert len(results) == 2
        # ML job should rank higher
        assert results[0].title == "ML Engineer"
        assert results[1].title == "Embedded Engineer"
        assert results[0].semantic_score > results[1].semantic_score


# ---------------------------------------------------------------------------
# Test Skill Matching
# ---------------------------------------------------------------------------
class TestSkillMatching:
    """Tests for skill matching within the pipeline."""

    def test_matched_missing_coverage_python_sql_docker(self) -> None:
        """Test matched/missing skills and coverage for Python/SQL/Docker resume."""
        resume = "Python SQL Docker"
        jobs = [
            {"id": "j1", "title": "Backend Engineer", "description": "Python, SQL, Kubernetes"},
        ]

        results = analyze(resume, jobs)

        assert len(results) == 1
        analysis = results[0]

        # Python and SQL should be matched
        assert "Python" in analysis.matched_skills
        assert "SQL" in analysis.matched_skills

        # Kubernetes should be missing
        assert "Kubernetes" in analysis.missing_skills

        # Coverage: 2 matched out of 3 required = 0.666...
        assert analysis.coverage is not None
        assert abs(analysis.coverage - 2/3) < 0.01  # ~0.67
        assert analysis.n_required == 3

    def test_job_with_no_recognized_skills_gives_coverage_none(self) -> None:
        """Test that a job with no recognized skills gives coverage=None."""
        resume = "Python developer"
        jobs = [
            {"id": "j1", "title": "Receptionist", "description": "Seeking a friendly person to greet visitors."},
        ]

        results = analyze(resume, jobs)

        assert len(results) == 1
        analysis = results[0]

        # No recognized skills in job -> coverage should be None
        assert analysis.coverage is None
        assert analysis.n_required == 0
        assert analysis.matched_skills == []
        assert analysis.missing_skills == []


# ---------------------------------------------------------------------------
# Test split_job_blocks
# ---------------------------------------------------------------------------
class TestSplitJobBlocks:
    """Tests for split_job_blocks function."""

    def test_three_blocks_one_blank_returns_two_jobs(self) -> None:
        """Test 3 blocks with one blank -> 2 jobs."""
        raw = """Title: Python Developer
Python, Django, PostgreSQL
---
  
---
Title: Data Analyst
SQL, Tableau, Python
"""

        jobs = split_job_blocks(raw)

        assert len(jobs) == 2

        # First job
        assert jobs[0]["id"] == "custom1"
        assert jobs[0]["title"] == "Python Developer"
        assert "Python" in jobs[0]["description"]
        assert "Django" in jobs[0]["description"]

        # Second job
        assert jobs[1]["id"] == "custom2"
        assert jobs[1]["title"] == "Data Analyst"
        assert "SQL" in jobs[1]["description"]
        assert "Tableau" in jobs[1]["description"]

    def test_title_prefix_stripped(self) -> None:
        """Test that 'Title:' prefix (case-insensitive) is stripped from title."""
        raw = """title:  Senior Python Engineer
Python, Django
---
TITLE: Data Scientist
Python, PyTorch
"""

        jobs = split_job_blocks(raw)

        assert len(jobs) == 2
        assert jobs[0]["title"] == "Senior Python Engineer"
        assert jobs[1]["title"] == "Data Scientist"

    def test_title_cut_to_60_chars(self) -> None:
        """Test that title is cut to 60 characters."""
        long_title = "A" * 70
        raw = f"""Title: {long_title}
Description here
"""

        jobs = split_job_blocks(raw)

        assert len(jobs) == 1
        assert len(jobs[0]["title"]) == 60

    def test_blank_blocks_skipped(self) -> None:
        """Test that blank blocks are skipped."""
        raw = """---
Title: Valid Job
Description
---
  
---
Another Job
Description
"""

        jobs = split_job_blocks(raw)

        assert len(jobs) == 2
        assert jobs[0]["id"] == "custom1"
        assert jobs[0]["title"] == "Valid Job"
        assert jobs[1]["id"] == "custom2"
        assert jobs[1]["title"] == "Another Job"


# ---------------------------------------------------------------------------
# Test JobAnalysis dataclass
# ---------------------------------------------------------------------------
class TestJobAnalysis:
    """Tests for JobAnalysis dataclass."""

    def test_job_analysis_fields(self) -> None:
        """Test that JobAnalysis has all required fields."""
        resume = "Python developer"
        jobs = [{"id": "j1", "title": "Python Dev", "description": "Python, SQL"}]

        results = analyze(resume, jobs)

        analysis = results[0]
        assert isinstance(analysis, JobAnalysis)
        assert hasattr(analysis, "rank")
        assert hasattr(analysis, "job_id")
        assert hasattr(analysis, "title")
        assert hasattr(analysis, "semantic_score")
        assert hasattr(analysis, "matched_skills")
        assert hasattr(analysis, "missing_skills")
        assert hasattr(analysis, "coverage")
        assert hasattr(analysis, "n_required")

    def test_stable_sort_preserves_order_for_ties(self) -> None:
        """Test that stable sort preserves original order for equal semantic scores."""
        # Use very similar job descriptions that might produce same score
        resume = "Generic text for testing"
        jobs = [
            {"id": "j1", "title": "Job A", "description": "Python developer needed"},
            {"id": "j2", "title": "Job B", "description": "Python developer needed"},
            {"id": "j3", "title": "Job C", "description": "Python developer needed"},
        ]

        results = analyze(resume, jobs)

        # All should have same semantic score (same description)
        # Original order should be preserved: j1, j2, j3
        assert results[0].job_id == "j1"
        assert results[1].job_id == "j2"
        assert results[2].job_id == "j3"
        assert results[0].rank == 1
        assert results[1].rank == 2
        assert results[2].rank == 3


# ---------------------------------------------------------------------------
# Test chunked parameter
# ---------------------------------------------------------------------------
class TestChunkedParameter:
    """Tests for the chunked parameter in analyze()."""

    def test_chunked_true_uses_embed_long_text(self) -> None:
        """Test that chunked=True uses embed_long_text (long text handling)."""
        # Create text longer than 256 word-pieces
        long_resume = "Python developer with machine learning experience. " * 60
        jobs = [{"id": "j1", "title": "ML Job", "description": "PyTorch, TensorFlow, Python"}]

        # Should not raise and should produce results
        results = analyze(long_resume, jobs, chunked=True)
        assert len(results) == 1
        assert results[0].semantic_score >= 0.0

    def test_chunked_false_uses_embed_text(self) -> None:
        """Test that chunked=False uses embed_text (truncates)."""
        long_resume = "Python developer with machine learning experience. " * 60
        jobs = [{"id": "j1", "title": "ML Job", "description": "PyTorch, TensorFlow, Python"}]

        # Should not raise and should produce results
        results = analyze(long_resume, jobs, chunked=False)
        assert len(results) == 1
        assert results[0].semantic_score >= 0.0
