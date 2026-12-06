"""Tests for TF-IDF baseline."""

from __future__ import annotations

import pytest

# Import from experiments
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "experiments"))

from baselines import rank_jobs_tfidf


def test_identical_documents_cosine_is_one() -> None:
    """Test that identical documents have cosine similarity of 1.0."""
    resume = "Python developer with SQL and Docker experience"
    job_descriptions = [resume]  # Identical to resume

    scores = rank_jobs_tfidf(resume, job_descriptions)

    assert len(scores) == 1
    assert abs(scores[0] - 1.0) < 1e-10


def test_empty_job_list_returns_empty() -> None:
    """Test that empty job descriptions list returns empty scores."""
    resume = "Python developer"
    scores = rank_jobs_tfidf(resume, [])
    assert scores == []


def test_different_documents_lower_similarity() -> None:
    """Test that different documents have lower similarity."""
    resume = "Python developer with machine learning"
    job_descriptions = [
        "Python developer with machine learning",  # Same - should be 1.0
        "Java developer with Spring Boot",        # Different - should be < 1.0
    ]

    scores = rank_jobs_tfidf(resume, job_descriptions)

    assert len(scores) == 2
    assert abs(scores[0] - 1.0) < 1e-10  # Identical
    assert scores[1] < 1.0               # Different