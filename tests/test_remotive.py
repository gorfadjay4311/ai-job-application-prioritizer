"""Tests for Remotive adapter."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch, MagicMock

from jobfeed.sources.remotive import RemotiveAdapter
from jobfeed.schema import JobPosting


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "remotive.json"


def load_fixture() -> dict:
    """Load the Remotive fixture data."""
    with open(FIXTURE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def test_remotive_adapter_parses_fixture() -> None:
    """Test that the adapter correctly parses the fixture."""
    adapter = RemotiveAdapter()
    fixture = load_fixture()

    with patch("jobfeed.sources.remotive.urlopen") as mock_urlopen:
        mock_response = MagicMock()
        mock_response.status = 200
        mock_response.read.return_value = json.dumps(fixture).encode("utf-8")
        mock_response.__enter__ = MagicMock(return_value=mock_response)
        mock_response.__exit__ = MagicMock(return_value=None)
        mock_urlopen.return_value = mock_response

        results = adapter.fetch(max_items=10)

    assert len(results) == 3

    # Check first job
    job1 = results[0]
    assert isinstance(job1, JobPosting)
    assert job1.id == "remotive:12345"
    assert job1.source == "remotive"
    assert job1.title == "Senior Python Developer"
    assert job1.company == "TechStart Inc"
    assert job1.location_text == "USA"
    assert job1.remote is True
    assert job1.country_hint == ""
    # HTML should be stripped
    assert "Senior Python Developer" in job1.description_text
    assert "5+ years Python experience" in job1.description_text
    assert "<p>" not in job1.description_text
    assert "<strong>" not in job1.description_text
    assert job1.url == "https://remotive.com/jobs/12345"
    assert job1.apply_url == "https://remotive.com/jobs/12345"
    assert job1.posted_at == "2024-01-15T10:30:00Z"
    assert job1.employment_type == "full_time"
    assert job1.salary == "$100,000 - $150,000"
    assert job1.attribution_text == "Remotive - https://remotive.com/jobs/12345"

    # Check second job
    job2 = results[1]
    assert job2.id == "remotive:67890"
    assert job2.title == "Junior Frontend Developer"
    assert job2.company == "WebCo"
    assert job2.location_text == "Europe"

    # Check third job
    job3 = results[2]
    assert job3.id == "remotive:11111"
    assert job3.title == "DevOps Engineer"
    assert job3.employment_type == "contract"
    assert job3.salary == ""


def test_remotive_adapter_returns_empty_on_http_error() -> None:
    """Test that adapter returns [] on HTTP error (e.g., 500)."""
    adapter = RemotiveAdapter()

    with patch("jobfeed.sources.remotive.urlopen") as mock_urlopen:
        mock_response = MagicMock()
        mock_response.status = 500
        mock_response.__enter__ = MagicMock(return_value=mock_response)
        mock_response.__exit__ = MagicMock(return_value=None)
        mock_urlopen.return_value = mock_response

        results = adapter.fetch(max_items=10)

    assert results == []


def test_remotive_adapter_returns_empty_on_network_error() -> None:
    """Test that adapter returns [] on network error."""
    adapter = RemotiveAdapter()

    with patch("jobfeed.sources.remotive.urlopen") as mock_urlopen:
        from urllib.error import URLError
        mock_urlopen.side_effect = URLError("Connection failed")

        results = adapter.fetch(max_items=10)

    assert results == []


def test_remotive_adapter_respects_max_items() -> None:
    """Test that adapter respects max_items limit."""
    adapter = RemotiveAdapter()
    fixture = load_fixture()

    with patch("jobfeed.sources.remotive.urlopen") as mock_urlopen:
        mock_response = MagicMock()
        mock_response.status = 200
        mock_response.read.return_value = json.dumps(fixture).encode("utf-8")
        mock_response.__enter__ = MagicMock(return_value=mock_response)
        mock_response.__exit__ = MagicMock(return_value=None)
        mock_urlopen.return_value = mock_response

        results = adapter.fetch(max_items=2)

    assert len(results) == 2
    assert results[0].id == "remotive:12345"
    assert results[1].id == "remotive:67890"


def test_remotive_strip_html() -> None:
    """Test HTML stripping utility."""
    adapter = RemotiveAdapter()

    assert adapter._strip_html("<p>Hello <strong>World</strong></p>") == "Hello World"
    assert adapter._strip_html("No HTML here") == "No HTML here"
    assert adapter._strip_html("") == ""
    assert adapter._strip_html(None) == ""
    assert adapter._strip_html("<div><span>Nested</span></div>") == "Nested"

def test_remotive_role_title_company_is_cleaned() -> None:
    """Remotive uses the same company-name guard as Arbeitnow."""
    item = {
        "id": 7, "title": "Backend Engineer", "company_name": "Senior Backend Engineer",
        "candidate_required_location": "Worldwide",
        "description": "<p>About Us Acme Robotics is hiring.</p>",
        "url": "https://remotive.com/x", "publication_date": "2026-12-08",
        "job_type": "full_time", "salary": "",
    }
    job = RemotiveAdapter()._parse_job(item, "2026-12-08T00:00:00+00:00")
    assert job.company == "Acme Robotics"

    item["company_name"] = "Acme Robotics Inc."
    job = RemotiveAdapter()._parse_job(item, "2026-12-08T00:00:00+00:00")
    assert job.company == "Acme Robotics Inc."
