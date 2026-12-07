"""Tests for Arbeitnow adapter."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from jobfeed.sources.arbeitnow import (
    COMPANY_NOT_LISTED,
    ArbeitnowAdapter,
    clean_company_name,
    looks_like_role_title,
)
from jobfeed.schema import JobPosting


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "arbeitnow.json"


def load_fixture() -> dict:
    """Load the Arbeitnow fixture data."""
    with open(FIXTURE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def test_arbeitnow_adapter_parses_fixture() -> None:
    """Test that the adapter correctly parses the fixture."""
    adapter = ArbeitnowAdapter()
    fixture = load_fixture()

    # Mock the urlopen to return our fixture
    with patch("jobfeed.sources.arbeitnow.urlopen") as mock_urlopen:
        mock_response = MagicMock()
        mock_response.status = 200
        mock_response.read.return_value = json.dumps(fixture).encode("utf-8")
        mock_response.__enter__ = MagicMock(return_value=mock_response)
        mock_response.__exit__ = MagicMock(return_value=None)
        mock_urlopen.return_value = mock_response

        results = adapter.fetch(max_items=10)

    assert len(results) == 2

    # Check first job
    job1 = results[0]
    assert isinstance(job1, JobPosting)
    assert job1.id == "arbeitnow:senior-python-engineer-abc123"
    assert job1.source == "arbeitnow"
    assert job1.title == "Senior Python Engineer"
    assert job1.company == "TechCorp GmbH"
    assert job1.location_text == "Berlin, Germany"
    assert job1.remote is True
    assert job1.country_hint == "DE"
    # HTML should be stripped
    assert "Senior Python Engineer" in job1.description_text
    assert "5+ years Python experience" in job1.description_text
    assert "<p>" not in job1.description_text
    assert "<strong>" not in job1.description_text
    assert job1.url == "https://www.arbeitnow.com/job/senior-python-engineer-abc123"
    assert job1.apply_url == "https://www.arbeitnow.com/apply/senior-python-engineer-abc123"
    assert job1.posted_at == "2024-01-15T10:30:00Z"
    assert job1.employment_type == "full_time"
    assert job1.salary == "€70,000 - €90,000"
    assert job1.attribution_text == "Data provided by Arbeitnow (https://www.arbeitnow.com)"

    # Check second job
    job2 = results[1]
    assert job2.id == "arbeitnow:data-scientist-xyz789"
    assert job2.title == "Data Scientist"
    assert job2.company == "DataFlow Inc"
    assert job2.remote is False
    assert job2.employment_type == "full_time, contract"
    assert job2.salary == ""


def test_arbeitnow_adapter_returns_empty_on_http_error() -> None:
    """Test that adapter returns [] on HTTP error (e.g., 500)."""
    adapter = ArbeitnowAdapter()

    with patch("jobfeed.sources.arbeitnow.urlopen") as mock_urlopen:
        mock_response = MagicMock()
        mock_response.status = 500
        mock_response.__enter__ = MagicMock(return_value=mock_response)
        mock_response.__exit__ = MagicMock(return_value=None)
        mock_urlopen.return_value = mock_response

        results = adapter.fetch(max_items=10)

    assert results == []


def test_arbeitnow_adapter_returns_empty_on_network_error() -> None:
    """Test that adapter returns [] on network error."""
    adapter = ArbeitnowAdapter()

    with patch("jobfeed.sources.arbeitnow.urlopen") as mock_urlopen:
        from urllib.error import URLError
        mock_urlopen.side_effect = URLError("Connection failed")

        results = adapter.fetch(max_items=10)

    assert results == []


def test_arbeitnow_adapter_respects_max_items() -> None:
    """Test that adapter respects max_items limit."""
    adapter = ArbeitnowAdapter()
    fixture = load_fixture()

    with patch("jobfeed.sources.arbeitnow.urlopen") as mock_urlopen:
        mock_response = MagicMock()
        mock_response.status = 200
        mock_response.read.return_value = json.dumps(fixture).encode("utf-8")
        mock_response.__enter__ = MagicMock(return_value=mock_response)
        mock_response.__exit__ = MagicMock(return_value=None)
        mock_urlopen.return_value = mock_response

        results = adapter.fetch(max_items=1)

    assert len(results) == 1
    assert results[0].id == "arbeitnow:senior-python-engineer-abc123"


def test_arbeitnow_strip_html() -> None:
    """Test HTML stripping utility."""
    adapter = ArbeitnowAdapter()

    assert adapter._strip_html("<p>Hello <strong>World</strong></p>") == "Hello World"
    assert adapter._strip_html("No HTML here") == "No HTML here"
    assert adapter._strip_html("") == ""
    assert adapter._strip_html(None) == ""
    assert adapter._strip_html("<div><span>Nested</span></div>") == "Nested"

# ---------------------------------------------------------------------------
# Company field that is really a job title (seen live on 8 Dec 2026)
# ---------------------------------------------------------------------------
def _item(company: str, title: str = "Computer Vision Engineer", desc: str = "<p>Build things.</p>") -> dict:
    return {
        "slug": "cv-engineer-1", "company_name": company, "title": title,
        "description": desc, "remote": False, "url": "https://www.arbeitnow.fr/jobs/x",
        "tags": [], "job_types": [], "location": "Paris", "created_at": 1765152000,
    }


def test_role_title_company_recovered_from_about_us() -> None:
    """Arbeitnow sends a job title in company_name; the employer is in the description."""
    item = _item(
        "Signal Processing Engineer (RF Processing & Analytics)",
        desc="<p>About Us Harmattan AI is a next-generation defense prime.</p>",
    )
    job = ArbeitnowAdapter()._parse_job(item, "2026-12-08T00:00:00+00:00")
    assert job.company == "Harmattan AI"


def test_role_title_company_without_hint_falls_back() -> None:
    item = _item("Signal Processing Engineer (RF Processing & Analytics)")
    job = ArbeitnowAdapter()._parse_job(item, "2026-12-08T00:00:00+00:00")
    assert job.company == COMPANY_NOT_LISTED == "Company not listed"


def test_company_equal_to_title_falls_back() -> None:
    assert clean_company_name("Data Wizard", "Data Wizard", "") == COMPANY_NOT_LISTED


@pytest.mark.parametrize("company", [
    "TechCorp GmbH", "Salland Engineering", "Unique Engineering",
    "Quantum-Systems GmbH", "Fluence International, Inc.", "Mistral.ai",
    "Developer Tools Ltd", "Engineering Partners AG", "",
])
def test_real_company_names_kept(company: str) -> None:
    assert looks_like_role_title(company, "Software Engineer") is False
    assert clean_company_name(company, "Software Engineer", "About Us Foo is x") == company


@pytest.mark.parametrize("company", [
    "Signal Processing Engineer (RF Processing & Analytics)",
    "Senior Developer", "Data Analyst", "Werkstudent Marketing",
    "Projektmanager (m/w/d)",
])
def test_role_like_company_names_flagged(company: str) -> None:
    assert looks_like_role_title(company, "") is True


def test_about_us_name_that_is_also_a_role_is_rejected() -> None:
    desc = "About Us Senior Engineer is what we hire."
    assert clean_company_name("Lead Engineer", "X", desc) == COMPANY_NOT_LISTED
