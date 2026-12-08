"""Tests for the Jobicy adapter (network mocked)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch
from urllib.error import URLError

from jobfeed.sources.jobicy import JobicyAdapter

PAYLOAD = {
    "jobs": [
        {
            "id": 101,
            "url": "https://jobicy.com/jobs/101-data-entry-clerk",
            "jobTitle": "Data Entry Clerk &amp; Assistant",
            "companyName": "Acme Ltd",
            "jobIndustry": ["Admin &amp; Support"],
            "jobType": ["Part-time"],
            "jobGeo": "Anywhere",
            "jobDescription": "<p>Type <b>invoices</b> into our system.</p>",
            "pubDate": "2026-12-07T10:00:00+00:00",
            "annualSalaryMin": 20000,
            "annualSalaryMax": 25000,
            "salaryCurrency": "USD",
        },
        {"id": 102, "jobTitle": "", "companyName": "No Title Inc"},
    ]
}


def _mock_response(payload: dict, status: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status = status
    resp.read.return_value = json.dumps(payload).encode("utf-8")
    resp.__enter__ = MagicMock(return_value=resp)
    resp.__exit__ = MagicMock(return_value=None)
    return resp


def test_parses_fields_and_strips_html():
    with patch("jobfeed.sources.jobicy.urlopen", return_value=_mock_response(PAYLOAD)):
        jobs = JobicyAdapter().fetch(max_items=10)
    assert len(jobs) == 1  # the untitled item is dropped
    job = jobs[0]
    assert job.source == "jobicy"
    assert job.title == "Data Entry Clerk & Assistant"
    assert job.description_text == "Type invoices into our system."
    assert job.category == "Admin & Support"
    assert job.employment_type == "Part-time"
    assert job.location_text == "Anywhere"
    assert job.remote is True
    assert job.salary == "20000-25000 USD"
    assert job.attribution_text.startswith("Jobicy - https://jobicy.com/")


def test_count_is_capped_at_the_api_limit():
    with patch("jobfeed.sources.jobicy.urlopen", return_value=_mock_response({"jobs": []})) as m:
        JobicyAdapter().fetch(max_items=500)
    assert m.call_args[0][0].full_url.endswith("count=100")


def test_network_failure_returns_empty_list():
    with patch("jobfeed.sources.jobicy.urlopen", side_effect=URLError("down")):
        assert JobicyAdapter().fetch(max_items=10) == []


def test_bad_status_returns_empty_list():
    with patch("jobfeed.sources.jobicy.urlopen", return_value=_mock_response(PAYLOAD, status=503)):
        assert JobicyAdapter().fetch(max_items=10) == []
