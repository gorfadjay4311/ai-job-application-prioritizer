"""Tests for jobfeed schema."""

from __future__ import annotations

from jobfeed.schema import make_id


def test_make_id() -> None:
    """Test that make_id returns the correct format."""
    assert make_id("arbeitnow", "12345") == "arbeitnow:12345"
    assert make_id("test_source", "abc-def") == "test_source:abc-def"
    assert make_id("source", "") == "source:"