"""Tests for jobfeed.live_fetcher. No real network: adapters are replaced."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

import jobfeed.live_fetcher as lf
from jobfeed.schema import JobPosting


def _job(source: str, n: int, title: str | None = None, company: str | None = None,
         description: str | None = None, fetched_at: str = "2026-12-08T10:00:00+00:00") -> JobPosting:
    """Build a JobPosting with distinct text so dedupe keeps it."""
    words = ["python", "react", "kubernetes", "sales", "nursing", "finance", "design",
             "rust", "marketing", "biology", "logistics", "legal"]
    desc = description if description is not None else (
        f"{words[n % len(words)]} {source} role number {n} " + " ".join(
            f"{w}{n}{source}" for w in words)
    )
    return JobPosting(
        id=f"{source}:{n}", source=source, title=title or f"{source} job {n}",
        company=company or f"{source} co {n}", location_text="Remote", remote=True,
        country_hint="", description_text=desc, description_is_truncated=False,
        url=f"https://example.com/{source}/{n}", apply_url="", posted_at="",
        fetched_at=fetched_at, employment_type="", salary="", content_hash="",
        attribution_text=f"{source} - x",
    )


def _make_adapter(name: str, jobs: list[JobPosting] | None = None, delay: float = 0.0,
                  raises: bool = False):
    """Return a fake adapter class with the given behaviour."""

    class FakeAdapter:
        _TIMEOUT_SECONDS = 10

        def __init__(self) -> None:
            self.name = name

        def fetch(self, max_items: int) -> list[JobPosting]:
            if delay:
                time.sleep(delay)
            if raises:
                raise RuntimeError("boom")
            return list(jobs or [])[:max_items]

    return FakeAdapter


def _patch(monkeypatch, arbeitnow, remotive) -> None:
    monkeypatch.setattr(lf, "ArbeitnowAdapter", arbeitnow)
    monkeypatch.setattr(lf, "RemotiveAdapter", remotive)
    monkeypatch.setattr(lf, "EXTRA_ADAPTERS", [])


def _write_snapshot(path: Path, jobs: list[JobPosting]) -> Path:
    lf.save_snapshot(jobs, path)
    return path


def test_both_sources_succeed(monkeypatch, tmp_path) -> None:
    _patch(monkeypatch,
           _make_adapter("arbeitnow", [_job("arbeitnow", i) for i in range(3)]),
           _make_adapter("remotive", [_job("remotive", i) for i in range(2)]))
    feed = lf.fetch_live_jobs(timeout=2.0, snapshot_path=tmp_path / "none.json")
    assert feed.source == "live"
    assert feed.warning is None
    assert len(feed.jobs) == 5
    assert feed.per_source == {"arbeitnow": 3, "remotive": 2}
    assert feed.fetched_at
    assert feed.elapsed_s >= 0


def test_one_source_fails_soft_warning(monkeypatch, tmp_path) -> None:
    _patch(monkeypatch,
           _make_adapter("arbeitnow", [_job("arbeitnow", i) for i in range(3)]),
           _make_adapter("remotive", []))
    feed = lf.fetch_live_jobs(timeout=2.0, snapshot_path=tmp_path / "none.json")
    assert feed.source == "live"
    assert len(feed.jobs) == 3
    assert feed.per_source == {"arbeitnow": 3, "remotive": 0}
    assert feed.warning is not None and "Remotive" in feed.warning
    assert "Showing cached snapshot" not in feed.warning


def test_source_that_raises_counts_as_failed(monkeypatch, tmp_path) -> None:
    _patch(monkeypatch,
           _make_adapter("arbeitnow", raises=True),
           _make_adapter("remotive", [_job("remotive", 1)]))
    feed = lf.fetch_live_jobs(timeout=2.0, snapshot_path=tmp_path / "none.json")
    assert feed.source == "live"
    assert "Arbeitnow" in (feed.warning or "")


def test_both_fail_uses_snapshot(monkeypatch, tmp_path) -> None:
    snap = _write_snapshot(tmp_path / "snap.json", [
        _job("arbeitnow", 1, fetched_at="2026-12-06T22:29:59.9+00:00"),
        _job("remotive", 2, fetched_at="2026-12-06T22:30:00.8+00:00"),
    ])
    _patch(monkeypatch, _make_adapter("arbeitnow", []), _make_adapter("remotive", []))
    feed = lf.fetch_live_jobs(timeout=2.0, snapshot_path=snap)
    assert feed.source == "snapshot"
    assert len(feed.jobs) == 2
    assert all(isinstance(j, JobPosting) for j in feed.jobs)
    assert feed.fetched_at == "2026-12-06T22:30:00.8+00:00"
    assert "Showing cached snapshot from" in feed.warning
    assert "6 Dec 2026, 22:30 UTC" in feed.warning
    assert feed.per_source == {"arbeitnow": 1, "remotive": 1}


def test_default_snapshot_path_is_repo_relative(monkeypatch, tmp_path) -> None:
    expected = Path(lf.__file__).resolve().parent.parent / "data" / "live" / "snapshot_latest.json"
    assert lf.SNAPSHOT_PATH == expected
    if not expected.exists():
        pytest.skip("repo snapshot not present")
    monkeypatch.chdir(tmp_path)  # cwd must not matter
    _patch(monkeypatch, _make_adapter("arbeitnow", []), _make_adapter("remotive", []))
    feed = lf.fetch_live_jobs(timeout=1.0)
    assert feed.source == "snapshot"
    assert len(feed.jobs) > 0
    assert "Showing cached snapshot from" in feed.warning


def test_snapshot_missing_returns_empty(monkeypatch, tmp_path) -> None:
    _patch(monkeypatch, _make_adapter("arbeitnow", []), _make_adapter("remotive", []))
    feed = lf.fetch_live_jobs(timeout=1.0, snapshot_path=tmp_path / "missing.json")
    assert feed.source == "empty"
    assert feed.jobs == []
    assert feed.warning and "snapshot" in feed.warning.lower()


def test_snapshot_corrupt_returns_empty(monkeypatch, tmp_path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    _patch(monkeypatch, _make_adapter("arbeitnow", []), _make_adapter("remotive", []))
    feed = lf.fetch_live_jobs(timeout=1.0, snapshot_path=bad)
    assert feed.source == "empty"
    assert feed.jobs == []
    assert "could not be read" in feed.warning


def test_slow_source_exceeding_timeout_is_failed(monkeypatch, tmp_path) -> None:
    _patch(monkeypatch,
           _make_adapter("arbeitnow", [_job("arbeitnow", 1)]),
           _make_adapter("remotive", [_job("remotive", 1)], delay=3.0))
    t0 = time.perf_counter()
    feed = lf.fetch_live_jobs(timeout=0.5, snapshot_path=tmp_path / "none.json")
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5 + 1.0
    assert feed.source == "live"
    assert feed.per_source == {"arbeitnow": 1, "remotive": 0}
    assert "Remotive" in feed.warning


def test_both_slow_falls_back_within_budget(monkeypatch, tmp_path) -> None:
    snap = _write_snapshot(tmp_path / "snap.json", [_job("arbeitnow", 1)])
    _patch(monkeypatch,
           _make_adapter("arbeitnow", [_job("arbeitnow", 1)], delay=3.0),
           _make_adapter("remotive", [_job("remotive", 1)], delay=3.0))
    t0 = time.perf_counter()
    feed = lf.fetch_live_jobs(timeout=0.5, snapshot_path=snap)
    assert time.perf_counter() - t0 < 1.5
    assert feed.source == "snapshot"


def test_fetches_run_in_parallel(monkeypatch, tmp_path) -> None:
    _patch(monkeypatch,
           _make_adapter("arbeitnow", [_job("arbeitnow", 1)], delay=1.0),
           _make_adapter("remotive", [_job("remotive", 1)], delay=1.0))
    t0 = time.perf_counter()
    feed = lf.fetch_live_jobs(timeout=3.0, snapshot_path=tmp_path / "none.json")
    elapsed = time.perf_counter() - t0
    assert feed.source == "live" and len(feed.jobs) == 2
    assert elapsed < 1.6, f"fetches look sequential: {elapsed:.2f}s"


def test_dedupe_applied(monkeypatch, tmp_path) -> None:
    dup_a = _job("arbeitnow", 1, title="Data Engineer", company="Acme GmbH")
    dup_b = _job("remotive", 1, title="Data Engineer", company="Acme GmbH")
    _patch(monkeypatch,
           _make_adapter("arbeitnow", [dup_a, _job("arbeitnow", 2)]),
           _make_adapter("remotive", [dup_b]))
    feed = lf.fetch_live_jobs(timeout=2.0, snapshot_path=tmp_path / "none.json")
    assert feed.per_source == {"arbeitnow": 2, "remotive": 1}
    assert len(feed.jobs) == 2
    titles = [j.title for j in feed.jobs]
    assert titles.count("Data Engineer") == 1


def test_adapter_timeout_shortened(monkeypatch) -> None:
    adapters = lf._build_adapters(2.0)
    assert all(a._TIMEOUT_SECONDS == 2.0 for a in adapters)
    # Class attribute untouched for other callers.
    from jobfeed.sources.arbeitnow import ArbeitnowAdapter
    assert ArbeitnowAdapter._TIMEOUT_SECONDS == 10


def test_save_and_load_snapshot_roundtrip(tmp_path) -> None:
    jobs = [_job("arbeitnow", 1), _job("remotive", 2)]
    path = lf.save_snapshot(jobs, tmp_path / "sub" / "snap.json")
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, list) and data[0]["id"] == "arbeitnow:1"
    assert lf.load_snapshot(path) == jobs


def test_human_date_format() -> None:
    assert lf._human_date("2026-12-06T22:29:59.963870+00:00") == "6 Dec 2026, 22:29 UTC"
