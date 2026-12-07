"""Smoke tests for the Streamlit UI (frontend/app.py) using AppTest.

The live feed is never hit: PRIORITIZER_FEED=snapshot makes the app read
data/live/snapshot_latest.json, and fetch_live_jobs is also patched to raise
if anything calls it anyway. The full ranking test needs the cached
all-MiniLM-L6-v2 model and skips cleanly when it is not available.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "frontend" / "app.py"
SNAPSHOT = REPO_ROOT / "data" / "live" / "snapshot_latest.json"


def _model_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    for repo in ("sentence-transformers/all-MiniLM-L6-v2",):
        hit = try_to_load_from_cache(repo, "config.json")
        if isinstance(hit, str) and os.path.exists(hit):
            return True
    return False


@pytest.fixture(autouse=True)
def offline_feed(monkeypatch):
    monkeypatch.setenv("PRIORITIZER_FEED", "snapshot")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    try:
        import jobfeed.live_fetcher as live_fetcher
    except ImportError:
        live_fetcher = None
    if live_fetcher is not None:
        def _no_network(*_a, **_k):
            raise AssertionError("UI test must not fetch live jobs")
        monkeypatch.setattr(live_fetcher, "fetch_live_jobs", _no_network)
    yield


def _fresh_app() -> AppTest:
    at = AppTest.from_file(str(APP_PATH), default_timeout=180)
    at.run()
    return at


def _all_markdown(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_page_loads_without_errors():
    at = _fresh_app()
    assert not at.exception
    assert [b.label for b in at.button] == ["Analyze My Fit"]
    # No mode radios on the main view any more.
    assert len(at.radio) == 0
    assert at.selectbox(key="sample_choice").label == "Try a sample resume"
    md = _all_markdown(at)
    assert "Which jobs should you apply to first?" in md
    assert 'class="jp-stats"' in md
    assert "non-English</span> posts." in md and "Screens out senior-only, non-technical and" in md
    assert "Samarth Kala (U23EC132)" in md and "Guide: Prof. PK Shah." in md
    assert "https://github.com/gorfadjay4311/ai-job-application-prioritizer" in md


def test_empty_resume_shows_a_message_not_a_traceback():
    at = _fresh_app()
    at.text_area(key="resume_text").set_value("   \n  ")
    at.button(key="analyze").click().run()
    assert not at.exception
    assert any("Add your resume first" in w.value for w in at.warning)
    assert '<div class="jp-list">' not in _all_markdown(at)


def test_sample_resume_fills_the_paste_box():
    at = _fresh_app()
    at.selectbox(key="sample_choice").select("Frontend developer").run()
    assert not at.exception
    assert "React" in at.text_area(key="resume_text").value


@pytest.mark.skipif(not SNAPSHOT.exists(), reason="no snapshot to rank against")
@pytest.mark.skipif(not _model_cached(), reason="all-MiniLM-L6-v2 is not in the local cache")
def test_sample_resume_produces_a_shortlist():
    at = _fresh_app()
    at.selectbox(key="sample_choice").select("Software developer").run()
    at.button(key="analyze").click().run()
    assert not at.exception, at.exception

    md = _all_markdown(at)
    assert "Your Shortlist" in md
    if '<div class="jp-list">' not in md:
        # The funnel can legitimately return nothing; the UI must say so.
        assert any("clear match" in i.value for i in at.info)
        return
    assert "Tier " in md
    assert "Skill match" in md
    assert 'class="jp-pipe"' in md and "passed screening" in md
    assert 'class="jp-bar"' in md
    assert 'class="jp-item top"' in md
    assert "Why this job?" in md
    assert any(b.label.startswith("Download shortlist") for b in at.get("download_button"))


# ---------------------------------------------------------------------------
# Pure helpers (no Streamlit runtime needed)
# ---------------------------------------------------------------------------
def _load_app_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("prioritizer_app", APP_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # main() is guarded by __name__
    return module


class _FakeUpload:
    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def test_unreadable_pdf_returns_a_friendly_error():
    app = _load_app_module()
    text, error = app._read_upload(_FakeUpload("resume.pdf", b"not really a pdf"))
    assert text == ""
    assert error and "couldn't read" in error


def test_old_funnel_output_still_renders():
    """A result without the new tier keys must not break the view."""
    app = _load_app_module()
    old = {
        "id": "x", "title": "Junior Python Developer", "company": "Acme",
        "url": "https://example.com/job", "source": "remotive",
        "priority_score": 0.7, "semantic_score": 0.5, "coverage": 0.8,
        "matched_skills": ["Python", "SQL"], "missing_skills": ["Docker"],
    }
    views = app.build_views([old])
    assert views[0]["tier"] in (1, 2, 3)
    assert views[0]["missing_count"] == 1
    html = app.shortlist_html(views)
    assert "Effort estimate unavailable" in html
    assert "Tier " in html and "80%" in html
    assert b"tier" in app.build_csv(views)


def test_stats_pipeline_and_tier_bar_helpers():
    app = _load_app_module()
    feed = {"jobs": [{}] * 181, "source": "live", "fetched_at": "2026-01-05T08:32:00+00:00",
            "per_source": {"arbeitnow": 120, "remotive": 61}}
    stats = app.feed_stats(feed)
    assert stats["count"] == 181 and stats["sources"] == 2 and stats["kind"] == "live jobs"
    strip = app.stats_strip_html(feed)
    assert ">181<" in strip and ">2<" in strip and "sources" in strip

    pipe = app.pipeline_html({"raw_count": 181, "stage4_count": 46, "final_count": 12}, 181, 12)
    assert ">181<" in pipe and ">46<" in pipe and ">12<" in pipe
    assert "scanned" in pipe and "passed screening" in pipe and "shortlisted" in pipe
    # Missing stats keys fall back to the pool size and the shortlist length.
    assert ">99<" in app.pipeline_html({}, 99, 3)

    views = [{"tier": 1}, {"tier": 2}, {"tier": 2}, {"tier": 3}]
    bar = app.tier_bar_html(views)
    assert 'class="t1" style="flex:1 1 0"' in bar
    assert 'class="t2" style="flex:2 1 0"' in bar
    assert "Tier 3" in bar
