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
    labels = [b.label for b in at.button]
    assert labels[0] == "Analyze My Fit"
    # Only the landing page: no wizard step buttons before a resume is in.
    assert "Rank my jobs" not in labels and "Looks right, next" not in labels
    assert len(at.radio) == 0
    assert at.selectbox(key="sample_choice").label == "Or try a sample resume"
    md = _all_markdown(at)
    assert "Which jobs should you apply to first?" in md
    assert "Four steps from resume to a plan" in md
    assert "Explore remote job categories" in md
    assert "Track every application" in md
    # No borrowed logos or testimonials: the proof strip uses our own numbers.
    assert "NDCG@10" in md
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
    assert "Is this you?" in _all_markdown(at)

    at.button(key="wz_next1").click().run()
    assert not at.exception, at.exception
    assert "Where do you want to work?" in _all_markdown(at)

    at.button(key="wz_next2").click().run()
    assert not at.exception, at.exception
    assert "Here is what we will rank" in _all_markdown(at)

    at.button(key="rank").click().run()
    assert not at.exception, at.exception

    md = _all_markdown(at)
    assert "Your Shortlist" in md
    assert "Ranked for you" in md and "Reading time saved" in md
    assert "Your plan this week" in md
    if '<div class="jp-list">' in md:
        assert "Tier " in md and "passed screening" in md
        assert 'class="jp-item top"' in md
    assert any(b.label.startswith("Download shortlist") for b in at.get("download_button"))

    # Saving a job puts it in the tracker.
    picks = at.multiselect(key="track_pick")
    if picks.options:
        picks.select(picks.options[0]).run()
        at.button(key="track_add").click().run()
        assert not at.exception, at.exception
        assert len(at.session_state["tracker_base"]) == 1


def test_back_from_step_two_keeps_the_profile():
    at = _fresh_app()
    at.selectbox(key="sample_choice").select("Data analyst").run()
    at.button(key="analyze").click().run()
    at.button(key="wz_next1").click().run()
    at.button(key="wz_back2").click().run()
    assert not at.exception, at.exception
    assert "Is this you?" in _all_markdown(at)
    assert at.session_state["step"] == 1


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


def test_tracker_metrics_and_csv_round_trip():
    from datetime import date, timedelta

    app = _load_app_module()
    today = date(2026, 12, 8)
    rows = [
        {"Job": "A", "Company": "X", "Status": "Saved", "Follow up": today + timedelta(days=1)},
        {"Job": "B", "Company": "Y", "Status": "Applied", "Applied on": today},
        {"Job": "C", "Company": "Z", "Status": "Interview"},
        {"Job": "D", "Company": "W", "Status": "Rejected"},
        {"Job": "E", "Company": "V", "Status": "not a status"},
    ]
    m = app.tracker_metrics(rows, today=today)
    assert m["tracked"] == 5
    assert m["counts"]["Saved"] == 2  # unknown status counts as Saved
    assert m["sent"] == 3
    assert abs(m["reply_rate"] - 1 / 3) < 1e-9
    assert m["due"] == 1
    assert app.tracker_metrics([], today=today)["reply_rate"] is None

    back = app.tracker_from_csv(app.tracker_csv(rows))
    assert [r["Job"] for r in back] == ["A", "B", "C", "D", "E"]
    assert back[1]["Applied on"] == today
    assert back[4]["Status"] == "Saved"


def test_apply_preferences_keeps_jobs_with_unknown_type_or_place():
    app = _load_app_module()
    jobs = [
        {"id": "1", "employment_type": "Full-time", "location_text": "Remote, USA"},
        {"id": "2", "employment_type": "Part-time", "location_text": "Germany"},
        {"id": "3", "employment_type": "", "location_text": ""},
    ]
    assert {j["id"] for j in app.apply_preferences(jobs, "Any type", "Anywhere")} == {"1", "2", "3"}
    assert {j["id"] for j in app.apply_preferences(jobs, "Full-time", "Anywhere")} == {"1", "3"}
