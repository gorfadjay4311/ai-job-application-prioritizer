"""Streamlit UI for the AI-Based Job Application Prioritizer.

Flow: the user gives a resume (upload or paste), we rank today's live job
listings against it with jobfeed.funnel.run_funnel, and show a tiered
shortlist with a "Why this job?" panel per row.

Jobs always come from the live feed (jobfeed.live_fetcher.fetch_live_jobs),
cached for 15 minutes. If that module is missing or fails, the app reads
data/live/snapshot_latest.json itself. Set PRIORITIZER_FEED=snapshot to skip
the network entirely (used by tests and for offline demos).

Every key read from the funnel output uses .get() with a default, so the UI
keeps working while the ranking code changes underneath it.

Scores rank jobs for one resume. They are not hiring probabilities.
"""

from __future__ import annotations

import csv
import html
import io
import json
import logging
import os
import sys
from dataclasses import asdict, fields, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st

FRONTEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = FRONTEND_DIR.parent
for _p in (str(REPO_ROOT), str(FRONTEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backend.parsers.docx_parser import parse_docx  # noqa: E402
from backend.parsers.pdf_parser import parse_pdf  # noqa: E402
from jobfeed.schema import JobPosting  # noqa: E402
from samples import SAMPLE_RESUMES  # noqa: E402

log = logging.getLogger("prioritizer.ui")

SNAPSHOT_PATH = REPO_ROOT / "data" / "live" / "snapshot_latest.json"
SHORTLIST_SIZE = 12
MIN_RESUME_CHARS = 40

WEIGHTS = {"skill_overlap": 0.40, "semantic": 0.30, "experience": 0.20, "title": 0.10}
TIER_FALLBACK_LABELS = {
    1: "Top priority",
    2: "Good fit, learn a skill",
    3: "Needs a few skills",
}
SOURCE_NAMES = {"arbeitnow": "Arbeitnow", "remotive": "Remotive"}
_JOB_FIELDS = {f.name: f.type for f in fields(JobPosting)}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _esc(value: Any) -> str:
    """HTML-escape a value and neutralise '$' so Streamlit never reads it as math."""
    return html.escape(str(value), quote=True).replace("$", "&#36;")


def _num(value: Any, default: float | None = 0.0) -> float | None:
    """Return value as a float, or default when it is missing or not numeric."""
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _fmt(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _source_name(key: str) -> str:
    return SOURCE_NAMES.get(str(key).lower(), str(key).capitalize() or "the job board")


def _safe_url(url: Any) -> str:
    url = str(url or "").strip()
    return url if url.startswith(("http://", "https://")) else ""


def _load_css() -> None:
    try:
        css = (FRONTEND_DIR / "style.css").read_text(encoding="utf-8")
    except OSError:
        return
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Job feed
# ---------------------------------------------------------------------------
def _job_to_dict(job: Any) -> dict:
    if is_dataclass(job):
        return asdict(job)
    if isinstance(job, dict):
        return dict(job)
    return {name: getattr(job, name, None) for name in _JOB_FIELDS}


def _job_from_dict(item: dict) -> JobPosting:
    values = {}
    for name in _JOB_FIELDS:
        raw = item.get(name)
        if name in ("remote", "description_is_truncated"):
            values[name] = bool(raw)
        else:
            values[name] = "" if raw is None else raw
    return JobPosting(**values)


def _newest_fetched_at(items: list[dict]) -> str:
    stamps = [str(i.get("fetched_at") or "") for i in items if i.get("fetched_at")]
    return max(stamps) if stamps else ""


def _human_date(iso_value: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_value.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return "an earlier fetch"
    # Same local clock as feed_status_line, so the warning and the status
    # line never show two different dates for one snapshot.
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone()
    return f"{dt.day} {dt.strftime('%b %Y, %H:%M')}"


def _snapshot_feed(reason: str | None = None) -> dict:
    """Read the saved snapshot. Used when live_fetcher is missing or fails."""
    try:
        raw = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
        items = raw.get("jobs", []) if isinstance(raw, dict) else raw
        items = [i for i in items if isinstance(i, dict)]
    except (OSError, ValueError):
        return {
            "jobs": [],
            "source": "empty",
            "fetched_at": "",
            "warning": "We couldn't reach the job boards and there is no saved copy, "
            "so there is nothing to rank right now. Try again in a few minutes.",
            "per_source": {},
        }
    per_source: dict[str, int] = {}
    for item in items:
        key = str(item.get("source") or "unknown")
        per_source[key] = per_source.get(key, 0) + 1
    fetched_at = _newest_fetched_at(items)
    warning = f"Showing cached snapshot from {_human_date(fetched_at)}."
    if reason:
        warning = f"{warning} {reason}"
    return {
        "jobs": items,
        "source": "snapshot",
        "fetched_at": fetched_at,
        "warning": warning,
        "per_source": per_source,
    }


@st.cache_data(ttl=900, show_spinner=False)
def load_feed() -> dict:
    """Fetch live jobs (cached 15 min) and return a plain, picklable dict."""
    if os.environ.get("PRIORITIZER_FEED", "").lower() == "snapshot":
        return _snapshot_feed()
    try:
        from jobfeed.live_fetcher import fetch_live_jobs
    except ImportError:
        return _snapshot_feed()
    try:
        feed = fetch_live_jobs()
    except Exception:  # the fetcher should never raise, but the demo must not crash
        log.exception("fetch_live_jobs failed")
        return _snapshot_feed("The live job boards did not answer.")
    return {
        "jobs": [_job_to_dict(j) for j in (getattr(feed, "jobs", None) or [])],
        "source": getattr(feed, "source", "live") or "live",
        "fetched_at": getattr(feed, "fetched_at", "") or "",
        "warning": getattr(feed, "warning", None),
        "per_source": dict(getattr(feed, "per_source", {}) or {}),
    }


def feed_stats(feed: dict) -> dict:
    """Numbers for the stats strip, read from the real feed object."""
    count = len(feed.get("jobs") or [])
    names = [_source_name(k) for k, n in (feed.get("per_source") or {}).items() if n]
    when, when_label = "n/a", "last update"
    try:
        dt = datetime.fromisoformat(str(feed.get("fetched_at")).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        local = dt.astimezone()
        if local.date() == datetime.now().astimezone().date():
            when, when_label = local.strftime("%H:%M"), "updated today"
        else:
            when, when_label = f"{local.day} {local.strftime('%b')}", f"updated {local.strftime('%H:%M')}"
    except (TypeError, ValueError):
        pass
    return {
        "count": count,
        "kind": "live jobs" if feed.get("source") == "live" else "saved jobs",
        "sources": len(names),
        "source_names": " and ".join(names) if names else "no source",
        "when": when,
        "when_label": when_label,
    }


def stats_strip_html(feed: dict) -> str:
    """Big numerals under the headline, e.g. 181 live jobs / 2 sources / 14:02."""
    s = feed_stats(feed)
    sources_label = "source" if s["sources"] == 1 else "sources"
    return (
        '<div class="jp-stats" aria-label="Job feed status">'
        f'<div class="jp-stat"><span class="n">{s["count"]}</span><span class="l">{_esc(s["kind"])}</span></div>'
        f'<div class="jp-stat" title="{_esc(s["source_names"])}"><span class="n plain">{s["sources"]}</span>'
        f'<span class="l">{sources_label}</span></div>'
        f'<div class="jp-stat"><span class="n plain">{_esc(s["when"])}</span><span class="l">{_esc(s["when_label"])}</span></div>'
        "</div>"
    )


@st.cache_data(show_spinner=False, max_entries=32)
def rank_jobs(resume_text: str, feed_key: str) -> tuple[list[dict], dict]:
    """Run the funnel once per (resume, feed) pair."""
    from jobfeed.funnel import run_funnel

    feed = load_feed()
    jobs = [_job_from_dict(item) for item in feed.get("jobs") or []]
    results, stats = run_funnel(resume_text, jobs, k=SHORTLIST_SIZE)
    return list(results or []), dict(stats or {})


# ---------------------------------------------------------------------------
# Shortlist view model
# ---------------------------------------------------------------------------
def _fallback_tier(skill_overlap: float, experience: float | None) -> int:
    """Used only if the funnel output has no tier yet."""
    try:
        from jobfeed.funnel import classify_tier

        tier = int(classify_tier(skill_overlap, 1.0 if experience is None else experience))
        if tier in (1, 2, 3):
            return tier
    except Exception:
        pass
    exp = 1.0 if experience is None else experience
    if skill_overlap > 0.70 and exp > 0.5:
        return 1
    if skill_overlap < 0.40:
        return 3
    return 2


def to_view(job: dict) -> dict:
    """Normalise one funnel result into what the UI needs, with safe defaults."""
    overlap = _num(job.get("skill_overlap"), None)
    if overlap is None:
        overlap = _num(job.get("coverage"), 0.0) or 0.0
    experience = _num(job.get("experience_alignment"), None)
    tier = job.get("tier")
    try:
        tier = int(tier)
    except (TypeError, ValueError):
        tier = None
    if tier not in (1, 2, 3):
        tier = _fallback_tier(overlap, experience)
    matched = [str(s) for s in (job.get("matched_skills") or [])]
    missing = [str(s) for s in (job.get("missing_skills") or [])]
    missing_count = job.get("missing_count")
    if not isinstance(missing_count, int):
        missing_count = len(missing)
    score = _num(job.get("hybrid_score"), None)
    if score is None:
        score = _num(job.get("priority_score"), 0.0)
    effort = job.get("effort_chance")
    return {
        "id": str(job.get("id") or ""),
        "title": str(job.get("title") or "Untitled role"),
        "company": str(job.get("company") or "Company not listed"),
        "url": _safe_url(job.get("url")),
        "source": str(job.get("source") or ""),
        "tier": tier,
        "tier_label": str(job.get("tier_label") or TIER_FALLBACK_LABELS[tier]),
        "skill_overlap": overlap,
        "semantic": _num(job.get("semantic_score"), None),
        "experience": experience,
        "title_match": _num(job.get("title_match"), None),
        "score": score,
        "resume_years": _num(job.get("resume_years"), None),
        "required_years": _num(job.get("required_years"), None),
        "matched": matched,
        "missing": missing,
        "missing_count": missing_count,
        "effort_chance": effort if isinstance(effort, list) else None,
    }


def build_views(results: list[dict]) -> list[dict]:
    """Tier 1 first, and within a tier keep the funnel's own order."""
    views = [to_view(r) for r in results if isinstance(r, dict)]
    order = sorted(range(len(views)), key=lambda i: (views[i]["tier"], i))
    return [views[i] for i in order]


def build_csv(views: list[dict]) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow([
        "rank", "job_title", "company", "tier", "tier_label", "skill_match_pct",
        "missing_skills_count", "matched_skills", "missing_skills", "priority_score",
        "skill_overlap", "semantic", "experience", "title_match", "url", "source",
    ])
    for i, v in enumerate(views, 1):
        writer.writerow([
            i, v["title"], v["company"], v["tier"], v["tier_label"],
            round(v["skill_overlap"] * 100), v["missing_count"],
            "; ".join(v["matched"]), "; ".join(v["missing"]), _fmt(v["score"], 4),
            _fmt(v["skill_overlap"], 4), _fmt(v["semantic"], 4), _fmt(v["experience"], 4),
            _fmt(v["title_match"], 4), v["url"], v["source"],
        ])
    return out.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------
# HTML pieces
# ---------------------------------------------------------------------------
def _tier_badge(tier: int, label: str) -> str:
    return f'<span class="jp-tier t{tier}" title="{_esc(label)}">Tier {tier}</span>'


def _tags(skills: list[str], kind: str, empty: str) -> str:
    if not skills:
        return f"<p>{_esc(empty)}</p>"
    chips = "".join(f'<span class="jp-tag {kind}">{_esc(s)}</span>' for s in skills)
    return f'<div class="jp-tags">{chips}</div>'


def _verdict_class(verdict: str) -> str:
    v = verdict.lower()
    if "quick" in v:
        return "quick"
    if "worth" in v:
        return "worth"
    if "skip" in v or "nice" in v:
        return "skip"
    return ""


def _effort_table(view: dict) -> str:
    if not view["missing"] and not view["effort_chance"]:
        return "<p>Nothing missing for this one.</p>"
    rows = view["effort_chance"]
    if not rows:
        return "<p>Effort estimate unavailable.</p>"
    body = []
    rough = False
    for row in rows:
        if not isinstance(row, dict):
            continue
        weeks = row.get("effort_weeks")
        try:
            weeks_txt = f"{int(weeks)} wk"
        except (TypeError, ValueError):
            weeks_txt = "n/a"
        mark = ""
        if row.get("estimated"):
            rough = True
            mark = ' <span class="jp-est">rough</span>'
        verdict = str(row.get("verdict") or "")
        body.append(
            f"<tr><td>{_esc(row.get('skill', ''))}</td>"
            f"<td>{_esc(weeks_txt)}{mark}</td>"
            f"<td>{_esc(row.get('demand') or 'n/a')}</td>"
            f'<td class="jp-verdict {_verdict_class(verdict)}">{_esc(verdict or "n/a")}</td></tr>'
        )
    if not body:
        return "<p>Effort estimate unavailable.</p>"
    note = "Effort and demand are hand-set estimates for a student, not measured data."
    if rough:
        note += ' "Rough" means the skill is not in the table, so it gets a default of 4 weeks.'
    note = f'<p class="jp-est" style="margin-top:0.45rem">{_esc(note)}</p>'
    return (
        '<table class="jp-mini"><thead><tr><th>Skill</th><th>Effort</th>'
        "<th>Demand</th><th>Verdict</th></tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table>{note}"
    )


def _experience_line(view: dict) -> str:
    have, need = view["resume_years"], view["required_years"]
    if have is None and need is None:
        return ""
    parts = []
    if have is not None:
        parts.append(f"Your resume shows about {have:g} years.")
    if need is not None:
        parts.append(f"The listing asks for {need:g}+.")
    return f'<p style="margin-top:0.9rem">{_esc(" ".join(parts))}</p>'


def _why_panel(view: dict) -> str:
    scores = (
        f"<span>Skill overlap, weight 0.40</span><span>{_fmt(view['skill_overlap'])}</span>"
        f"<span>Semantic similarity, weight 0.30</span><span>{_fmt(view['semantic'])}</span>"
        f"<span>Experience fit, weight 0.20</span><span>{_fmt(view['experience'])}</span>"
        f"<span>Title match, weight 0.10</span><span>{_fmt(view['title_match'])}</span>"
        f'<span class="total">Priority score</span><span class="total">{_fmt(view["score"])}</span>'
    )
    apply = ""
    if view["url"]:
        apply = (
            f'<a class="jp-apply" href="{_esc(view["url"])}" target="_blank" '
            f'rel="noopener noreferrer">Open the listing on {_esc(_source_name(view["source"]))}</a>'
        )
    left = (
        f"<p>{_esc(view['tier_label'])}. You have {len(view['matched'])} of "
        f"{len(view['matched']) + view['missing_count']} skills this listing names.</p>"
        f"<h4>Matched skills</h4>{_tags(view['matched'], 'have', 'None of the listed skills matched.')}"
        f"<h4>Missing skills</h4>{_tags(view['missing'], 'miss', 'None. You cover every skill it names.')}"
        f"<h4>Effort vs. chance</h4>{_effort_table(view)}"
    )
    right = (
        f'<h4>Score breakdown</h4><div class="jp-scores">{scores}</div>'
        f"{_experience_line(view)}{apply}"
    )
    return f'<div class="jp-why"><div>{left}</div><div>{right}</div></div>'


def shortlist_html(views: list[dict]) -> str:
    head = (
        '<div class="jp-grid jp-head">'
        '<span class="num">#</span><span>Job title</span><span class="c-company">Company</span>'
        '<span><span class="lg">Priority tier</span><span class="sm">Tier</span></span><span class="num c-match">Skill match</span>'
        '<span class="num c-missing">Missing</span><span></span></div>'
    )
    items = []
    for i, v in enumerate(views, 1):
        pick = '<span class="jp-pick">Apply here first</span>' if i == 1 else ""
        row = (
            '<summary class="jp-grid jp-row" title="Why this job?">'
            f'<span class="num jp-rank">{i:02d}</span>'
            f'<span class="jp-title">{pick}{_esc(v["title"])}'
            f'<span class="jp-sub">{_esc(v["company"])}</span></span>'
            f'<span class="jp-company c-company">{_esc(v["company"])}</span>'
            f"<span>{_tier_badge(v['tier'], v['tier_label'])}</span>"
            f'<span class="num c-match">{round(v["skill_overlap"] * 100)}%</span>'
            f'<span class="num c-missing">{v["missing_count"]}</span>'
            '<span class="jp-chev" aria-hidden="true">&#8250;</span>'
            "</summary>"
        )
        cls = "jp-item top" if i == 1 else "jp-item"
        items.append(f'<details class="{cls}">{row}{_why_panel(v)}</details>')
    return f'<div class="jp-list">{head}{"".join(items)}</div>'


# ---------------------------------------------------------------------------
# Resume input
# ---------------------------------------------------------------------------
def _use_sample() -> None:
    choice = st.session_state.get("sample_choice")
    if choice in SAMPLE_RESUMES:
        st.session_state["resume_text"] = SAMPLE_RESUMES[choice].strip()
        label = choice if choice[:2].isupper() else choice.lower()
        st.session_state["resume_origin"] = f"the {label} sample"


def _read_upload(uploaded) -> tuple[str, str | None]:
    """Return (text, error message)."""
    try:
        data = uploaded.getvalue()
        suffix = Path(uploaded.name).suffix.lower()
        if suffix == ".pdf":
            text = parse_pdf(io.BytesIO(data))
        elif suffix == ".docx":
            text = parse_docx(io.BytesIO(data))
        else:
            return "", "That file type isn't supported. Upload a PDF or DOCX."
    except Exception:
        log.exception("resume parse failed")
        return "", ("We couldn't read that file. It may be damaged or password protected. "
                    "Paste the text into the box instead.")
    if not text or not text.strip():
        return "", ("That file has no readable text. It is probably a scanned image. "
                    "Paste the text into the box instead.")
    return text, None


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
GITHUB_URL = "https://github.com/gorfadjay4311/ai-job-application-prioritizer"
FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<rect width="64" height="64" rx="10" fill="#145A41"/>'
    '<text x="32" y="47" text-anchor="middle" font-family="Georgia, serif" '
    'font-size="44" font-weight="700" fill="#FFFFFF">J</text></svg>'
)
TIER_SHORT = {1: "Top priority", 2: "Learn a skill", 3: "Needs a few skills"}


def render_top(feed: dict) -> None:
    """Headline and live stats on the left, the resume input on the right."""
    left, right = st.columns([11, 9], gap="large")
    with left:
        st.markdown(
            '<p class="jp-overline">SVNIT Surat · B.Tech project</p>'
            '<h1 class="jp-display">Which jobs should you apply to first?</h1>'
            '<p class="jp-lede">Give it your resume. It reads today\'s listings, '
            "puts the best fits first, and tells you which missing skills "
            "are worth learning.</p>"
            f"{stats_strip_html(feed)}",
            unsafe_allow_html=True,
        )
        if feed.get("warning"):
            st.write("")
            st.warning(str(feed["warning"]))
    with right:
        st.markdown('<p class="jp-h3 in">Your resume</p>', unsafe_allow_html=True)
        st.file_uploader("Upload a PDF or DOCX", type=["pdf", "docx"], key="resume_file")
        st.text_area(
            "Or paste the text",
            key="resume_text",
            height=130,
            placeholder="Paste your resume here. Plain text is fine.",
        )
        st.selectbox(
            "Try a sample resume",
            options=list(SAMPLE_RESUMES),
            index=None,
            placeholder="Pick a sample, then press Analyze",
            key="sample_choice",
            on_change=_use_sample,
        )
        if st.button("Analyze My Fit", type="primary", key="analyze"):
            run_analysis(feed)


def render_how_it_works() -> None:
    st.markdown('<hr class="jp-rule">', unsafe_allow_html=True)
    st.markdown(
        '<p class="jp-h3">How it works</p>'
        '<ol class="jp-steps">'
        '<li><span class="k">01</span>Pulls fresh listings from Arbeitnow and Remotive.</li>'
        '<li><span class="k">02</span>Screens out senior-only, non-technical and <span class="nw">non-English</span> posts.</li>'
        '<li><span class="k">03</span>Scores the rest on skills, meaning, experience and title, '
        "then sorts them into three tiers.</li>"
        "</ol>"
        '<p class="jp-note jp-how-note">Scores rank jobs for one resume. '
        "They are not the odds of getting hired.</p>",
        unsafe_allow_html=True,
    )


def run_analysis(feed: dict) -> None:
    # Drop the previous shortlist first, so a warning (empty or too-short
    # resume) is never shown above results that belong to an older resume.
    st.session_state.pop("shortlist", None)
    uploaded = st.session_state.get("resume_file")
    resume_text = ""
    if uploaded is not None:
        resume_text, error = _read_upload(uploaded)
        if error:
            st.warning(error)
            return
        origin = uploaded.name or "your file"
    else:
        resume_text = st.session_state.get("resume_text") or ""
        origin = st.session_state.get("resume_origin") or "your pasted resume"
        if resume_text.strip() and not any(
            resume_text.strip() == s.strip() for s in SAMPLE_RESUMES.values()
        ):
            origin = "your pasted resume"

    if not resume_text.strip():
        st.warning("Add your resume first. Upload a PDF or DOCX, or paste the text.")
        return
    if len(resume_text.strip()) < MIN_RESUME_CHARS:
        st.warning("That is too short to rank against. Paste the full resume, skills section included.")
        return

    jobs = feed.get("jobs") or []
    if not jobs:
        st.info("There are no job listings to rank right now. Try again in a few minutes.")
        return

    feed_key = f"{feed.get('source')}|{feed.get('fetched_at')}|{len(jobs)}"
    try:
        with st.spinner(f"Reading {len(jobs)} listings against your resume. The first run takes about 15 seconds."):
            results, stats = rank_jobs(resume_text.strip(), feed_key)
    except Exception:
        log.exception("ranking failed")
        st.error("Something went wrong while ranking. Try again, and if it keeps happening, paste the resume as plain text.")
        st.session_state.pop("shortlist", None)
        return

    st.session_state["shortlist"] = {
        "views": build_views(results),
        "stats": stats,
        "origin": origin,
        "pool": len(jobs),
    }


def pipeline_html(stats: dict, pool: int, shortlisted: int) -> str:
    """181 scanned -> 46 passed screening -> 12 shortlisted, from run_funnel's stats."""
    raw = int(_num(stats.get("raw_count"), pool) or 0)
    screened = _num(stats.get("stage4_count"), None)
    final = int(_num(stats.get("final_count"), shortlisted) or 0)
    steps = [(raw, "scanned", "")]
    if screened is not None:
        steps.append((int(screened), "passed screening", ""))
    steps.append((final, "shortlisted", " last"))
    parts = []
    for i, (n, label, extra) in enumerate(steps):
        if i:
            parts.append('<span class="arrow" aria-hidden="true">&rarr;</span>')
        parts.append(f'<span class="step{extra}"><span class="n">{n}</span><span class="l">{label}</span></span>')
    return f'<div class="jp-pipe" aria-label="Ranking pipeline">{"".join(parts)}</div>'


def tier_bar_html(views: list[dict]) -> str:
    """One flat stacked bar of Tier 1/2/3 counts, plus a legend."""
    counts = {t: sum(1 for v in views if v["tier"] == t) for t in (1, 2, 3)}
    total = sum(counts.values()) or 1
    segs = "".join(
        f'<span class="t{t}" style="flex:{counts[t]} 1 0" title="Tier {t}: {counts[t]}"></span>'
        for t in (1, 2, 3) if counts[t]
    )
    legend = "".join(
        f'<span class="item"><span class="sw t{t}"></span>Tier {t}, {TIER_SHORT[t].lower()} <b>{counts[t]}</b></span>'
        for t in (1, 2, 3)
    )
    label = ", ".join(f"Tier {t}: {counts[t]} of {total}" for t in (1, 2, 3))
    return (
        f'<div class="jp-tierbar"><div class="jp-bar" role="img" aria-label="{label}">{segs}</div>'
        f'<div class="jp-legend">{legend}</div></div>'
    )


def render_shortlist(data: dict) -> None:
    views: list[dict] = data.get("views") or []
    stats: dict = data.get("stats") or {}
    st.markdown('<hr class="jp-rule">', unsafe_allow_html=True)

    left, right = st.columns([8, 4], vertical_alignment="bottom", gap="large")
    with left:
        st.markdown(
            '<h2 class="jp-h2">Your Shortlist</h2>'
            f'<p class="jp-summary">Ranked for {_esc(data.get("origin", "your resume"))}.</p>',
            unsafe_allow_html=True,
        )
    with right:
        if views:
            st.download_button(
                "Download shortlist (CSV)",
                data=build_csv(views),
                file_name="job_shortlist.csv",
                mime="text/csv",
                key="download_csv",
            )

    st.markdown(pipeline_html(stats, data.get("pool", 0), len(views)), unsafe_allow_html=True)

    if not views:
        st.write("")
        st.info(
            "None of today's listings were a clear match for this resume. "
            "A skills section that names specific tools (Python, React, SQL and so on) "
            "gives the matcher more to work with."
        )
        return

    st.markdown(tier_bar_html(views), unsafe_allow_html=True)
    st.markdown(
        '<p class="jp-note" style="margin-top:1.4rem">Click a row to see why it made the list.</p>',
        unsafe_allow_html=True,
    )
    st.markdown(shortlist_html(views), unsafe_allow_html=True)


def render_about() -> None:
    st.write("")
    with st.expander("About this ranking"):
        st.markdown(
            "Each job gets one priority score:\n\n"
            "**0.40 × skill overlap + 0.30 × semantic similarity + 0.20 × experience fit + 0.10 × title match**\n\n"
            "- **Skill overlap** is the share of the skills a listing names that also appear in your resume.\n"
            "- **Semantic similarity** compares the meaning of the two texts with the all-MiniLM-L6-v2 sentence model.\n"
            "- **Experience fit** is 1 when you meet the years a listing asks for (or it asks for none), "
            "0.5 when you are within a year, and 0 otherwise.\n"
            "- **Title match** compares the title at the top of your resume with the job title.\n\n"
            "Tiers sort the shortlist into what to do next:\n\n"
            "- **Tier 1, top priority:** you have more than 70% of the listed skills and fully meet the experience ask.\n"
            "- **Tier 3, needs a few skills:** you have less than 40% of the listed skills.\n"
            "- **Tier 2, good fit, learn a skill:** everything in between, including strong skill matches "
            "where you are a little short on years.\n\n"
            "Only listings that name at least one recognised technical skill are scored, "
            "and no company appears more than twice. The scores rank jobs for one resume. "
            "They are not hiring probabilities and should not be used to judge candidates."
        )


def render_footer() -> None:
    st.markdown(
        '<div class="jp-foot"><p>B.Tech project, Department of Electronics and Communication '
        "Engineering, SVNIT Surat. Samarth Kala (U23EC132), Pradnya Pagare (U23EC039), "
        "Princy Shekhaliya (U23EC067). Guide: Prof. PK Shah.</p>"
        f'<a href="{GITHUB_URL}" target="_blank" rel="noopener noreferrer">View source on GitHub</a></div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Job Application Prioritizer | SVNIT",
        page_icon=FAVICON_SVG,
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _load_css()

    try:
        with st.spinner("Loading today's listings..."):
            feed = load_feed()
    except Exception:
        log.exception("feed load failed")
        feed = {"jobs": [], "source": "empty", "fetched_at": "", "per_source": {},
                "warning": "The job feed could not be loaded. Try again in a few minutes."}

    render_top(feed)
    if st.session_state.get("shortlist"):
        render_shortlist(st.session_state["shortlist"])
    render_how_it_works()
    render_about()
    render_footer()


if __name__ == "__main__":
    main()
