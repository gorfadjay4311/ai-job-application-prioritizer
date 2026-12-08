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
STEP_NAMES = ("Check your profile", "Choose your lanes", "Review screening", "Your dashboard")
JOB_TYPES = ("Any type", "Full-time", "Part-time", "Contract", "Internship")
REGIONS = ("Anywhere", "Worldwide-friendly", "Europe", "UK", "USA and Americas", "India and Asia")
TRACK_STATUSES = ["Saved", "Applied", "Interview", "Offer", "Rejected"]
TRACK_COLUMNS = ["Job", "Company", "Lane", "Status", "Applied on", "Follow up", "Notes", "Link"]

# Feather icons (MIT), stroke only, so they inherit the text colour.
_ICONS = {
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "filter": '<polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "trend": '<polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/>',
    "clipboard": '<path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><rect x="8" y="2" width="8" height="4" rx="1" ry="1"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "lock": '<rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
    "search": '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/>',
    "check": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
}


def _icon(name: str) -> str:
    return (
        '<svg class="jp-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{_ICONS[name]}</svg>'
    )


def _anchor(name: str) -> None:
    st.markdown(f'<div id="{name}" class="jp-anchor"></div>', unsafe_allow_html=True)


def _section_head(kicker: str, title: str, lede: str = "") -> None:
    lede_html = f'<p class="jp-sec-lede">{lede}</p>' if lede else ""
    st.markdown(
        f'<div class="jp-sec-head"><p class="jp-overline">{kicker}</p>'
        f'<h2 class="jp-h2">{title}</h2>{lede_html}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Feed helpers for categories, search and the wizard
# ---------------------------------------------------------------------------
def _feed_key(feed: dict) -> str:
    return f"{feed.get('source')}|{feed.get('fetched_at')}|{len(feed.get('jobs') or [])}"


@st.cache_data(show_spinner=False, max_entries=8)
def categorized_feed(feed_key: str) -> dict:
    """Category slug per job id, plus counts, for the current feed."""
    from jobfeed.categories import CATEGORIES, OTHER, categorize

    feed = load_feed()
    by_id: dict[str, str] = {}
    counts = {c.slug: 0 for c in CATEGORIES}
    counts[OTHER.slug] = 0
    for job in feed.get("jobs") or []:
        slug = categorize(job).slug
        by_id[str(job.get("id"))] = slug
        counts[slug] += 1
    return {"by_id": by_id, "counts": counts}


def _jobs_in_lanes(feed: dict, lanes: list[str]) -> list[dict]:
    cats = categorized_feed(_feed_key(feed))["by_id"]
    wanted = set(lanes)
    return [j for j in feed.get("jobs") or [] if cats.get(str(j.get("id"))) in wanted]


_REGION_WORDS = {
    "Worldwide-friendly": ("worldwide", "anywhere", "global", "remote"),
    "Europe": ("europe", "emea", "germany", "deutschland", "berlin", "munich", "münchen", "hamburg", "france",
               "paris", "spain", "netherlands", "amsterdam", "austria", "switzerland", "poland", "portugal",
               "italy", "sweden", "denmark", "ireland", "belgium", "cet", "eu"),
    "UK": ("uk", "united kingdom", "london", "england", "scotland", "britain"),
    "USA and Americas": ("usa", "us", "united states", "america", "americas", "canada", "latam", "mexico",
                         "brazil", "new york", "california", "est", "pst"),
    "India and Asia": ("india", "asia", "apac", "bangalore", "bengaluru", "mumbai", "pune", "delhi",
                       "hyderabad", "singapore", "philippines", "japan"),
}
_TYPE_WORDS = {
    "Full-time": ("full", "vollzeit", "permanent"),
    "Part-time": ("part", "teilzeit"),
    "Contract": ("contract", "freelance", "temporary", "contractor"),
    "Internship": ("intern", "werkstudent", "praktikum", "trainee", "working student"),
}


def _matches_words(text: str, words: tuple[str, ...]) -> bool:
    import re

    low = (text or "").lower()
    return any(re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", low) for w in words)


def apply_preferences(jobs: list[dict], job_type: str, region: str) -> list[dict]:
    """Keep jobs that fit the chosen type and region.

    Listings that do not state a type or a location are kept: missing data is
    not a reason to hide a job.
    """
    out = []
    for job in jobs:
        etype = str(job.get("employment_type") or "")
        if job_type in _TYPE_WORDS and etype:
            text = f"{etype} {job.get('title') or ''}"
            if not _matches_words(text, _TYPE_WORDS[job_type]):
                continue
        loc = f"{job.get('location_text') or ''} {job.get('country_hint') or ''}".strip()
        if region in _REGION_WORDS and loc and not _matches_words(loc, _REGION_WORDS[region]):
            continue
        out.append(job)
    return out


@st.cache_data(show_spinner=False, max_entries=16)
def rank_meaning_cached(resume_text: str, feed_key: str, job_ids: tuple[str, ...], k: int) -> list[dict]:
    from jobfeed.insights import rank_by_meaning

    feed = load_feed()
    wanted = set(job_ids)
    jobs = [j for j in feed.get("jobs") or [] if str(j.get("id")) in wanted]
    return rank_by_meaning(resume_text, jobs, k=k)


@st.cache_data(show_spinner=False, max_entries=16)
def rank_subset(resume_text: str, feed_key: str, job_ids: tuple[str, ...]) -> tuple[list[dict], dict]:
    """run_funnel on the jobs in the user's technical lanes."""
    from jobfeed.funnel import run_funnel

    feed = load_feed()
    wanted = set(job_ids)
    jobs = [_job_from_dict(j) for j in feed.get("jobs") or [] if str(j.get("id")) in wanted]
    results, stats = run_funnel(resume_text, jobs, k=SHORTLIST_SIZE)
    return list(results or []), dict(stats or {})


@st.cache_data(show_spinner=False, max_entries=16)
def read_profile(resume_text: str) -> dict:
    from backend.matching.skill_extractor import extract_skills
    from jobfeed.categories import suggest_categories
    from jobfeed.funnel import extract_resume_title, extract_resume_years

    return {
        "title": extract_resume_title(resume_text),
        "years": extract_resume_years(resume_text),
        "skills": sorted(set(extract_skills(resume_text))),
        "lanes": suggest_categories(resume_text, limit=3),
    }


@st.cache_data(show_spinner=False)
def ontology_skills() -> list[str]:
    from backend.matching.skill_extractor import get_default_extractor

    return sorted(get_default_extractor().ontology.skills)


# ---------------------------------------------------------------------------
# Tracker state (lives in this browser session; export to keep it)
# ---------------------------------------------------------------------------
def _tracker_rows() -> list[dict]:
    return list(st.session_state.get("tracker_base") or [])


def _editor_key() -> str:
    return f"tracker_editor_{st.session_state.get('tracker_ver', 0)}"


def _fold_editor_edits(rows: list[dict]) -> list[dict]:
    """Apply the data editor's pending edits to rows (edits, adds, deletes)."""
    state = st.session_state.get(_editor_key())
    if not isinstance(state, dict):
        return rows
    rows = [dict(r) for r in rows]
    for idx, changes in (state.get("edited_rows") or {}).items():
        i = int(idx)
        if 0 <= i < len(rows):
            rows[i].update(changes)
    for added in state.get("added_rows") or []:
        row = {c: "" for c in TRACK_COLUMNS}
        row["Status"] = "Saved"
        row.update(added)
        rows.append(row)
    deleted = {int(i) for i in (state.get("deleted_rows") or [])}
    return [r for i, r in enumerate(rows) if i not in deleted]


def _set_tracker(rows: list[dict]) -> None:
    st.session_state["tracker_base"] = rows
    st.session_state["tracker_ver"] = st.session_state.get("tracker_ver", 0) + 1


def add_to_tracker(items: list[dict]) -> int:
    """Add jobs to the tracker, skipping links already tracked. Returns count added."""
    rows = _fold_editor_edits(_tracker_rows())
    have = {(r.get("Link") or "", r.get("Job") or "") for r in rows}
    added = 0
    for item in items:
        key = (item.get("url") or "", item.get("title") or "")
        if key in have:
            continue
        rows.append({
            "Job": item.get("title") or "Untitled role",
            "Company": item.get("company") or "",
            "Lane": item.get("lane") or "",
            "Status": "Saved",
            "Applied on": None,
            "Follow up": None,
            "Notes": "",
            "Link": item.get("url") or "",
        })
        have.add(key)
        added += 1
    _set_tracker(rows)
    return added


def _to_date(value):
    from datetime import date, datetime

    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def tracker_metrics(rows: list[dict], today=None) -> dict:
    """Counts for the tracker KPIs. Reply rate = (interview + offer) / applications sent."""
    from datetime import date, timedelta

    today = today or date.today()
    counts = {s: 0 for s in TRACK_STATUSES}
    due = 0
    for r in rows:
        status = r.get("Status") if r.get("Status") in counts else "Saved"
        counts[status] += 1
        fu = _to_date(r.get("Follow up"))
        if fu is not None and status in ("Saved", "Applied", "Interview") and fu <= today + timedelta(days=2):
            due += 1
    sent = counts["Applied"] + counts["Interview"] + counts["Offer"] + counts["Rejected"]
    replies = counts["Interview"] + counts["Offer"]
    return {
        "tracked": len(rows),
        "counts": counts,
        "sent": sent,
        "reply_rate": (replies / sent) if sent else None,
        "due": due,
    }


def tracker_csv(rows: list[dict]) -> bytes:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=TRACK_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        clean = {}
        for c in TRACK_COLUMNS:
            v = r.get(c)
            if c in ("Applied on", "Follow up"):
                d = _to_date(v)
                clean[c] = d.isoformat() if d else ""
            else:
                clean[c] = "" if v is None else v
        writer.writerow(clean)
    return out.getvalue().encode("utf-8")


def tracker_from_csv(data: bytes) -> list[dict]:
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig", errors="replace")))
    rows = []
    for raw in reader:
        row = {c: (raw.get(c) or "").strip() for c in TRACK_COLUMNS}
        if not row["Job"]:
            continue
        if row["Status"] not in TRACK_STATUSES:
            row["Status"] = "Saved"
        for c in ("Applied on", "Follow up"):
            row[c] = _to_date(row[c])
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Landing sections
# ---------------------------------------------------------------------------
def nav_html() -> str:
    links = [("how", "How it works"), ("categories", "Categories"), ("search", "Search"),
             ("tracker", "Tracker"), ("faq", "FAQ")]
    items = "".join(f'<a href="#{a}">{t}</a>' for a, t in links)
    return (
        '<nav class="jp-nav" aria-label="Main">'
        '<a class="jp-logo" href="#start"><span class="mk">J</span>Job Prioritizer</a>'
        f'<div class="jp-navlinks">{items}</div>'
        '<a class="jp-navcta" href="#start">Upload resume</a></nav>'
    )


def hero_stats_html(feed: dict) -> str:
    s = feed_stats(feed)
    counts = categorized_feed(_feed_key(feed))["counts"] if feed.get("jobs") else {}
    hiring = sum(1 for k, n in counts.items() if n and k != "other")
    return (
        '<div class="jp-stats" aria-label="Job feed status">'
        f'<div class="jp-stat"><span class="n">{s["count"]}</span><span class="l">{_esc(s["kind"])}</span></div>'
        f'<div class="jp-stat" title="{_esc(s["source_names"])}"><span class="n plain">{s["sources"]}</span>'
        f'<span class="l">{"source" if s["sources"] == 1 else "sources"}</span></div>'
        f'<div class="jp-stat"><span class="n plain">{hiring}</span><span class="l">categories hiring</span></div>'
        f'<div class="jp-stat"><span class="n plain">{_esc(s["when"])}</span><span class="l">{_esc(s["when_label"])}</span></div>'
        "</div>"
    )


def render_hero(feed: dict) -> None:
    _anchor("start")
    left, right = st.columns([11, 9], gap="large")
    with left:
        st.markdown(
            '<p class="jp-overline">Free · open source · built at SVNIT Surat</p>'
            '<h1 class="jp-display">Which jobs should you apply to first?</h1>'
            '<p class="jp-lede">Upload your resume once. We read today\'s remote listings across '
            "tech, support, sales, design, writing and more, put the best fits first, and show you "
            "which missing skill would open the most doors.</p>"
            f"{hero_stats_html(feed)}"
            '<ul class="jp-ticks">'
            "<li>No sign-up. Your resume is read in memory and never stored.</li>"
            "<li>Every rank comes with its reasons: matched skills, missing skills, score parts.</li>"
            "<li>Track every application in one place and export it any time.</li></ul>",
            unsafe_allow_html=True,
        )
        if feed.get("warning"):
            st.warning(str(feed["warning"]))
    with right:
        with st.container(border=True, key="resume_card"):
            st.markdown(
                '<p class="jp-card-k">Step 1 of 4</p><p class="jp-card-t">Start with your resume</p>',
                unsafe_allow_html=True,
            )
            st.file_uploader("Upload a PDF or DOCX", type=["pdf", "docx"], key="resume_file")
            st.text_area(
                "Or paste the text",
                key="resume_text",
                height=120,
                placeholder="Paste your resume here. Plain text is fine.",
            )
            st.selectbox(
                "Or try a sample resume",
                options=list(SAMPLE_RESUMES),
                index=None,
                placeholder="Pick a sample",
                key="sample_choice",
                on_change=_use_sample,
            )
            if st.button("Analyze My Fit", type="primary", key="analyze", width="stretch"):
                start_wizard(feed)
            st.markdown(
                '<p class="jp-fine">Takes about 20 seconds the first time. Scores rank jobs for your '
                "resume. They are not the odds of getting hired.</p>",
                unsafe_allow_html=True,
            )


def render_proof() -> None:
    st.markdown(
        '<section class="jp-proof" aria-label="What is behind the ranking">'
        '<p class="jp-proof-k">Not a black box. What is behind the ranking:</p>'
        '<div class="jp-proof-grid">'
        '<div><b>+0.09</b><span>NDCG@10 gain of meaning-based matching over keyword matching, '
        "on 150 labelled resume-job pairs</span></div>"
        "<div><b>150</b><span>resume-job pairs labelled across 5 student profiles to test the ranking</span></div>"
        "<div><b>500+</b><span>automated tests run on every code change</span></div>"
        "<div><b>0</b><span>resumes stored. Your file is read in memory for your session only</span></div>"
        "</div>"
        '<p class="jp-proof-src">Live listings from public job boards: '
        '<a href="https://www.arbeitnow.com" target="_blank" rel="noopener noreferrer">Arbeitnow</a>, '
        '<a href="https://remotive.com" target="_blank" rel="noopener noreferrer">Remotive</a> and '
        '<a href="https://jobicy.com" target="_blank" rel="noopener noreferrer">Jobicy</a>.</p>'
        "</section>",
        unsafe_allow_html=True,
    )


def render_how_it_works() -> None:
    _anchor("how")
    _section_head("How it works", "Four steps from resume to a plan",
                  "You check every step. Nothing is ranked until you confirm what we read.")
    steps = [
        ("file", "01", "Upload your resume",
         "PDF, DOCX or pasted text. We read your title, years of experience and skills."),
        ("check", "02", "Confirm your profile",
         "Fix the role we detected and add any skill we missed. You stay in control of the input."),
        ("filter", "03", "Pick your lanes",
         "Choose job categories, job type and region. Screening removes senior-only, "
         '<span class="nw">non-English</span> and off-target posts.'),
        ("layers", "04", "Get a ranked plan",
         "Up to 12 jobs in three tiers, the skill with the biggest payoff, and a tracker for every application."),
    ]
    cards = "".join(
        f'<div class="jp-step-card">{_icon(ic)}<span class="k">{k}</span><h3>{t}</h3><p>{d}</p></div>'
        for ic, k, t, d in steps
    )
    st.markdown(f'<div class="jp-steps4">{cards}</div>', unsafe_allow_html=True)


def render_features() -> None:
    _section_head("What you get", "Spend your evenings on the right applications",
                  "Built for students and anyone looking for remote work, in any sector.")
    feats = [
        ("activity", "Live listings, every visit", "Pulled from three public job boards and refreshed every 15 "
         "minutes. If the boards are down, you see a saved copy and a clear notice."),
        ("filter", "Screening that saves time", "Senior-only, non-English and off-target posts are removed "
         "before anything is ranked, so the shortlist is short for a reason."),
        ("layers", "Three tiers, one decision", "Apply now, apply after learning one skill, or leave for later. "
         "Each tier has a written rule you can check."),
        ("target", "Skill gaps you can act on", "Every job shows the skills you have and the ones you lack. "
         "The dashboard names the one skill that moves the most jobs up a tier."),
        ("trend", "Effort vs. chance", "For each missing skill: rough weeks to learn it, how often jobs ask "
         "for it, and a verdict. Quick win, worth it, or skip for now."),
        ("clipboard", "Application tracker", "Save jobs, move them from applied to interview to offer, set "
         "follow-up dates, add notes, and export the whole list as CSV."),
    ]
    cards = "".join(
        f'<div class="jp-feat">{_icon(ic)}<h3>{t}</h3><p>{d}</p></div>' for ic, t, d in feats
    )
    st.markdown(f'<div class="jp-feats">{cards}</div>', unsafe_allow_html=True)


def render_reasons() -> None:
    reasons = [
        ("shield", "Real listings only", "Every job links to the original posting on a public job board. "
         "We don't write or host listings ourselves."),
        ("clock", "Hours back every week", "Reading 200 postings at 4 minutes each is over 13 hours. "
         "The shortlist cuts that to the dozen worth reading."),
        ("lock", "Private by design", "No account, no email, no stored resume. Your tracker stays in "
         "your browser session until you export it."),
        ("search", "Open about its method", "The scoring formula, tier rules and test results are published "
         "with the source code, failures included."),
    ]
    cards = "".join(
        f'<div class="jp-reason">{_icon(ic)}<div><h3>{t}</h3><p>{d}</p></div></div>' for ic, t, d in reasons
    )
    st.markdown(
        '<section class="jp-band"><div class="jp-sec-head"><p class="jp-overline">Why job seekers use it</p>'
        '<h2 class="jp-h2">Less scrolling, better applications</h2></div>'
        f'<div class="jp-reasons">{cards}</div></section>',
        unsafe_allow_html=True,
    )


def _job_rows_html(jobs: list[dict], show_fit: bool = False, empty: str = "No listings to show.") -> str:
    if not jobs:
        return f'<p class="jp-note">{_esc(empty)}</p>'
    rows = []
    for j in jobs:
        meta = " · ".join(x for x in [
            str(j.get("company") or ""),
            str(j.get("location_text") or j.get("location") or ""),
            str(j.get("employment_type") or ""),
        ] if x.strip())
        fit = ""
        if show_fit and j.get("fit"):
            cls = {"Strong match": "s", "Possible match": "p"}.get(j["fit"], "x")
            fit = f'<span class="jp-fit {cls}">{_esc(j["fit"])} · {round(float(j.get("score") or 0) * 100)}</span>'
        url = _safe_url(j.get("url"))
        link = (f'<a href="{_esc(url)}" target="_blank" rel="noopener noreferrer">Open listing</a>'
                if url else "")
        rows.append(
            f'<div class="jp-jobrow"><div><p class="t">{_esc(j.get("title") or "Untitled role")}</p>'
            f'<p class="m">{_esc(meta)}</p></div><div class="r">{fit}{link}</div></div>'
        )
    return f'<div class="jp-jobrows">{"".join(rows)}</div>'


def render_search(feed: dict) -> None:
    _anchor("search")
    _section_head("Search", "Search today's remote listings",
                  "Type a role, a skill or a company. Results come from the live feed you see above.")
    from jobfeed.categories import BY_SLUG, CATEGORIES

    c1, c2 = st.columns([3, 2], gap="medium")
    with c1:
        query = st.text_input("Search listings", key="search_q",
                              placeholder="For example: data entry, React, customer support")
    with c2:
        names = ["Any category"] + [c.name for c in CATEGORIES]
        cat_name = st.selectbox("Category", names, key="search_cat")
    query = (query or "").strip()
    if not query and cat_name == "Any category":
        st.markdown('<p class="jp-note">Start typing to see matching listings.</p>', unsafe_allow_html=True)
        return
    jobs = feed.get("jobs") or []
    if cat_name != "Any category":
        slug = next((c.slug for c in CATEGORIES if c.name == cat_name), None)
        jobs = _jobs_in_lanes(feed, [slug]) if slug else jobs
    if query:
        words = [w.lower() for w in query.split() if w]
        def hit(j: dict) -> int:
            title = str(j.get("title") or "").lower()
            body = f"{j.get('company') or ''} {j.get('description_text') or ''}".lower()
            if not all(w in title or w in body for w in words):
                return 0
            return 2 + sum(w in title for w in words)
        scored = [(hit(j), i, j) for i, j in enumerate(jobs)]
        jobs = [j for s, _, j in sorted((x for x in scored if x[0]), key=lambda x: (-x[0], x[1]))]
    total = len(jobs)
    st.markdown(
        f'<p class="jp-count"><b>{total}</b> listing{"s" if total != 1 else ""} found'
        f'{" · showing the first 15" if total > 15 else ""}</p>'
        + _job_rows_html(jobs[:15], empty="Nothing matches yet. Try a shorter word or another category."),
        unsafe_allow_html=True,
    )
    _ = BY_SLUG  # keep import for type hints in older Pythons


def categories_grid_html(counts: dict) -> str:
    from jobfeed.categories import CATEGORIES, GROUPS

    cols = []
    for group in GROUPS:
        items = []
        for c in CATEGORIES:
            if c.group != group:
                continue
            n = counts.get(c.slug, 0)
            cls = "jp-cat" + ("" if n else " zero")
            items.append(f'<li class="{cls}"><span>{_esc(c.name)}</span><b>{n}</b></li>')
        cols.append(f'<div class="jp-catcol"><h3>{_esc(group)}</h3><ul>{"".join(items)}</ul></div>')
    return f'<div class="jp-catgrid">{"".join(cols)}</div>'


def render_categories(feed: dict) -> None:
    _anchor("categories")
    from jobfeed.categories import BY_SLUG, CATEGORIES

    data = categorized_feed(_feed_key(feed)) if feed.get("jobs") else {"counts": {}, "by_id": {}}
    counts = data["counts"]
    total = sum(counts.values())
    _section_head(
        "Explore", "Explore remote job categories",
        f"{total} live listings sorted into {len(CATEGORIES)} categories. "
        "Numbers update with the feed; a grey zero means no listing in that category right now.",
    )
    st.markdown(categories_grid_html(counts), unsafe_allow_html=True)

    live = [c.slug for c in CATEGORIES if counts.get(c.slug)]
    if not live:
        return
    st.markdown('<p class="jp-h3" style="margin-top:1.6rem">Open a category</p>', unsafe_allow_html=True)
    pick = st.pills(
        "Open a category",
        options=live,
        format_func=lambda s: f"{BY_SLUG[s].name} · {counts.get(s, 0)}",
        key="cat_pick",
        label_visibility="collapsed",
    )
    if not pick:
        return
    jobs = _jobs_in_lanes(feed, [pick])
    resume = st.session_state.get("resume_final")
    if resume:
        with st.spinner("Sorting this category by fit with your resume..."):
            ranked = rank_meaning_cached(resume, _feed_key(feed), tuple(str(j.get("id")) for j in jobs), 12)
        st.markdown(
            f'<p class="jp-count"><b>{len(jobs)}</b> in {_esc(BY_SLUG[pick].name)}, sorted by how closely '
            "each listing matches your resume</p>" + _job_rows_html(ranked, show_fit=True),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<p class="jp-count"><b>{len(jobs)}</b> in {_esc(BY_SLUG[pick].name)} · upload your resume '
            "to sort them by fit</p>" + _job_rows_html(jobs[:12]),
            unsafe_allow_html=True,
        )


def render_faq() -> None:
    _anchor("faq")
    _section_head("FAQ", "Questions people ask")
    faqs = [
        ("Is it free? Do I need an account?",
         "Yes, it is free, and no, there is no account. The code is open source on GitHub."),
        ("What happens to my resume?",
         "It is read in memory to rank jobs during your visit. It is not saved, logged or sent anywhere else."),
        ("Which jobs does it cover?",
         "Remote and hybrid listings from Arbeitnow, Remotive and Jobicy, across tech, support, sales, "
         "marketing, design, writing, finance, healthcare and more."),
        ("How are technical and non-technical jobs ranked?",
         "Technical lanes use the full score: 0.40 skill overlap, 0.30 meaning, 0.20 experience, 0.10 title, "
         "then three tiers. Other lanes are ranked by meaning and title, because our skill list covers "
         "technical skills only. The dashboard labels which is which."),
        ("Is a high score a promise of an interview?",
         "No. Scores rank jobs for your resume. They are not hiring odds, and they say nothing about you as a "
         "candidate."),
        ("Does the tracker remember my jobs?",
         "For this browser session. Use Export CSV to keep it and Import CSV to bring it back next time."),
    ]
    items = "".join(f"<details class=\"jp-faq\"><summary>{_esc(q)}</summary><p>{_esc(a)}</p></details>"
                    for q, a in faqs)
    st.markdown(f'<div class="jp-faqs">{items}</div>', unsafe_allow_html=True)


def render_cta() -> None:
    st.markdown(
        '<section class="jp-cta"><h2>Your next application should be your best one.</h2>'
        "<p>Upload a resume and get a ranked plan in under a minute.</p>"
        '<a href="#start" class="jp-cta-btn">Start with your resume</a></section>',
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.markdown(
        '<footer class="jp-foot"><div class="jp-foot-grid">'
        '<div><p class="jp-logo plain"><span class="mk">J</span>Job Prioritizer</p>'
        "<p>An open, explainable job-ranking tool for job seekers.</p></div>"
        '<div><h4>Product</h4><a href="#how">How it works</a><a href="#categories">Categories</a>'
        '<a href="#search">Search</a><a href="#tracker">Tracker</a><a href="#faq">FAQ</a></div>'
        '<div><h4>Data</h4><a href="https://www.arbeitnow.com" target="_blank" rel="noopener noreferrer">Arbeitnow</a>'
        '<a href="https://remotive.com" target="_blank" rel="noopener noreferrer">Remotive</a>'
        '<a href="https://jobicy.com" target="_blank" rel="noopener noreferrer">Jobicy</a>'
        f'<a href="{GITHUB_URL}" target="_blank" rel="noopener noreferrer">View source on GitHub</a></div>'
        "</div><p class=\"jp-credit\">B.Tech project, Department of Electronics and Communication "
        "Engineering, SVNIT Surat. Samarth Kala (U23EC132), Pradnya Pagare (U23EC039), "
        "Princy Shekhaliya (U23EC067). Guide: Prof. PK Shah.</p></footer>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Wizard
# ---------------------------------------------------------------------------
def _resume_from_inputs() -> tuple[str, str] | None:
    """Return (text, origin) from the upload or paste box, or None after a warning."""
    uploaded = st.session_state.get("resume_file")
    if uploaded is not None:
        text, error = _read_upload(uploaded)
        if error:
            st.warning(error)
            return None
        origin = uploaded.name or "your file"
    else:
        text = st.session_state.get("resume_text") or ""
        origin = st.session_state.get("resume_origin") or "your pasted resume"
        if text.strip() and not any(text.strip() == s.strip() for s in SAMPLE_RESUMES.values()):
            origin = "your pasted resume"
    if not text.strip():
        st.warning("Add your resume first. Upload a PDF or DOCX, or paste the text.")
        return None
    if len(text.strip()) < MIN_RESUME_CHARS:
        st.warning("That is too short to rank against. Paste the full resume, skills section included.")
        return None
    return text.strip(), origin


def start_wizard(feed: dict) -> None:
    st.session_state.pop("shortlist", None)
    got = _resume_from_inputs()
    if got is None:
        st.session_state.pop("step", None)
        return
    text, origin = got
    profile = read_profile(text)
    st.session_state.update({
        "resume_raw": text,
        "resume_final": text,
        "origin": origin,
        "profile": profile,
        "step": 1,
        "w_title": profile["title"],
        "w_add_skills": [],
        "w_lanes": profile["lanes"] or ["software"],
        "w_type": JOB_TYPES[0],
        "w_region": REGIONS[0],
        "scroll_wizard": True,
    })


def _go(step: int) -> None:
    st.session_state["step"] = step
    st.session_state["scroll_wizard"] = True


def _scroll_to_wizard() -> None:
    """Bring the wizard into view after a step change (no-op if scripts are blocked)."""
    import streamlit.components.v1 as components

    components.html(
        "<script>const el = window.parent.document.getElementById('wizard');"
        "if (el) { el.scrollIntoView({behavior: 'smooth', block: 'start'}); }</script>",
        height=0,
    )


def _restart() -> None:
    for k in ("step", "shortlist", "profile", "resume_final", "resume_raw"):
        st.session_state.pop(k, None)


def stepper_html(current: int) -> str:
    items = []
    for i, name in enumerate(STEP_NAMES, 1):
        state = "done" if i < current else ("now" if i == current else "")
        aria = ' aria-current="step"' if i == current else ""
        items.append(f'<li class="{state}"{aria}><span class="dot">{i}</span><span class="nm">{name}</span></li>')
    return f'<ol class="jp-stepper" aria-label="Progress">{"".join(items)}</ol>'


def _final_resume() -> str:
    """The resume plus the user's confirmations, as the ranker will read it."""
    text = st.session_state.get("resume_raw") or ""
    title = (st.session_state.get("w_title") or "").strip()
    extra = st.session_state.get("w_add_skills") or []
    profile = st.session_state.get("profile") or {}
    if title and title != (profile.get("title") or ""):
        text = f"{title}\n{text}"
    if extra:
        text = f"{text}\nAdditional skills: {', '.join(extra)}"
    return text


def render_step_profile() -> None:
    profile = st.session_state.get("profile") or {}
    skills = profile.get("skills") or []
    years = profile.get("years")
    chips = "".join(f'<span class="jp-tag have">{_esc(s)}</span>' for s in skills) or \
        '<p class="jp-note">We did not find any skills from our list. Add them below.</p>'
    st.markdown(
        '<h3 class="jp-wz-t">Is this you?</h3>'
        '<p class="jp-wz-d">This is what the ranker will read. Fix anything that looks wrong.</p>'
        '<div class="jp-facts">'
        f'<div><span class="l">Role we detected</span><b>{_esc(profile.get("title") or "Not found")}</b></div>'
        f'<div><span class="l">Experience</span><b>{_esc(f"about {years:g} years" if years is not None else "Not stated")}</b></div>'
        f'<div><span class="l">Skills found</span><b>{len(skills)}</b></div></div>'
        f'<p class="jp-h3 in" style="margin-top:1.2rem">Skills we found</p><div class="jp-tags">{chips}</div>',
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.text_input("Target role", key="w_title", placeholder="For example: Junior Data Analyst",
                      help="Used for the title match. Leave it as detected if it is right.")
    with c2:
        options = [s for s in ontology_skills() if s not in set(skills)]
        st.multiselect("Add skills we missed", options=options, key="w_add_skills",
                       placeholder="Search our list of 100 skills")
    b1, b2, _ = st.columns([2, 2, 5])
    with b1:
        st.button("Looks right, next", type="primary", key="wz_next1", on_click=_go, args=(2,),
                  width="stretch")
    with b2:
        st.button("Start over", key="wz_restart", on_click=_restart, width="stretch")


def render_step_lanes(feed: dict) -> None:
    from jobfeed.categories import BY_SLUG, CATEGORIES

    counts = categorized_feed(_feed_key(feed))["counts"]
    st.markdown(
        '<h3 class="jp-wz-t">Where do you want to work?</h3>'
        '<p class="jp-wz-d">We picked lanes from your resume. Add or remove any. '
        "The number is how many live listings each lane has right now.</p>",
        unsafe_allow_html=True,
    )
    opts = [c.slug for c in CATEGORIES]
    st.pills("Job categories", options=opts, selection_mode="multi", key="w_lanes",
             format_func=lambda s: f"{BY_SLUG[s].name} · {counts.get(s, 0)}")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.segmented_control("Job type", JOB_TYPES, key="w_type")
    with c2:
        st.selectbox("Region", REGIONS, key="w_region",
                     help="Listings that don't state a location are always kept.")
    lanes = st.session_state.get("w_lanes") or []
    if not lanes:
        st.info("Pick at least one category to continue.")
    b1, b2, _ = st.columns([2, 2, 5])
    with b1:
        st.button("Next, review", type="primary", key="wz_next2", on_click=_go, args=(3,),
                  disabled=not lanes, width="stretch")
    with b2:
        st.button("Back", key="wz_back2", on_click=_go, args=(1,), width="stretch")


def _plan(feed: dict) -> dict:
    from jobfeed.categories import TECH_SLUGS
    from jobfeed.filters import is_probably_english

    lanes = list(st.session_state.get("w_lanes") or [])
    in_lanes = _jobs_in_lanes(feed, lanes)
    kept = apply_preferences(in_lanes, st.session_state.get("w_type") or JOB_TYPES[0],
                             st.session_state.get("w_region") or REGIONS[0])
    cats = categorized_feed(_feed_key(feed))["by_id"]
    tech = [j for j in kept if cats.get(str(j.get("id"))) in TECH_SLUGS]
    # The tech funnel screens out non-English posts itself; do the same here.
    other = [j for j in kept if cats.get(str(j.get("id"))) not in TECH_SLUGS
             and is_probably_english(str(j.get("title") or ""), str(j.get("description") or ""))]
    return {"lanes": lanes, "total": len(feed.get("jobs") or []), "in_lanes": len(in_lanes),
            "kept": len(kept), "tech": tech, "other": other}


def render_step_review(feed: dict) -> None:
    plan = _plan(feed)
    tech_n, other_n = len(plan["tech"]), len(plan["other"])
    st.markdown(
        '<h3 class="jp-wz-t">Here is what we will rank</h3>'
        '<p class="jp-wz-d">Check the numbers, then rank. You can come back and change your lanes.</p>'
        '<div class="jp-funnel">'
        f'<div><b>{plan["total"]}</b><span>live listings</span></div><i>&rarr;</i>'
        f'<div><b>{plan["in_lanes"]}</b><span>in your lanes</span></div><i>&rarr;</i>'
        f'<div><b>{plan["kept"]}</b><span>match type and region</span></div></div>'
        '<ul class="jp-rules">'
        f"<li><b>{tech_n}</b> technical listings get the full score and a tier. Before scoring we screen "
        "out senior-only posts (staff, principal, director, or 4+ years asked), non-English posts, "
        "non-technical titles, and posts naming fewer than two specific skills.</li>"
        f"<li><b>{other_n}</b> listings in other lanes are ranked by meaning and title, without tiers, "
        "because our skill list covers technical skills only.</li></ul>",
        unsafe_allow_html=True,
    )
    b1, b2, _ = st.columns([2, 2, 5])
    with b1:
        if st.button("Rank my jobs", type="primary", key="rank", disabled=not (tech_n or other_n),
                     width="stretch"):
            run_ranking(feed, plan)
            if st.session_state.get("step") == 4:
                st.rerun()
    with b2:
        st.button("Back", key="wz_back3", on_click=_go, args=(2,), width="stretch")


def run_ranking(feed: dict, plan: dict) -> None:
    from jobfeed.categories import BY_SLUG
    from jobfeed.insights import skill_payoff, time_saved

    resume = _final_resume()
    st.session_state["resume_final"] = resume
    key = _feed_key(feed)
    results, stats, other = [], {}, []
    try:
        with st.spinner("Ranking your lanes. The first run loads the language model and takes about 20 seconds."):
            if plan["tech"]:
                results, stats = rank_subset(resume, key, tuple(str(j.get("id")) for j in plan["tech"]))
            if plan["other"]:
                other = rank_meaning_cached(resume, key, tuple(str(j.get("id")) for j in plan["other"]), 10)
    except Exception:
        log.exception("ranking failed")
        st.error("Something went wrong while ranking. Try again, and if it keeps happening, paste the resume as plain text.")
        return
    cats = categorized_feed(key)["by_id"]
    for item in other:
        item["lane"] = BY_SLUG.get(cats.get(item["id"], "other"), BY_SLUG["other"]).name
    all_views = build_views(results)
    # A job where the resume has none of the named skills is not a shortlist
    # pick, whatever its meaning score. Hidden here, counted on screen.
    views = [v for v in all_views if v["skill_overlap"] > 0]
    hidden = len(all_views) - len(views)
    for v in views:
        v["lane"] = BY_SLUG.get(cats.get(v["id"], "other"), BY_SLUG["other"]).name
    shown = len(views) + len(other)
    st.session_state["shortlist"] = {
        "views": views,
        "stats": stats,
        "origin": st.session_state.get("origin", "your resume"),
        "pool": plan["total"],
        "tech_pool": len(plan["tech"]),
        "other": other,
        "payoff": skill_payoff(results),
        "saved": time_saved(plan["total"], shown),
        "lanes": [BY_SLUG[s].name for s in plan["lanes"] if s in BY_SLUG],
        "hidden_zero": hidden,
    }
    st.session_state["step"] = 4
    st.session_state["scroll_wizard"] = True


def render_wizard(feed: dict) -> None:
    step = int(st.session_state.get("step") or 0)
    if not step:
        return
    _anchor("wizard")
    if st.session_state.pop("scroll_wizard", False):
        _scroll_to_wizard()
    with st.container(border=True, key="wizard_card"):
        st.markdown(stepper_html(step), unsafe_allow_html=True)
        if step == 1:
            render_step_profile()
        elif step == 2:
            render_step_lanes(feed)
        elif step == 3:
            render_step_review(feed)
        elif step == 4 and st.session_state.get("shortlist"):
            render_dashboard(st.session_state["shortlist"])


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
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


def kpis_html(data: dict) -> str:
    views = data.get("views") or []
    payoff = data.get("payoff") or []
    saved = data.get("saved") or {}
    t1 = sum(1 for v in views if v["tier"] == 1)
    best = payoff[0] if payoff else None
    best_txt = _esc(best["skill"]) if best else "None needed"
    best_sub = (f"moves {best['upgrades']} job{'s' if best['upgrades'] != 1 else ''} up a tier"
                if best and best["upgrades"] else
                (f"missing in {best['jobs']} of your jobs" if best else "no gaps in your shortlist"))
    shown = len(views) + len(data.get("other") or [])
    cards = [
        ("Ranked for you", str(shown), f"from {data.get('pool', 0)} live listings"),
        ("Apply now", str(t1), "Tier 1 jobs, top priority"),
        ("Reading time saved", f"{saved.get('hours', 0):g} h",
         f"at an assumed {saved.get('minutes_per_posting', 4)} min per posting"),
        ("Best skill to learn", best_txt, best_sub),
    ]
    return '<div class="jp-kpis">' + "".join(
        f'<div class="jp-kpi"><span class="l">{l}</span><b>{v}</b><span class="s">{_esc(s)}</span></div>'
        for l, v, s in cards
    ) + "</div>"


def payoff_html(payoff: list[dict]) -> str:
    if not payoff:
        return '<p class="jp-note">Your shortlist has no missing skills. Nothing to learn first.</p>'
    top = max(max(r["jobs"] for r in payoff), 1)
    rows = []
    for r in payoff:
        weeks = f'{int(r["effort_weeks"])} wk' if r.get("effort_weeks") else "n/a"
        rough = " (rough)" if r.get("estimated") else ""
        up = (f'<span class="up">+{r["upgrades"]} tier up</span>' if r["upgrades"] else "")
        rows.append(
            f'<div class="jp-pay"><div class="h"><span class="sk">{_esc(r["skill"])}</span>{up}'
            f'<span class="mt">{_esc(weeks + rough)} · {_esc(r.get("verdict") or "")}</span></div>'
            f'<div class="bar"><span style="width:{round(r["jobs"] / top * 100)}%"></span></div>'
            f'<span class="ft">asked for in {r["jobs"]} of your shortlisted jobs</span></div>'
        )
    return ('<div class="jp-pays">' + "".join(rows) + "</div>"
            '<p class="jp-est">Weeks and demand are our team\'s estimates, not measured data.</p>')


def plan_html(data: dict) -> str:
    views = data.get("views") or []
    other = data.get("other") or []
    payoff = data.get("payoff") or []
    t1 = [v for v in views if v["tier"] == 1]
    steps = []
    if t1:
        steps.append(f"Apply to your {len(t1)} Tier 1 job{'s' if len(t1) != 1 else ''} first, starting with "
                     f"<b>{_esc(t1[0]['title'])}</b>.")
    elif views:
        steps.append(f"No Tier 1 job yet. Start with <b>{_esc(views[0]['title'])}</b>, the strongest match.")
    elif other:
        steps.append(f"Start with <b>{_esc(other[0]['title'])}</b>, the closest match in your lanes.")
    best = next((r for r in payoff if r["upgrades"]), payoff[0] if payoff else None)
    if best:
        weeks = f"about {int(best['effort_weeks'])} weeks" if best.get("effort_weeks") else "a few weeks"
        gain = (f"moves {best['upgrades']} job{'s' if best['upgrades'] != 1 else ''} up a tier"
                if best["upgrades"] else f"is asked for in {best['jobs']} of your jobs")
        steps.append(f"Learn <b>{_esc(best['skill'])}</b> ({weeks}). It {gain}.")
    steps.append("Save every job you apply to in the tracker below, with a follow-up date a week out.")
    items = "".join(f"<li>{s}</li>" for s in steps)
    return f'<ol class="jp-plan">{items}</ol>'


def render_dashboard(data: dict) -> None:
    views: list[dict] = data.get("views") or []
    other: list[dict] = data.get("other") or []
    stats: dict = data.get("stats") or {}
    _anchor("dashboard")
    left, right = st.columns([8, 4], vertical_alignment="bottom", gap="large")
    with left:
        lanes = ", ".join(data.get("lanes") or []) or "your lanes"
        st.markdown(
            '<h2 class="jp-h2">Your Shortlist</h2>'
            f'<p class="jp-summary">Ranked for {_esc(data.get("origin", "your resume"))} in {_esc(lanes)}.</p>',
            unsafe_allow_html=True,
        )
    with right:
        if views:
            st.download_button("Download shortlist (CSV)", data=build_csv(views),
                               file_name="job_shortlist.csv", mime="text/csv", key="download_csv",
                               width="stretch")
    st.markdown(kpis_html(data), unsafe_allow_html=True)

    if data.get("tech_pool"):
        st.markdown(pipeline_html({**stats, "final_count": len(views)}, data.get("tech_pool", 0), len(views)),
                    unsafe_allow_html=True)
    if views:
        st.markdown(tier_bar_html(views), unsafe_allow_html=True)

    c1, c2 = st.columns([7, 5], gap="large")
    with c1:
        st.markdown('<p class="jp-h3 in">Skills with the biggest payoff</p>', unsafe_allow_html=True)
        st.markdown(payoff_html(data.get("payoff") or []), unsafe_allow_html=True)
    with c2:
        st.markdown('<p class="jp-h3 in">Your plan this week</p>', unsafe_allow_html=True)
        st.markdown(plan_html(data), unsafe_allow_html=True)

    st.markdown('<p class="jp-h3 in" style="margin-top:1.8rem">Technical jobs, ranked and tiered</p>',
                unsafe_allow_html=True)
    if views:
        hidden = int(data.get("hidden_zero") or 0)
        extra = (f" We hid {hidden} job{'s' if hidden != 1 else ''} where you have none of the skills it names."
                 if hidden else "")
        st.markdown(f'<p class="jp-note">Click a row to see why it made the list.{extra}</p>',
                    unsafe_allow_html=True)
        st.markdown(shortlist_html(views), unsafe_allow_html=True)
    elif data.get("tech_pool"):
        st.info("None of the technical listings in your lanes were a clear match. A skills section that "
                "names specific tools (Python, React, SQL and so on) gives the matcher more to work with.")
    else:
        st.markdown('<p class="jp-note">You did not pick a technical lane, so there are no tiers this time.</p>',
                    unsafe_allow_html=True)

    if other:
        st.markdown(
            '<p class="jp-h3 in" style="margin-top:1.8rem">Your other lanes, ranked by meaning</p>'
            '<p class="jp-note">No tiers here: our skill list covers technical roles, so these are '
            "sorted by how closely the listing reads like your resume.</p>"
            + _job_rows_html(other, show_fit=True),
            unsafe_allow_html=True,
        )

    # Save to tracker
    pool = [{"title": v["title"], "company": v["company"], "url": v["url"],
             "lane": f'{v.get("lane", "")} · Tier {v["tier"]}'} for v in views]
    pool += [{"title": o["title"], "company": o["company"], "url": o["url"],
              "lane": f'{o.get("lane", "")} · {o.get("fit", "")}'} for o in other]
    if pool:
        st.markdown('<p class="jp-h3 in" style="margin-top:1.8rem">Save jobs to your tracker</p>',
                    unsafe_allow_html=True)
        labels = [f'{p["title"]} · {p["company"]}' for p in pool]
        c1, c2, c3 = st.columns([6, 2, 2], vertical_alignment="bottom")
        with c1:
            chosen = st.multiselect("Pick jobs to track", labels, key="track_pick",
                                    placeholder="Choose one or more jobs")
        with c2:
            if st.button("Add to tracker", key="track_add", width="stretch", disabled=not chosen):
                n = add_to_tracker([pool[labels.index(c)] for c in chosen])
                st.toast(f"Added {n} job{'s' if n != 1 else ''} to your tracker.")
        with c3:
            t1 = [p for p, v in zip(pool, views) if v["tier"] == 1]
            if st.button("Track all Tier 1", key="track_t1", width="stretch", disabled=not t1):
                n = add_to_tracker(t1)
                st.toast(f"Added {n} Tier 1 job{'s' if n != 1 else ''} to your tracker.")

    b1, b2, _ = st.columns([2, 2, 5])
    with b1:
        st.button("Change lanes", key="wz_back4", on_click=_go, args=(2,), width="stretch")
    with b2:
        st.button("New resume", key="wz_restart4", on_click=_restart, width="stretch")


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------
def tracker_pipeline_html(metrics: dict) -> str:
    counts = metrics["counts"]
    total = max(metrics["tracked"], 1)
    segs = "".join(
        f'<div class="st s{i}"><b>{counts[s]}</b><span>{s}</span>'
        f'<i style="width:{round(counts[s] / total * 100)}%"></i></div>'
        for i, s in enumerate(TRACK_STATUSES)
    )
    return f'<div class="jp-trackpipe">{segs}</div>'


def render_tracker() -> None:
    import pandas as pd

    _anchor("tracker")
    _section_head("Tracker", "Track every application",
                  "Save jobs from your dashboard or add your own rows. Change the status as you hear back.")
    rows = _fold_editor_edits(_tracker_rows())
    m = tracker_metrics(rows)
    rate = f"{round(m['reply_rate'] * 100)}%" if m["reply_rate"] is not None else "n/a"
    cards = [
        ("Tracked", str(m["tracked"]), "jobs in your list"),
        ("Applications sent", str(m["sent"]), "applied or further"),
        ("Reply rate", rate, "interviews and offers per application"),
        ("Follow-ups due", str(m["due"]), "within the next 2 days"),
    ]
    st.markdown('<div class="jp-kpis">' + "".join(
        f'<div class="jp-kpi"><span class="l">{l}</span><b>{v}</b><span class="s">{s}</span></div>'
        for l, v, s in cards) + "</div>" + tracker_pipeline_html(m), unsafe_allow_html=True)

    base = _tracker_rows()
    df = pd.DataFrame(base, columns=TRACK_COLUMNS)
    for c in ("Applied on", "Follow up"):
        df[c] = pd.to_datetime(df[c], errors="coerce").dt.date
    st.data_editor(
        df,
        key=_editor_key(),
        num_rows="dynamic",
        width="stretch",
        hide_index=True,
        column_config={
            "Job": st.column_config.TextColumn("Job", required=True, width="large"),
            "Company": st.column_config.TextColumn("Company"),
            "Lane": st.column_config.TextColumn("Lane", disabled=False),
            "Status": st.column_config.SelectboxColumn("Status", options=TRACK_STATUSES, required=True,
                                                       default="Saved"),
            "Applied on": st.column_config.DateColumn("Applied on", format="D MMM YYYY"),
            "Follow up": st.column_config.DateColumn("Follow up", format="D MMM YYYY"),
            "Notes": st.column_config.TextColumn("Notes", width="medium"),
            "Link": st.column_config.LinkColumn("Link", display_text="Open"),
        },
    )
    if not rows:
        st.markdown('<p class="jp-note">Your tracker is empty. Rank your resume and press '
                    '"Add to tracker", or add a row yourself with the + below the table.</p>',
                    unsafe_allow_html=True)
    c1, c2 = st.columns([2, 7], vertical_alignment="top")
    with c1:
        st.download_button("Export CSV", data=tracker_csv(rows), file_name="application_tracker.csv",
                           mime="text/csv", key="tracker_export", disabled=not rows,
                           width="stretch")
    with c2:
        with st.expander("Import a saved tracker (CSV)"):
            up = st.file_uploader("Tracker CSV", type=["csv"], key="tracker_import",
                                  label_visibility="collapsed")
            if up is not None and st.session_state.get("tracker_import_done") != up.file_id:
                imported = tracker_from_csv(up.getvalue())
                _set_tracker(_fold_editor_edits(_tracker_rows()) + imported)
                st.session_state["tracker_import_done"] = up.file_id
                st.toast(f"Imported {len(imported)} rows.")
                st.rerun()
    st.markdown('<p class="jp-fine">The tracker lives in this browser tab. Export it before you close the '
                "page if you want to keep it.</p>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="Job Prioritizer | Rank remote jobs against your resume",
        page_icon=FAVICON_SVG,
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _load_css()
    # Streamlit drops a widget's value when the widget is not on screen in a
    # run. The wizard hides earlier steps, so re-assign their values each run.
    for key in ("w_title", "w_add_skills", "w_lanes", "w_type", "w_region"):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]

    try:
        with st.spinner("Loading today's listings..."):
            feed = load_feed()
    except Exception:
        log.exception("feed load failed")
        feed = {"jobs": [], "source": "empty", "fetched_at": "", "per_source": {},
                "warning": "The job feed could not be loaded. Try again in a few minutes."}

    st.markdown(nav_html(), unsafe_allow_html=True)
    render_hero(feed)
    render_wizard(feed)
    render_proof()
    render_how_it_works()
    render_features()
    render_reasons()
    render_search(feed)
    render_categories(feed)
    render_tracker()
    render_faq()
    render_cta()
    render_footer()


if __name__ == "__main__":
    main()
