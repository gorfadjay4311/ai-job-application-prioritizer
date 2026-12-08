"""Dashboard numbers built on top of the ranking: skill payoff, time saved,
and a meaning-only ranking for non-technical sectors.

Nothing here changes how the funnel ranks or tiers a job. These helpers read
its output (or the feed) and turn it into numbers a job seeker can act on.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

import numpy as np

# Our assumption for one careful read of a posting. Shown in the UI as an
# assumption, never as a measurement.
MINUTES_PER_POSTING = 4


def time_saved(scanned: int, shortlisted: int, minutes_per_posting: int = MINUTES_PER_POSTING) -> dict:
    """Reading time the shortlist saves, at an assumed minutes-per-posting."""
    scanned = max(0, int(scanned or 0))
    shortlisted = max(0, min(int(shortlisted or 0), scanned))
    skipped = scanned - shortlisted
    minutes = skipped * minutes_per_posting
    return {
        "skipped": skipped,
        "minutes": minutes,
        "hours": round(minutes / 60, 1),
        "minutes_per_posting": minutes_per_posting,
    }


def skill_payoff(results: Iterable[dict], limit: int = 6) -> list[dict]:
    """Which missing skill pays off most across the shortlist.

    For each skill missing from at least one shortlisted job, count:
        jobs      how many shortlisted jobs name it and you lack it
        upgrades  how many of those jobs would move up a tier if you added
                  only that skill (same tier rule the funnel uses)

    Sorted by upgrades, then jobs, then fewest weeks to learn.
    """
    from jobfeed.funnel import classify_tier
    from jobfeed.skills_meta import effort_vs_chance

    stats: dict[str, dict] = {}
    for job in results:
        if not isinstance(job, dict):
            continue
        matched = list(job.get("matched_skills") or [])
        missing = list(job.get("missing_skills") or [])
        n_required = int(job.get("n_required") or (len(matched) + len(missing)) or 0)
        if not missing or n_required <= 0:
            continue
        exp = job.get("experience_alignment")
        exp = 1.0 if exp is None else float(exp)
        tier_now = job.get("tier")
        if tier_now not in (1, 2, 3):
            tier_now = classify_tier(len(matched) / n_required, exp, n_required)
        for skill in missing:
            entry = stats.setdefault(skill, {"skill": skill, "jobs": 0, "upgrades": 0})
            entry["jobs"] += 1
            new_overlap = (len(matched) + 1) / n_required
            if classify_tier(new_overlap, exp, n_required) < tier_now:
                entry["upgrades"] += 1
    rows = []
    for entry in stats.values():
        meta = effort_vs_chance(entry["skill"])
        weeks = meta.get("effort_weeks") if isinstance(meta, dict) else None
        rows.append({
            **entry,
            "effort_weeks": weeks,
            "demand": meta.get("demand") if isinstance(meta, dict) else None,
            "verdict": meta.get("verdict") if isinstance(meta, dict) else None,
            "estimated": bool(meta.get("estimated")) if isinstance(meta, dict) else True,
        })
    rows.sort(key=lambda r: (-r["upgrades"], -r["jobs"], r["effort_weeks"] if r["effort_weeks"] else 99, r["skill"]))
    return rows[:limit]


_TITLE_LINE = re.compile(r"\S")


def _resume_title(resume_text: str) -> str:
    for line in (resume_text or "").splitlines():
        line = line.strip()
        if _TITLE_LINE.search(line) and len(line) <= 80:
            return line
    return ""


def _field(job: Any, name: str) -> str:
    value = job.get(name) if isinstance(job, dict) else getattr(job, name, "")
    return "" if value is None else str(value)


def rank_by_meaning(resume_text: str, jobs: list[Any], k: int = 10) -> list[dict]:
    """Rank any jobs (all sectors) by meaning alone.

    score = 0.75 x cosine(resume, title + first 1,500 characters of the post)
          + 0.25 x cosine(resume title line, job title)

    Used for non-technical categories, where the skill list has nothing to
    match. Labelled in the UI as a meaning-only ranking, without tiers.
    """
    if not jobs or not (resume_text or "").strip():
        return []
    from backend.matching.embeddings import embed_text, embed_texts

    resume_vec = np.asarray(embed_text(resume_text[:4000]), dtype=float)
    title_vec = np.asarray(embed_text(_resume_title(resume_text) or resume_text[:200]), dtype=float)
    bodies = [f"{_field(j, 'title')}. {_field(j, 'description_text')[:1500]}" for j in jobs]
    titles = [_field(j, "title") or "job" for j in jobs]
    body_vecs = np.asarray(embed_texts(bodies), dtype=float)
    title_vecs = np.asarray(embed_texts(titles), dtype=float)

    def _cos(matrix: np.ndarray, vec: np.ndarray) -> np.ndarray:
        denom = np.linalg.norm(matrix, axis=1) * (np.linalg.norm(vec) or 1.0)
        denom[denom == 0] = 1.0
        return np.clip(matrix @ vec / denom, 0.0, 1.0)

    meaning = _cos(body_vecs, resume_vec)
    title = _cos(title_vecs, title_vec)
    scores = 0.75 * meaning + 0.25 * title
    order = np.argsort(-scores)[:k]
    out = []
    for i in order:
        job = jobs[int(i)]
        s = float(scores[i])
        out.append({
            "id": _field(job, "id"),
            "title": _field(job, "title"),
            "company": _field(job, "company") or "Company not listed",
            "url": _field(job, "url"),
            "source": _field(job, "source"),
            "location": _field(job, "location_text"),
            "employment_type": _field(job, "employment_type"),
            "score": round(s, 4),
            "meaning": round(float(meaning[i]), 4),
            "title_match": round(float(title[i]), 4),
            "fit": "Strong match" if s >= 0.45 else ("Possible match" if s >= 0.32 else "Stretch"),
        })
    return out
