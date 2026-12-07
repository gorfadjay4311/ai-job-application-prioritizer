"""Job ranking funnel: cheap recall, early-career filter, hybrid score, tiers.

Stage order in run_funnel:

    1. TF-IDF recall          keep the stage4_cutoff jobs closest to the resume
    2. Early-career filter    jobfeed.filters.is_early_career
       English-only filter    jobfeed.filters.is_probably_english (README
                              scope: non-English postings are not ranked)
       Technical-role filter  jobfeed.filters.is_technical_role (sales,
                              office, HR, marketing titles are not ranked)
    3. analyze()              chunked SBERT similarity + ontology skill match
    4. Hard drop              jobs with fewer than MIN_SPECIFIC_SKILLS (2)
                              recognised skills outside GENERIC_SKILLS; this
                              includes every job with n_required == 0
    5. Score                  hybrid score + tier per job (score_jobs)
    6. Sort                   tier ascending, then hybrid score descending
    7. Company cap            at most 2 jobs per company
    8. Top k

Hybrid score (weights sum to 1.0, see WEIGHTS):

    0.40 * Skill_Overlap         fraction of the job's recognised skills the
                                 resume has (analysis.coverage, 0.0 when None)
    0.30 * Semantic_Similarity   chunked cosine similarity, clipped to [0, 1]
    0.20 * Experience_Alignment  1.0 / 0.5 / 0.0, see experience_alignment()
    0.10 * Title_Match           cosine of resume title vs job title, [0, 1]

Every component is an absolute value for that one (resume, job) pair. Nothing
is normalised against the other jobs in the batch, so a job keeps the same
score whatever else happens to be in the pool. (The earlier version used
percentile ranks, which made a job's score depend on its neighbours.)
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.matching.pipeline import analyze
from jobfeed.filters import is_early_career, is_probably_english, is_technical_role
from jobfeed.schema import JobPosting
from jobfeed.skills_meta import rank_missing_skills

WEIGHTS: Dict[str, float] = {
    "skill_overlap": 0.40,
    "semantic": 0.30,
    "experience": 0.20,
    "title": 0.10,
}

TIER_LABELS: Dict[int, str] = {
    1: "Top priority",
    2: "Good fit, learn a skill",
    3: "Needs a few skills",
}

COMPANY_CAP = 2

# Thin-evidence guard for run_funnel (not score_jobs). Ontology skills that
# almost every office job lists: a match that rests only on these says nothing
# about a technical fit ("Remote Office Assistant" asking for Excel). The
# ontology has no "tools" or "soft skills" category, so the set is named here.
# Jira, Slack and Microsoft Office are not in the ontology, so they are never
# recognised in the first place.
GENERIC_SKILLS = frozenset({"Excel", "Git", "Agile"})

# run_funnel drops a job with fewer than this many recognised skills outside
# GENERIC_SKILLS: one named tool is not enough evidence to rank a job.
MIN_SPECIFIC_SKILLS = 2


def specific_skill_count(skills: Iterable[str]) -> int:
    """Number of distinct recognised skills that are not in GENERIC_SKILLS."""
    return len({s for s in skills if s not in GENERIC_SKILLS})


# Tier 1 needs at least this many recognised skills in the job (see
# classify_tier). With one or two skills, a 100% overlap is not evidence.
MIN_SKILLS_FOR_TIER1 = 3


# ---------------------------------------------------------------------------
# Kept for backwards compatibility (no longer used by run_funnel).
# ---------------------------------------------------------------------------
def _percentile_rank(scores: list[float]) -> list[float]:
    """Percentile rank of each score within the list (0.0 lowest, 1.0 highest).

    No longer used by run_funnel: ranking moved to absolute hybrid scores so a
    job's score does not depend on the rest of the batch. Kept because other
    code may still import it.
    """
    if len(scores) == 0:
        return []
    order = np.argsort(np.argsort(scores))
    return (order / (len(scores) - 1)).tolist() if len(scores) > 1 else [1.0]


def _clip01(x: Optional[float]) -> float:
    """Clip a value to [0, 1]; None and NaN become 0.0."""
    if x is None:
        return 0.0
    x = float(x)
    if x != x:  # NaN
        return 0.0
    return max(0.0, min(1.0, x))


# ---------------------------------------------------------------------------
# Experience
# ---------------------------------------------------------------------------
_NUMBER_WORDS: Dict[str, float] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_NUM = r"(?:\d{1,2}(?:\.\d)?|" + "|".join(_NUMBER_WORDS) + r")"

# A year count is a number (optionally a range) immediately followed by an
# optional "+" and the word year/years/yr/yrs. Rules that keep false positives
# out:
#   - the number must not be glued to a digit, '.', ',', '$', '/', or letters
#     on its left, so "$120,000 a year", "24/7", "Python 3", "2024" never match;
#   - the year word must follow the number with only spaces between them, so
#     "4-year degree" (a hyphenated adjective) and "per year" do not match;
#   - "N years ago", "N years old", "N years of age" are not experience;
#   - a mention preceded by "past", "last", "next", "first", "within",
#     "every" or "in" is a time period, not a requirement ("in the past 5 years");
#   - values above 40 are ignored.
_YEARS_RE = re.compile(
    r"(?<![\w.,$/€£-])"
    r"(?P<lo>" + _NUM + r")"
    r"(?:\s*(?:-|–|to)\s*(?P<hi>" + _NUM + r"))?"
    r"\s*\+?\s*(?:years?|yrs?)\b"
    r"(?!\s+(?:ago|old)\b)(?!\s+of\s+age\b)",
    re.IGNORECASE,
)
_PERIOD_BEFORE_RE = re.compile(
    r"\b(?:past|last|next|first|within|every|in)\s+(?:the\s+)?$", re.IGNORECASE
)
_MAX_PLAUSIBLE_YEARS = 40.0


def _to_number(token: str) -> float:
    token = token.strip().lower()
    if token in _NUMBER_WORDS:
        return float(_NUMBER_WORDS[token])
    return float(token)


def _year_mentions(text: str) -> List[float]:
    """Return every explicit year count found in text, in order.

    A range ("3-5 years", "2 to 4 yrs") contributes its lower bound.
    """
    if not text:
        return []
    values: List[float] = []
    for m in _YEARS_RE.finditer(text):
        before = text[max(0, m.start() - 20):m.start()]
        if _PERIOD_BEFORE_RE.search(before):
            continue
        lo = _to_number(m.group("lo"))
        if 0 < lo <= _MAX_PLAUSIBLE_YEARS:
            values.append(lo)
    return values


def extract_years(text: str, mode: str = "max") -> Optional[float]:
    """Find explicit year counts in text ("4 years", "3+ years", "3-5 yrs").

    Args:
        text: Resume or job description text.
        mode: "max" for a resume (the largest number of years mentioned) or
            "min" for a job (the smallest requirement found, so "3-5 years"
            gives 3). Default "max". Use extract_resume_years /
            extract_required_years when the intent should be explicit.

    Returns:
        Years as a float, or None when no year count is present.
    """
    if mode not in ("max", "min"):
        raise ValueError("mode must be 'max' or 'min'")
    values = _year_mentions(text)
    if not values:
        return None
    return max(values) if mode == "max" else min(values)


def extract_resume_years(resume_text: str) -> Optional[float]:
    """Largest year count mentioned in a resume, or None if there is none."""
    return extract_years(resume_text, mode="max")


def extract_required_years(job_text: str) -> Optional[float]:
    """Smallest year requirement mentioned in a job, or None if there is none."""
    return extract_years(job_text, mode="min")


def experience_alignment(
    resume_years: Optional[float], required_years: Optional[float]
) -> float:
    """Score how well the candidate's years meet the job's requirement.

    Rules:
        job states no requirement         -> 1.0
        resume_years >= required          -> 1.0
        required - resume_years <= 1      -> 0.5
        otherwise                         -> 0.0

    A resume with no year count (None) is treated as 0 years, i.e. a fresh
    graduate.
    """
    if required_years is None:
        return 1.0
    have = float(resume_years) if resume_years is not None else 0.0
    need = float(required_years)
    if have >= need:
        return 1.0
    if need - have <= 1.0:
        return 0.5
    return 0.0


# ---------------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------------
_ROLE_WORDS = (
    "engineer", "developer", "analyst", "scientist", "designer", "intern",
    "architect", "programmer", "consultant", "administrator", "specialist",
    "researcher", "technician", "manager", "lead", "devops", "sre",
    "tester", "trainee", "graduate", "associate", "coder",
)
_ROLE_RE = re.compile(r"\b(?:" + "|".join(_ROLE_WORDS) + r")s?\b", re.IGNORECASE)
_TITLE_SCAN_LINES = 5
_TITLE_MAX_WORDS = 8
_TITLE_MAX_CHARS = 60


def extract_resume_title(resume_text: str) -> str:
    """Return the candidate's headline role from the top of a resume.

    Looks at the first 5 non-empty lines and returns the first short line
    (at most 8 words and 60 characters) that contains a role word such as
    engineer, developer, analyst, scientist, designer or intern. Lines that
    hold an email address or a URL are skipped. Returns "" when no such line
    exists.
    """
    if not resume_text:
        return ""
    lines = [ln.strip() for ln in resume_text.splitlines() if ln.strip()]
    for line in lines[:_TITLE_SCAN_LINES]:
        candidate = re.sub(r"^(?:title|role|position)\s*:\s*", "", line, flags=re.IGNORECASE)
        candidate = candidate.strip(" \t-|:;,.")
        if not candidate or "@" in candidate or "http" in candidate.lower():
            continue
        if len(candidate) > _TITLE_MAX_CHARS or len(candidate.split()) > _TITLE_MAX_WORDS:
            continue
        if _ROLE_RE.search(candidate):
            return candidate
    return ""


def _title_matches(resume_title: str, job_titles: List[str]) -> List[float]:
    """Cosine similarity of the resume title against each job title, in [0, 1].

    Each distinct title is embedded once per call (one batched encode).
    """
    if not resume_title or not job_titles:
        return [0.0] * len(job_titles)
    from backend.matching.embeddings import embed_texts

    unique = [t for t in dict.fromkeys(t.strip() for t in job_titles) if t]
    if not unique:
        return [0.0] * len(job_titles)
    vectors = embed_texts([resume_title] + unique)
    mat = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(mat, axis=1)
    norms[norms == 0] = 1.0
    mat = mat / norms[:, None]
    sims = mat[1:] @ mat[0]
    cache = {t: _clip01(float(s)) for t, s in zip(unique, sims)}
    return [cache.get(t.strip(), 0.0) for t in job_titles]


# ---------------------------------------------------------------------------
# Score and tier
# ---------------------------------------------------------------------------
def hybrid_score(
    skill_overlap: float,
    semantic: float,
    experience_alignment: float,
    title_match: float,
) -> float:
    """Weighted sum 0.40*skills + 0.30*semantic + 0.20*experience + 0.10*title.

    Each input is clipped to [0, 1] first, so the result is in [0, 1].
    """
    return (
        WEIGHTS["skill_overlap"] * _clip01(skill_overlap)
        + WEIGHTS["semantic"] * _clip01(semantic)
        + WEIGHTS["experience"] * _clip01(experience_alignment)
        + WEIGHTS["title"] * _clip01(title_match)
    )


def classify_tier(
    skill_overlap: float,
    experience_alignment: float,
    n_required: Optional[int] = None,
) -> int:
    """Assign a priority tier from skill overlap and experience alignment.

    Rules are checked in this order, and the first match wins:

        Tier 1  skill_overlap > 0.70 and experience_alignment > 0.5
                and (n_required is None or n_required >= MIN_SKILLS_FOR_TIER1)
        Tier 3  skill_overlap < 0.40
        Tier 2  everything else

    Confidence guard (a deliberate deviation from the original spec, which
    used overlap and experience only): a job whose description yields fewer
    than MIN_SKILLS_FOR_TIER1 (3) recognised skills cannot be Tier 1, and is
    capped at Tier 2. With one recognised skill, matching it gives 100%
    overlap, so an office-assistant post that only mentions Excel would be a
    "Top priority" for any analyst. This restores the earlier pipeline rule
    "fewer than 3 recognised skills, do not trust coverage". n_required is
    optional so two-argument calls keep the original behaviour.

    The written spec overlaps (overlap 0.30 with experience 0.5 could read as
    Tier 2 or Tier 3). Skills decide Tier 3 first: any job where the resume
    covers less than 40% of the recognised skills is Tier 3, whatever the
    experience. Tier 2 therefore holds 0.40 <= overlap <= 0.70, plus jobs with
    strong skills (> 0.70) whose experience is 0.5 or 0.0. Boundaries are
    exact: 0.40 is Tier 2, 0.70 is Tier 2.
    """
    overlap = _clip01(skill_overlap)
    exp = _clip01(experience_alignment)
    enough_skills = n_required is None or n_required >= MIN_SKILLS_FOR_TIER1
    if overlap > 0.70 and exp > 0.5 and enough_skills:
        return 1
    if overlap < 0.40:
        return 3
    return 2


def score_jobs(resume_text: str, pipeline_jobs: List[dict]) -> List[dict]:
    """Score every job against the resume, with no filtering, drops or cap.

    Args:
        resume_text: Resume text.
        pipeline_jobs: [{"id", "title", "description"}, ...]. Descriptions
            must be non-empty (analyze() raises on blank text).

    Returns:
        One dict per input job, in input order, with keys: id, title,
        skill_overlap, coverage, semantic_score, experience_alignment,
        resume_years, required_years, title_match, hybrid_score, tier,
        tier_label, n_required, matched_skills, missing_skills, missing_count,
        effort_chance.
    """
    if not pipeline_jobs:
        return []

    analyses = analyze(resume_text, pipeline_jobs, chunked=True)
    by_id = {a.job_id: a for a in analyses}

    resume_years = extract_resume_years(resume_text)
    resume_title = extract_resume_title(resume_text)
    titles = [str(job.get("title") or "") for job in pipeline_jobs]
    title_scores = _title_matches(resume_title, titles)

    scored: List[dict] = []
    for job, title_score in zip(pipeline_jobs, title_scores):
        a = by_id[job["id"]]
        overlap = _clip01(a.coverage)
        semantic = _clip01(a.semantic_score)
        required_years = extract_required_years(job["description"])
        exp = experience_alignment(resume_years, required_years)
        score = hybrid_score(overlap, semantic, exp, title_score)
        tier = classify_tier(overlap, exp, a.n_required)
        scored.append({
            "id": job["id"],
            "title": job.get("title", ""),
            "skill_overlap": overlap,
            "coverage": overlap,
            "semantic_score": semantic,
            "experience_alignment": exp,
            "resume_years": resume_years,
            "required_years": required_years,
            "title_match": title_score,
            "hybrid_score": score,
            "tier": tier,
            "tier_label": TIER_LABELS[tier],
            "n_required": a.n_required,
            "matched_skills": list(a.matched_skills),
            "missing_skills": list(a.missing_skills),
            "missing_count": len(a.missing_skills),
            "effort_chance": rank_missing_skills(a.missing_skills),
        })
    return scored


# ---------------------------------------------------------------------------
# Funnel
# ---------------------------------------------------------------------------
def _tfidf_recall(resume_text: str, jobs: List[JobPosting], cutoff: int) -> List[JobPosting]:
    """Keep the `cutoff` jobs whose descriptions are closest to the resume (TF-IDF)."""
    corpus = [job.description_text or "" for job in jobs]
    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        job_vectors = vectorizer.fit_transform(corpus)
        resume_vector = vectorizer.transform([resume_text])
        sims = cosine_similarity(resume_vector, job_vectors)[0]
    except ValueError:
        sims = np.zeros(len(jobs))
    top = np.argsort(sims, kind="stable")[::-1][:cutoff]
    return [jobs[i] for i in top]


def run_funnel(
    resume_text: str,
    jobs: list[JobPosting],
    k: int = 12,
    stage4_cutoff: int = 100,
) -> tuple[list[dict], dict]:
    """Rank jobs for a resume and return the top k, grouped by tier.

    Returns:
        (final_list, stats). Each item in final_list has id, title, company,
        url, source, priority_score (== hybrid_score, rounded to 4 places),
        semantic_score, coverage, matched_skills, missing_skills, hybrid_score,
        tier, tier_label, skill_overlap, experience_alignment, resume_years,
        required_years, title_match, missing_count and effort_chance. The list
        is sorted by tier (1 first), then hybrid score (highest first).
        stats has raw_count, stage4_count, final_count and tier_counts
        ({1: n, 2: n, 3: n} for final_list).
    """
    stats: dict = {
        "raw_count": len(jobs),
        "stage4_count": 0,
        "final_count": 0,
        "tier_counts": {1: 0, 2: 0, 3: 0},
    }
    if not jobs or not resume_text or not resume_text.strip():
        return [], stats

    # 1. TF-IDF recall
    recalled = _tfidf_recall(resume_text, jobs, stage4_cutoff)

    # 2. Early-career filter (and skip blank descriptions, which analyze rejects),
    #    then the English-only and technical-role filters. Not applied in
    #    score_jobs, which the evaluation calls on the unfiltered pool.
    filtered = [
        j for j in recalled
        if (j.description_text or "").strip()
        and is_early_career(j.title, j.description_text)
        and is_probably_english(j.title, j.description_text)
        and is_technical_role(j.title, j.description_text)
    ]
    stats["stage4_count"] = len(filtered)
    if not filtered:
        return [], stats

    # 3 + 5. analyze() and score every job
    pipeline_jobs = [
        {"id": job.id, "title": job.title, "description": job.description_text}
        for job in filtered
    ]
    try:
        scored = score_jobs(resume_text, pipeline_jobs)
    except Exception as e:  # keep the app alive if the model fails
        print(f"Pipeline failed: {e}")
        return [], stats

    job_map = {job.id: job for job in filtered}

    # 4. Hard drop: too few recognised technical skills means no basis to
    #    rank. Generic tools (GENERIC_SKILLS) do not count, so a job whose
    #    only skills are Excel and Git is treated like n_required == 0.
    scored = [
        s for s in scored
        if s["n_required"] > 0
        and specific_skill_count(s["matched_skills"] + s["missing_skills"])
        >= MIN_SPECIFIC_SKILLS
        and s["id"] in job_map
    ]

    # 6. Sort: tier ascending, hybrid score descending (stable for ties).
    scored.sort(key=lambda s: (s["tier"], -s["hybrid_score"]))

    # 7 + 8. Company cap, then top k
    final_list: List[dict] = []
    company_counts: Dict[str, int] = {}
    for s in scored:
        job = job_map[s["id"]]
        company = job.company
        # Case- and space-insensitive, so "Harmattan Ai" and "Harmattan AI "
        # share one cap.
        cap_key = (company or "").strip().casefold()
        if company_counts.get(cap_key, 0) >= COMPANY_CAP:
            continue
        company_counts[cap_key] = company_counts.get(cap_key, 0) + 1

        score = round(s["hybrid_score"], 4)
        final_list.append({
            "id": job.id,
            "title": job.title,
            "company": company,
            "url": job.url,
            "source": job.source,
            "priority_score": score,
            "semantic_score": round(s["semantic_score"], 4),
            "coverage": round(s["coverage"], 4),
            "matched_skills": s["matched_skills"],
            "missing_skills": s["missing_skills"],
            "hybrid_score": score,
            "tier": s["tier"],
            "tier_label": s["tier_label"],
            "skill_overlap": round(s["skill_overlap"], 4),
            "experience_alignment": s["experience_alignment"],
            "resume_years": s["resume_years"],
            "required_years": s["required_years"],
            "title_match": round(s["title_match"], 4),
            "missing_count": s["missing_count"],
            "effort_chance": s["effort_chance"],
        })
        if len(final_list) >= k:
            break

    stats["final_count"] = len(final_list)
    for item in final_list:
        stats["tier_counts"][item["tier"]] += 1
    return final_list, stats
