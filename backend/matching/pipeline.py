"""Analysis pipeline for the AI Job Application Prioritization System.

Combines semantic similarity and skill matching to produce a ranked list of
JobAnalysis objects for a resume against multiple job descriptions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .embeddings import embed_text, embed_long_text
from .similarity import compute_cosine_similarity
from .skill_extractor import get_default_extractor
from .skill_matcher import match_skills


class EmptyDocumentError(ValueError):
    """Raised when a required document (resume or job description) is blank."""
    pass


@dataclass(frozen=True)
class JobAnalysis:
    """Result of analyzing a resume against a single job description.

    Attributes:
        rank: Integer rank (1 = highest semantic score).
        job_id: Unique identifier for the job.
        title: Job title.
        semantic_score: Cosine similarity between resume and job embeddings.
        matched_skills: Job skills also found in the resume (job order).
        missing_skills: Job skills not found in the resume (job order).
        coverage: Required skill coverage (matched / required), or None if
            the job has no recognized skills.
        n_required: Number of skills recognized in the job description.
    """

    rank: int
    job_id: str
    title: str
    semantic_score: float
    matched_skills: List[str]
    missing_skills: List[str]
    coverage: float | None
    n_required: int


def analyze(
    resume_text: str,
    jobs: List[dict],
    *,
    chunked: bool = True,
) -> List[JobAnalysis]:
    """Analyze a resume against multiple job descriptions.

    Args:
        resume_text: The resume text to analyze.
        jobs: List of job dictionaries with keys "id", "title", "description".
        chunked: If True, use embed_long_text (handles long texts). If False,
            use embed_text (truncates at 256 word-pieces).

    Returns:
        List of JobAnalysis objects sorted by semantic_score descending
        (stable sort preserves original order for ties). Rank is 1-based.

    Raises:
        EmptyDocumentError: If resume_text is blank, or any job description
            is blank (message includes the job's title).
    """
    # Validate resume
    if not resume_text or not resume_text.strip():
        raise EmptyDocumentError("Resume text is empty.")

    # Validate job descriptions
    for job in jobs:
        desc = job.get("description", "")
        if not desc or not desc.strip():
            title = job.get("title", "Unknown")
            raise EmptyDocumentError(f"Job description for '{title}' is empty.")

    # Choose embedding function
    embed_fn = embed_long_text if chunked else embed_text

    # Embed resume once
    resume_vec = embed_fn(resume_text)

    # Embed each job and compute semantic scores
    results: List[tuple[float, int, dict, List[float]]] = []
    for idx, job in enumerate(jobs):
        job_vec = embed_fn(job["description"])
        semantic_score = compute_cosine_similarity(resume_vec, job_vec)
        results.append((semantic_score, idx, job, job_vec))

    # Sort by semantic_score descending (stable: preserves original order for ties)
    results.sort(key=lambda x: x[0], reverse=True)

    # Extract skills from resume
    extractor = get_default_extractor()
    resume_skills = extractor.extract(resume_text)

    # Build JobAnalysis for each job
    analyses: List[JobAnalysis] = []
    for rank, (semantic_score, idx, job, job_vec) in enumerate(results, start=1):
        # Extract skills from job description
        job_skills = extractor.extract(job["description"])

        # Match skills
        match_result = match_skills(resume_skills, job_skills)

        analyses.append(
            JobAnalysis(
                rank=rank,
                job_id=job["id"],
                title=job["title"],
                semantic_score=semantic_score,
                matched_skills=match_result.matched_skills,
                missing_skills=match_result.missing_skills,
                coverage=match_result.required_skill_coverage,
                n_required=match_result.num_required,
            )
        )

    return analyses


def split_job_blocks(raw: str) -> List[dict]:
    """Split a raw text block into job dictionaries.

    Split on lines that are exactly "---" (after strip). Skip blank blocks.
    For each block:
      - id = "custom{i}" (i from 1)
      - title = first non-empty line, with a leading "Title:" (case-insensitive)
        removed, cut to 60 chars
      - description = block stripped

    Args:
        raw: Raw text containing multiple job blocks separated by "---" lines.

    Returns:
        List of job dictionaries with keys "id", "title", "description".
    """
    blocks = raw.strip().split("\n")
    jobs: List[dict] = []
    current_block: List[str] = []
    block_num = 0

    for line in blocks:
        stripped = line.strip()
        if stripped == "---":
            # Process current block
            if current_block:
                block_text = "\n".join(current_block).strip()
                if block_text:
                    block_num += 1
                    jobs.append(_parse_block(block_text, block_num))
            current_block = []
        else:
            current_block.append(line)

    # Process last block
    if current_block:
        block_text = "\n".join(current_block).strip()
        if block_text:
            block_num += 1
            jobs.append(_parse_block(block_text, block_num))

    return jobs


def _parse_block(block_text: str, block_num: int) -> dict:
    """Parse a single job block into a job dictionary."""
    lines = block_text.split("\n")
    # Find first non-empty line
    title = ""
    for line in lines:
        stripped = line.strip()
        if stripped:
            title = stripped
            break

    # Remove leading "Title:" (case-insensitive)
    if title.lower().startswith("title:"):
        title = title[6:].lstrip()

    # Cut to 60 chars
    if len(title) > 60:
        title = title[:60]

    return {
        "id": f"custom{block_num}",
        "title": title,
        "description": block_text,
    }
