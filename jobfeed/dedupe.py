"""Deduplication utilities for job feed."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import List

from jobfeed.schema import JobPosting
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _normalize_text(text: str) -> str:
    """Normalize text for comparison: lowercase, strip punctuation, collapse whitespace."""
    if not text:
        return ""
    # Lowercase
    text = text.lower()
    # Strip punctuation (keep alphanumeric and spaces)
    text = re.sub(r"[^\w\s]", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _make_exact_key(job: JobPosting) -> str:
    """Create exact deduplication key from company, title, and location."""
    company_norm = _normalize_text(job.company)
    title_norm = _normalize_text(job.title)
    location_norm = _normalize_text(job.location_text)
    return f"{company_norm}|{title_norm}|{location_norm}"


def _merge_attribution(existing: str, new: str) -> str:
    """Merge two attribution texts, avoiding duplicates."""
    if not existing:
        return new
    if not new:
        return existing
    
    # Split by comma and normalize
    existing_sources = [s.strip() for s in existing.split(",")]
    new_sources = [s.strip() for s in new.split(",")]
    
    # Combine unique
    all_sources = []
    seen = set()
    for s in existing_sources + new_sources:
        # Extract source name (first word before space or dash)
        source_name = s.split()[0].lower() if s else ""
        if source_name and source_name not in seen:
            seen.add(source_name)
            all_sources.append(s)
    
    return ", ".join(all_sources)


def deduplicate_jobs(jobs: List[JobPosting]) -> List[JobPosting]:
    """Deduplicate job postings in two passes.

    Pass 1 (Exact): Normalize company, title, and location. If two jobs have the
    same normalized string, keep the one with the longer description_text and
    merge their sources into attribution_text.

    Pass 2 (Near-duplicate): For remaining jobs, use TF-IDF on description_text.
    If cosine similarity > 0.90, consider them duplicates. Keep the longest
    description.

    Args:
        jobs: List of JobPosting objects.

    Returns:
        Deduplicated list of JobPosting objects.
    """
    if not jobs:
        return []

    # ============================================================
    # Pass 1: Exact deduplication
    # ============================================================
    exact_groups: dict[str, list[JobPosting]] = {}
    for job in jobs:
        key = _make_exact_key(job)
        if key not in exact_groups:
            exact_groups[key] = []
        exact_groups[key].append(job)

    pass1_results: List[JobPosting] = []
    for group in exact_groups.values():
        if len(group) == 1:
            pass1_results.append(group[0])
        else:
            # Keep the one with the longest description
            best = max(group, key=lambda j: len(j.description_text or ""))
            # Merge sources from all jobs in the group
            merged_attribution = ""
            for j in group:
                merged_attribution = _merge_attribution(merged_attribution, j.attribution_text)
            
            # Create new job with merged attribution
            merged_job = replace(best, attribution_text=merged_attribution)
            pass1_results.append(merged_job)

    # ============================================================
    # Pass 2: Near-duplicate detection using TF-IDF
    # ============================================================
    if len(pass1_results) <= 1:
        return pass1_results

    # Prepare descriptions for TF-IDF
    descriptions = [job.description_text or "" for job in pass1_results]
    
    # Filter out empty descriptions for vectorization
    valid_indices = [i for i, desc in enumerate(descriptions) if desc.strip()]
    if len(valid_indices) <= 1:
        return pass1_results

    valid_descriptions = [descriptions[i] for i in valid_indices]
    
    # Vectorize
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf_matrix = vectorizer.fit_transform(valid_descriptions)
    except ValueError:
        # Empty vocabulary or other issue
        return pass1_results

    # Compute pairwise cosine similarity
    sim_matrix = cosine_similarity(tfidf_matrix)
    
    # Find near-duplicate groups
    n = len(valid_indices)
    visited = [False] * n
    final_results: List[JobPosting] = []
    
    # Add jobs with empty descriptions (they can't be near-duplicate matched)
    for i, job in enumerate(pass1_results):
        if i not in valid_indices:
            final_results.append(job)

    for i in range(n):
        if visited[i]:
            continue
        
        # Find all jobs similar to this one
        group = [valid_indices[i]]
        visited[i] = True
        
        for j in range(i + 1, n):
            if not visited[j] and sim_matrix[i, j] > 0.90:
                group.append(valid_indices[j])
                visited[j] = True
        
        if len(group) == 1:
            final_results.append(pass1_results[group[0]])
        else:
            # Keep the one with the longest description
            best_idx = max(group, key=lambda idx: len(pass1_results[idx].description_text or ""))
            best_job = pass1_results[best_idx]
            
            # Merge attributions
            merged_attribution = ""
            for idx in group:
                merged_attribution = _merge_attribution(
                    merged_attribution, pass1_results[idx].attribution_text
                )
            
            merged_job = replace(best_job, attribution_text=merged_attribution)
            final_results.append(merged_job)

    return final_results