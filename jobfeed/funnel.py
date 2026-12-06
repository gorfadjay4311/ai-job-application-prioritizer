import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from jobfeed.schema import JobPosting
from backend.matching.pipeline import analyze  # Use your existing pipeline

def _percentile_rank(scores: list[float]) -> list[float]:
    if not scores:
        return []
    order = np.argsort(np.argsort(scores))
    return (order / (len(scores) - 1)).tolist() if len(scores) > 1 else [1.0]

def run_funnel(resume_text: str, jobs: list[JobPosting], k: int = 12, stage4_cutoff: int = 100) -> tuple[list[dict], dict]:
    stats = {"raw_count": len(jobs), "stage4_count": 0, "final_count": 0}
    if not jobs:
        return [], stats

    # Stage 4: TF-IDF (Cheap Recall)
    corpus = [job.description_text for job in jobs]
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        job_vectors = vectorizer.fit_transform(corpus)
        resume_vector = vectorizer.transform([resume_text])
        tfidf_sims = cosine_similarity(resume_vector, job_vectors)[0]
    except ValueError:
        tfidf_sims = [0.0] * len(jobs)

    # Sort by TF-IDF and take top stage4_cutoff
    top_indices = np.argsort(tfidf_sims)[::-1][:stage4_cutoff]
    filtered_jobs = [jobs[i] for i in top_indices]
    stats["stage4_count"] = len(filtered_jobs)

    # Stage 5: Expensive Precision (Use your existing pipeline)
    # Convert JobPostings to the dicts pipeline.py expects
    pipeline_jobs = [
        {"id": job.id, "title": job.title, "description": job.description_text} 
        for job in filtered_jobs
    ]
    
    # Run the pipeline
    try:
        analyses = analyze(resume_text, pipeline_jobs, chunked=True)
    except Exception as e:
        print(f"Pipeline failed: {e}")
        return [], stats

    # Create a mapping from job_id back to the original JobPosting for company cap
    job_map = {job.id: job for job in filtered_jobs}

    # Build results
    results = []
    for a in analyses:
        original_job = job_map.get(a.job_id)
        if not original_job:
            continue
            
        # Fusion: Percentile Ranks (we do this in a second)
        results.append({
            "job": original_job,
            "semantic": a.semantic_score,
            "coverage": a.coverage if a.coverage is not None else 0.0,
            "matched": a.matched_skills,
            "missing": a.missing_skills
        })

    # Fusion
    sems = [r["semantic"] for r in results]
    covs = [r["coverage"] for r in results]
    sem_ranks = _percentile_rank(sems)
    cov_ranks = _percentile_rank(covs)

    for i, r in enumerate(results):
        if r["coverage"] == 0.0:
            r["priority"] = sem_ranks[i]  # Fallback if no coverage
        else:
            r["priority"] = (sem_ranks[i] + cov_ranks[i]) / 2.0

    # Sort by priority
    results.sort(key=lambda x: x["priority"], reverse=True)

    # Stage 6: Company Cap
    final_list = []
    company_counts = {}
    for r in results:
        company = r["job"].company
        if company_counts.get(company, 0) >= 2:
            continue
        company_counts[company] = company_counts.get(company, 0) + 1
        
        final_list.append({
            "id": r["job"].id,
            "title": r["job"].title,
            "company": company,
            "url": r["job"].url,
            "source": r["job"].source,
            "priority_score": round(r["priority"], 4),
            "semantic_score": round(r["semantic"], 4),
            "coverage": round(r["coverage"], 4),
            "matched_skills": r["matched"],
            "missing_skills": r["missing"]
        })
        if len(final_list) >= k:
            break

    stats["final_count"] = len(final_list)
    return final_list, stats