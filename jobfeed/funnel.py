import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from jobfeed.schema import JobPosting
from jobfeed.filters import is_early_career
from backend.matching.pipeline import analyze

def _percentile_rank(scores: list[float]) -> list[float]:
    if len(scores) == 0:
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
    
    # --- APPLY EARLY CAREER FILTER ---
    filtered_jobs = [j for j in filtered_jobs if is_early_career(j.title, j.description_text)]
    stats["stage4_count"] = len(filtered_jobs)

    # Stage 5: Expensive Precision
    pipeline_jobs = [
        {"id": job.id, "title": job.title, "description": job.description_text} 
        for job in filtered_jobs
    ]
    
    try:
        analyses = analyze(resume_text, pipeline_jobs, chunked=True)
    except Exception as e:
        print(f"Pipeline failed: {e}")
        return [], stats

    job_map = {job.id: job for job in filtered_jobs}

    results = []
    for a in analyses:
        original_job = job_map.get(a.job_id)
        if not original_job:
            continue
            
        # --- HARD DROP: If no technical skills are found, skip this job entirely! ---
        if a.n_required == 0:
            continue
            
        results.append({
            "job": original_job,
            "semantic": a.semantic_score,
            "coverage": a.coverage if a.coverage is not None else 0.0,
            "n_required": a.n_required, 
            "matched": a.matched_skills,
            "missing": a.missing_skills
        })

    # Fusion (Percentile Ranks) - Only calculated on valid technical jobs now
    sems = [r["semantic"] for r in results]
    covs = [r["coverage"] for r in results]
    sem_ranks = _percentile_rank(sems)
    cov_ranks = _percentile_rank(covs)

    for i, r in enumerate(results):
        # BOTTLENECK FIX: If job has < 3 recognized skills, ignore coverage!
        if r["n_required"] < 3 or r["coverage"] == 0.0:
            r["priority"] = sem_ranks[i]  # Use semantic alone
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