import json
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import ndcg_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Add root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from jobfeed.schema import JobPosting
from backend.matching.pipeline import analyze
from experiments.generate_pool import SAMPLE_RESUMES

def _percentile_rank(scores):
    if len(scores) == 0:
        return []
    order = np.argsort(np.argsort(scores))
    return (order / (len(scores) - 1)).tolist() if len(scores) > 1 else [1.0]

def calculate_p12(y_true, y_pred, k=12):
    """Calculate Precision@k (relevance >= 2)"""
    sorted_indices = np.argsort(y_pred)[::-1]
    top_k_labels = y_true[sorted_indices][:k]
    return np.sum(top_k_labels >= 2) / k

def main():
    pool_path = Path("data/pool_to_label.csv")
    labels_path = Path("data/labels.csv")
    snapshot_path = Path("data/live/snapshot_latest.json")

    if not pool_path.exists() or not labels_path.exists() or not snapshot_path.exists():
        print("Error: Missing one of data/pool_to_label.csv, data/labels.csv, or data/live/snapshot_latest.json")
        return

    # 1. Load Data
    pool_df = pd.read_csv(pool_path)
    labels_df = pd.read_csv(labels_path)
    
    # Attach labels by row index (since ChatGPT preserved the CSV order)
    pool_df["label"] = labels_df["label"].values
    merged = pool_df.dropna(subset=["label"]).copy()

    with open(snapshot_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    all_jobs_dict = {j["id"]: j for j in raw_data}

    results = []

    # 2. Evaluate per resume
    for resume_name, resume_text in SAMPLE_RESUMES.items():
        resume_pool = merged[merged["resume_name"] == resume_name]
        if resume_pool.empty:
            continue

        y_true = resume_pool["label"].values
        job_ids = resume_pool["job_id"].values
        descriptions = resume_pool["description"].values

        # --- SYSTEM 1: Pure TF-IDF Baseline ---
        vectorizer = TfidfVectorizer(stop_words="english")
        job_vecs = vectorizer.fit_transform(descriptions)
        res_vec = vectorizer.transform([resume_text])
        y_tfidf = cosine_similarity(res_vec, job_vecs)[0]

        ndcg_tfidf = ndcg_score([y_true], [y_tfidf], k=10)
        p12_tfidf = calculate_p12(y_true, y_tfidf, k=12)

        # --- SYSTEM 2 & 3: Semantic and Fusion (On the 30 pooled jobs only) ---
        # Convert the 30 pooled jobs to the format pipeline.analyze expects
        pipeline_jobs = []
        for jid in job_ids:
            if jid in all_jobs_dict:
                job_data = all_jobs_dict[jid]
                pipeline_jobs.append({
                    "id": job_data["id"],
                    "title": job_data["title"],
                    "description": job_data["description_text"]
                })
        
        # Run the pipeline to get semantic scores and coverage
        analyses = analyze(resume_text, pipeline_jobs, chunked=True)
        
        # Map the results back to the original order
        analysis_dict = {a.job_id: a for a in analyses}
        
        y_sem = []
        y_cov = []
        for jid in job_ids:
            a = analysis_dict.get(jid)
            if a:
                y_sem.append(a.semantic_score)
                y_cov.append(a.coverage if a.coverage is not None else 0.0)
            else:
                y_sem.append(0.0)
                y_cov.append(0.0)

        y_sem = np.array(y_sem)
        y_cov = np.array(y_cov)

        # Calculate Fusion (Percentile Rank)
        sem_ranks = _percentile_rank(y_sem)
        cov_ranks = _percentile_rank(y_cov)
        y_fusion = np.array([(s + c)/2.0 if c > 0 else s for s, c in zip(sem_ranks, cov_ranks)])

        ndcg_sem = ndcg_score([y_true], [y_sem], k=10)
        p12_sem = calculate_p12(y_true, y_sem, k=12)

        ndcg_fusion = ndcg_score([y_true], [y_fusion], k=10)
        p12_fusion = calculate_p12(y_true, y_fusion, k=12)

        results.append({
            "Resume": resume_name.replace(" Resume", ""),
            "N@10 (TF-IDF)": round(ndcg_tfidf, 3),
            "N@10 (Sem)": round(ndcg_sem, 3),
            "N@10 (Fusion)": round(ndcg_fusion, 3),
            "P@12 (TF-IDF)": round(p12_tfidf, 3),
            "P@12 (Sem)": round(p12_sem, 3),
            "P@12 (Fusion)": round(p12_fusion, 3),
        })

    # 3. Format Results
    df_results = pd.DataFrame(results)
    
    print("\n" + "="*80)
    print(" POOLED EVALUATION RESULTS (LLM-Assisted Labels, n=150 pairs)")
    print("="*80)
    print(df_results.to_string(index=False))
    
    print("\n" + "="*80)
    print(" MACRO AVERAGES (What goes on your slide)")
    print("="*80)
    means = df_results.drop("Resume", axis=1).mean().round(3)
    print(means.to_string())

    # Save for reproducibility
    Path("results").mkdir(exist_ok=True)
    df_results.to_csv("results/pooled_eval_results.csv", index=False)
    print("\nSaved to results/pooled_eval_results.csv")

if __name__ == "__main__":
    main()