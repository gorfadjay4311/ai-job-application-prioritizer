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
from jobfeed.funnel import WEIGHTS, score_jobs

# Hybrid+Tier must reproduce the app's order: tier ascending, then hybrid
# score descending. hybrid_score is in [0, 1], so (4 - tier) + hybrid puts
# every Tier 1 job (3.x) above every Tier 2 job (2.x) above Tier 3 (1.x).
NDCG_WARN_THRESHOLD = 0.70

# Weight-sensitivity rows (skill, semantic, experience, title). REPORT ONLY.
# These are scored on the same 150 labels they would be tuned on, so picking
# the best row here would be overfitting. jobfeed.funnel.WEIGHTS is unchanged.
SENSITIVITY_WEIGHTS = [
    ("current 0.40/0.30/0.20/0.10", (0.40, 0.30, 0.20, 0.10)),
    ("skill-heavy 0.50/0.30/0.10/0.10", (0.50, 0.30, 0.10, 0.10)),
    ("semantic-heavy 0.30/0.50/0.10/0.10", (0.30, 0.50, 0.10, 0.10)),
    ("no title 0.40/0.40/0.20/0.00", (0.40, 0.40, 0.20, 0.00)),
    ("more exp 0.40/0.30/0.30/0.00", (0.40, 0.30, 0.30, 0.00)),
    ("skill+sem only 0.50/0.50/0.00/0.00", (0.50, 0.50, 0.00, 0.00)),
]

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

def tier_sort_score(tier, hybrid):
    """Single sortable score equal to sorting by (tier asc, hybrid desc).

    hybrid must be in [0, 1]. (4 - tier) maps Tier 1/2/3 to 3/2/1, and the
    hybrid score breaks ties inside a tier.
    """
    return (4 - int(tier)) + float(hybrid)

def weighted_score(components, weights):
    """Weighted sum of (skill_overlap, semantic, experience, title) components."""
    return float(np.dot(np.asarray(components, dtype=float), np.asarray(weights, dtype=float)))

def tier_crosstab(tiers, labels):
    """Count table of tier (rows 1-3) vs label (columns 0-3), with row totals and mean label."""
    df = pd.DataFrame({"tier": np.asarray(tiers, dtype=int), "label": np.asarray(labels, dtype=int)})
    table = pd.crosstab(df["tier"], df["label"]).reindex(index=[1, 2, 3], columns=[0, 1, 2, 3], fill_value=0)
    table.columns = [f"label {c}" for c in table.columns]
    table["n"] = table.sum(axis=1)
    means = df.groupby("tier")["label"].mean().reindex([1, 2, 3])
    table["mean label"] = means.round(3)
    table.index = [f"Tier {t}" for t in table.index]
    return table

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
    pair_rows = []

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

        # --- SYSTEM 4 & 5: Hybrid and Hybrid+Tier (jobfeed.funnel.score_jobs) ---
        # score_jobs applies no filters, drops or company cap, so all 30
        # pooled jobs are scored. A job missing from the snapshot gets 0 / Tier 3.
        scored = {s["id"]: s for s in score_jobs(resume_text, pipeline_jobs)}
        y_hyb, y_tier, comps = [], [], []
        for jid in job_ids:
            sj = scored.get(jid)
            if sj:
                y_hyb.append(sj["hybrid_score"])
                y_tier.append(sj["tier"])
                comps.append((sj["skill_overlap"], sj["semantic_score"],
                              sj["experience_alignment"], sj["title_match"]))
            else:
                y_hyb.append(0.0)
                y_tier.append(3)
                comps.append((0.0, 0.0, 0.0, 0.0))
        y_hyb = np.array(y_hyb)
        y_tier = np.array(y_tier)
        y_hyb_tier = np.array([tier_sort_score(t, h) for t, h in zip(y_tier, y_hyb)])

        ndcg_hyb = ndcg_score([y_true], [y_hyb], k=10)
        p12_hyb = calculate_p12(y_true, y_hyb, k=12)
        ndcg_hyb_tier = ndcg_score([y_true], [y_hyb_tier], k=10)
        p12_hyb_tier = calculate_p12(y_true, y_hyb_tier, k=12)

        persona = resume_name.replace(" Resume", "")
        for jid, lab, tier, comp in zip(job_ids, y_true, y_tier, comps):
            pair_rows.append({"Resume": persona, "job_id": jid, "label": int(lab),
                              "tier": int(tier), "components": comp})

        results.append({
            "Resume": resume_name.replace(" Resume", ""),
            "N@10 (TF-IDF)": round(ndcg_tfidf, 3),
            "N@10 (Sem)": round(ndcg_sem, 3),
            "N@10 (Fusion)": round(ndcg_fusion, 3),
            "N@10 (Hybrid)": round(ndcg_hyb, 3),
            "N@10 (Hybrid+Tier)": round(ndcg_hyb_tier, 3),
            "P@12 (TF-IDF)": round(p12_tfidf, 3),
            "P@12 (Sem)": round(p12_sem, 3),
            "P@12 (Fusion)": round(p12_fusion, 3),
            "P@12 (Hybrid)": round(p12_hyb, 3),
            "P@12 (Hybrid+Tier)": round(p12_hyb_tier, 3),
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

    if means["N@10 (Hybrid+Tier)"] < NDCG_WARN_THRESHOLD:
        print(f"\nWARNING: NDCG@10 below {NDCG_WARN_THRESHOLD:.2f} for Hybrid+Tier "
              f"({means['N@10 (Hybrid+Tier)']:.3f}).")
        print("Suggestion: check the tier rule first (it overrides the score), then the "
              "experience and title terms; compare against the Semantic column.")
    else:
        print(f"\nNDCG@10 check: Hybrid+Tier {means['N@10 (Hybrid+Tier)']:.3f} "
              f">= {NDCG_WARN_THRESHOLD:.2f}, no warning.")

    # 4. Tier validity over the 150 pooled pairs
    pairs = pd.DataFrame(pair_rows)
    print("\n" + "="*80)
    print(" TIER DISTRIBUTION (all pooled pairs, no filters)")
    print("="*80)
    dist = pd.crosstab(pairs["Resume"], pairs["tier"]).reindex(columns=[1, 2, 3], fill_value=0)
    dist = dist.reindex([r.replace(" Resume", "") for r in SAMPLE_RESUMES if r.replace(" Resume", "") in dist.index])
    dist.columns = [f"Tier {c}" for c in dist.columns]
    dist.loc["All"] = dist.sum()
    print(dist.to_string())

    print("\n" + "="*80)
    print(" TIER vs LABEL (validity check: mean label should fall from Tier 1 to Tier 3)")
    print("="*80)
    xtab = tier_crosstab(pairs["tier"], pairs["label"])
    print(xtab.to_string())
    m = xtab["mean label"]
    monotone = bool((m.dropna().diff().dropna() <= 0).all())
    print(f"\nMean label falls Tier 1 -> Tier 3: {'YES' if monotone else 'NO'}")
    gems = pairs[(pairs["label"] == 3) & (pairs["tier"] == 3)]
    n_label3 = int((pairs["label"] == 3).sum())
    print(f"Missed gems (label 3 placed in Tier 3): {len(gems)} of {n_label3} label-3 pairs")
    for _, g in gems.iterrows():
        print(f"  - {g['Resume']}: {g['job_id']}")

    # 5. Weight sensitivity (diagnostic only)
    print("\n" + "="*80)
    print(" WEIGHT SENSITIVITY (DIAGNOSTIC ONLY, NOT A NEW CONFIGURATION)")
    print("="*80)
    print("Weights tuned on the same 150 labels used for evaluation would be overfit.")
    print(f"funnel.WEIGHTS in use: {WEIGHTS}")
    sens_rows = []
    for name, w in SENSITIVITY_WEIGHTS:
        n_h, n_t, p_h, p_t = [], [], [], []
        for persona, grp in pairs.groupby("Resume", sort=False):
            yt = grp["label"].values
            sc = np.array([weighted_score(c, w) for c in grp["components"]])
            st = np.array([tier_sort_score(t, h) for t, h in zip(grp["tier"], sc)])
            n_h.append(ndcg_score([yt], [sc], k=10))
            n_t.append(ndcg_score([yt], [st], k=10))
            p_h.append(calculate_p12(yt, sc, k=12))
            p_t.append(calculate_p12(yt, st, k=12))
        sens_rows.append({"weights (skill/sem/exp/title)": name,
                          "N@10 Hybrid": round(np.mean(n_h), 3),
                          "N@10 Hybrid+Tier": round(np.mean(n_t), 3),
                          "P@12 Hybrid": round(np.mean(p_h), 3),
                          "P@12 Hybrid+Tier": round(np.mean(p_t), 3)})
    print(pd.DataFrame(sens_rows).to_string(index=False))

    # Save for reproducibility
    Path("results").mkdir(exist_ok=True)
    df_results.to_csv("results/pooled_eval_results.csv", index=False)
    print("\nSaved to results/pooled_eval_results.csv")
    tier_out = pairs.groupby(["Resume", "tier"]).agg(
        n=("label", "size"), mean_label=("label", "mean"),
        n_label3=("label", lambda x: int((x == 3).sum()))).reset_index()
    tier_out["mean_label"] = tier_out["mean_label"].round(3)
    tier_out.to_csv("results/tier_distribution.csv", index=False)
    print("Saved to results/tier_distribution.csv")

if __name__ == "__main__":
    main()