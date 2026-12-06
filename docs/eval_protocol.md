# Evaluation Protocol (Committed before running Eval-v2)

## 6.1 Eval-v2 dataset
- Minimum: 8 resumes x 10 JDs. Target: 10-12 resumes x 12 JDs.
- Resumes: consenting friends, anonymized. JDs: real in-scope postings.
- Labels: Two humans independently label 0-3.

## 6.2 Labelling rubric
3: Top priority (meets nearly all core requirements)
2: Worth applying (right field, meets about half)
1: Low priority (same domain, few requirements met)
0: Skip (different field or core requirements not met)

## 6.3 Conditions evaluated
random, TF-IDF, semantic truncated, semantic chunked, coverage (extracted), rank-average fusion.

## 6.4 Statistics
Unit of resampling = resume. 5,000 resume-level bootstrap resamples. Report point estimate, 95% CI, n.

## 6.5 Decision rules
- If fusion NDCG@3 >= best single - 0.02, ship fusion. Else ship semantic ranking + secondary coverage.
- If Semantic <= TF-IDF, state so. Position as explainable skill-gap tool.
- If Kappa < 0.60, revise rubric and relabel.
