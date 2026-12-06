"""TF-IDF baseline for job matching comparison."""

from __future__ import annotations

from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def rank_jobs_tfidf(resume_text: str, job_descriptions: List[str]) -> List[float]:
    """Rank jobs using TF-IDF cosine similarity.

    Fits the vectorizer ONLY on the job descriptions, transforms the resume,
    and computes cosine similarity between resume and each job.

    Args:
        resume_text: The resume text to compare.
        job_descriptions: List of job description texts.

    Returns:
        List of cosine similarity scores (one per job description).
    """
    if not job_descriptions:
        return []

    # Initialize vectorizer with specified parameters
    vectorizer = TfidfVectorizer(
        sublinear_tf=True,
        stop_words="english",
        ngram_range=(1, 2),
    )

    # Fit ONLY on job descriptions
    job_vectors = vectorizer.fit_transform(job_descriptions)

    # Transform resume using the fitted vectorizer
    resume_vector = vectorizer.transform([resume_text])

    # Compute cosine similarity between resume and each job
    similarities = cosine_similarity(resume_vector, job_vectors)

    # Return as list of floats
    return similarities[0].tolist()


if __name__ == "__main__":
    # Mock data to demonstrate the baseline
    resume = "Python developer with machine learning experience. Skills: Python, SQL, Docker, AWS, PyTorch."

    job_descriptions = [
        "We are hiring a Python developer with Django and PostgreSQL experience. Must know REST APIs and AWS.",
        "Looking for an ML engineer with PyTorch, TensorFlow, and scikit-learn expertise. NLP experience preferred.",
        "Seeking a data analyst with SQL, Excel, Tableau, and Python Pandas skills.",
        "Hiring an embedded engineer with C++, RTOS, and microcontroller experience.",
        "Backend engineer needed with Node.js, MongoDB, Docker, and Kubernetes experience.",
    ]

    scores = rank_jobs_tfidf(resume, job_descriptions)

    # Print mock results table
    print("TF-IDF Baseline Results")
    print("=" * 80)
    print(f"{'Rank':<5} {'Score':<8} {'Job Description'}")
    print("-" * 80)

    # Rank by score descending
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    for rank, (idx, score) in enumerate(ranked, start=1):
        title = job_descriptions[idx][:60] + "..." if len(job_descriptions[idx]) > 60 else job_descriptions[idx]
        print(f"{rank:<5} {score:.4f}   {title}")