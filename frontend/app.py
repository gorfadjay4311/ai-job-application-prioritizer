"""Streamlit UI for the AI Job Application Prioritization System.

This version combines two separate signals:
- Semantic similarity (cosine similarity of all-MiniLM-L6-v2 embeddings)
- Required-skill coverage (fraction of job's recognised skills present in resume)

The skill matcher covers ~100 technical skills from data/skill_ontology.json.
Scores are NOT fit percentages or hiring probabilities. Not for hiring decisions.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import streamlit as st

# Import from backend modules
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))
sys.path.insert(0, str(Path(__file__).parent.parent))  # <--- ADDED for jobfeed

from parsers.pdf_parser import PDFParser, parse_pdf
from parsers.docx_parser import DOCXParser, parse_docx
from matching.pipeline import analyze, split_job_blocks, EmptyDocumentError
from matching.similarity import get_sentence_embedding_dimension
from matching.skill_extractor import get_default_extractor

from jobfeed.schema import JobPosting
from jobfeed.funnel import run_funnel


# ---------------------------------------------------------------------------
# Sample data (unchanged)
# ---------------------------------------------------------------------------
SAMPLE_JOBS = [
    {
        "id": "job1",
        "title": "Software Engineer",
        "description": "We are hiring a software engineer with 3+ years of Python and Django experience. Must have strong knowledge of REST APIs, PostgreSQL, and Git workflows. Experience with AWS cloud services is a plus.",
    },
    {
        "id": "job2",
        "title": "Machine Learning Engineer",
        "description": "Looking for an ML engineer with deep expertise in PyTorch, TensorFlow, and scikit-learn. Should have experience building and deploying neural networks for NLP and computer vision tasks.",
    },
    {
        "id": "job3",
        "title": "Data Analyst",
        "description": "Seeking a data analyst with proficiency in SQL, Excel, Tableau, and Python (Pandas, NumPy). Responsibilities include data cleaning, visualization, and dashboard creation for business stakeholders.",
    },
    {
        "id": "job4",
        "title": "Embedded Systems Engineer",
        "description": "Hiring an embedded engineer with experience in C/C++, microcontrollers (ARM, AVR), RTOS, sensor interfacing, and firmware development. Knowledge of PCB design and testing is a plus.",
    },
    {
        "id": "job5",
        "title": "Backend Engineer",
        "description": "Looking for a backend engineer with strong Node.js/Express or Go experience. Must have worked with MongoDB or PostgreSQL, message queues (RabbitMQ/Kafka), and Docker containerization.",
    },
]

SAMPLE_RESUMES = {
    "Software Developer Resume": """
John Doe
Software Developer

Summary:
Experienced Python developer with 4 years working on web applications using Django and Flask. Built REST APIs and microservices deployed on AWS. Comfortable with PostgreSQL, Redis, and Docker.

Skills:
- Languages: Python (3+ years), JavaScript (2 years), SQL
- Web: Django, Flask, FastAPI, React (basic)
- Databases: PostgreSQL, MySQL, MongoDB
- DevOps: Docker, AWS (EC2, S3, Lambda), Git
- Testing: pytest, unit tests, integration tests
""",
    "ML / Data Scientist Resume": """
Jane Smith
Machine Learning Engineer

Summary:
MSc in Data Science with 3 years experience building ML pipelines and deploying models. Specialized in NLP and computer vision using PyTorch and TensorFlow.

Skills:
- ML/DL: PyTorch, TensorFlow, scikit-learn, transformers
- Languages: Python (expert), R (intermediate), SQL
- Data: Pandas, NumPy, Spark, Hadoop
- Tools: MLflow, Docker, Kubernetes, Airflow
- Experience: NLP (BERT, GPT), Computer Vision (CNN, YOLO)
""",
    "Data Analyst Resume": """
Alice Johnson
Data Analyst

Summary:
3 years of experience in business intelligence and data analysis. Proficient in SQL, Excel, and Tableau with strong communication skills.

Skills:
- Data: SQL (expert), Excel (advanced), Python (Pandas, NumPy)
- Visualization: Tableau, Power BI, Matplotlib, Seaborn
- Tools: Git, Jupyter, Google Analytics, Looker
""",
}


def _parse_file(file_bytes: bytes, extension: str) -> str:
    """Parse uploaded file bytes based on extension."""
    if extension == ".pdf":
        return parse_pdf(file_bytes)
    elif extension == ".docx":
        return parse_docx(file_bytes)
    else:
        raise ValueError(f"Unsupported file extension: {extension}")


def _build_csv(results: list) -> bytes:
    """Build CSV bytes from standard analysis results."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "rank", "job_title", "semantic_score", "coverage",
        "n_required", "matched_skills", "missing_skills", "relevance_label",
    ])
    for a in results:
        writer.writerow([
            a.rank, a.title, f"{a.semantic_score:.4f}",
            f"{a.coverage:.4f}" if a.coverage is not None else "",
            a.n_required, "; ".join(a.matched_skills),
            "; ".join(a.missing_skills), "",
        ])
    return output.getvalue().encode("utf-8")


def _build_live_csv(results: list[dict]) -> bytes:
    """Build CSV bytes from live funnel results."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "priority_rank", "job_title", "company", "priority_score",
        "semantic_score", "coverage", "matched_skills", "missing_skills", "url", "source",
    ])
    for i, job in enumerate(results, 1):
        writer.writerow([
            i, job["title"], job["company"], f"{job['priority_score']:.4f}",
            f"{job['semantic_score']:.4f}", f"{job['coverage']:.4f}",
            "; ".join(job["matched_skills"]), "; ".join(job["missing_skills"]),
            job["url"], job["source"],
        ])
    return output.getvalue().encode("utf-8")


def _render_results(results: list, csv_bytes: bytes) -> None:
    """Render the standard results section."""
    st.subheader("🏆 Ranked Results")
    st.caption("Cosine similarity. Compare ranks within this resume; it is not a percentage.")

    for analysis in results:
        score = analysis.semantic_score
        rank = analysis.rank
        title = analysis.title

        st.markdown(f"#{rank} {title}: Semantic score {score:.2f}")

        if analysis.coverage is not None:
            expander_label = f"Required-skill coverage: {analysis.coverage:.0%} ({len(analysis.matched_skills)} of {analysis.n_required} recognised skills)"
        else:
            expander_label = "No recognised skills in this job description, so coverage is not available."

        with st.expander(expander_label):
            if analysis.coverage is not None:
                st.markdown(f"**Required-skill coverage:** {analysis.coverage:.0%} ({len(analysis.matched_skills)} of {analysis.n_required} recognised skills)")
            else:
                st.markdown("No recognised skills in this job description (the matcher covers ~100 technical skills), so coverage is not available.")

            st.markdown(f"**Matched skills:** {', '.join(analysis.matched_skills) if analysis.matched_skills else '(none)'}")
            st.markdown(f"**Missing skills:** {', '.join(analysis.missing_skills) if analysis.missing_skills else '(none)'}")
            st.caption("Coverage is not a fit score.")

    st.divider()
    st.download_button(
        label="📥 Download results (CSV)",
        data=csv_bytes,
        file_name="job_analysis_results.csv",
        mime="text/csv",
        use_container_width=True,
    )


def _render_live_results(results: list[dict], stats: dict) -> None:
    """Render the Live Jobs shortlist."""
    st.subheader("🏆 Live Jobs Shortlist")
    st.caption(f"Scanned {stats['raw_count']} raw jobs. After cheap recall: {stats['stage4_count']}. Shortlisted: {stats['final_count']}.")

    for i, job in enumerate(results, 1):
        title = job["title"]
        company = job["company"]
        score = job["priority_score"]

        st.markdown(f"**#{i} {title}** at **{company}** (Priority Score: {score:.2f})")

        with st.expander(f"Coverage: {job['coverage']:.0%} | Semantic: {job['semantic_score']:.2f}"):
            st.markdown(f"**Source:** {job['source'].capitalize()}")
            st.markdown(f"**Matched skills:** {', '.join(job['matched_skills']) if job['matched_skills'] else '(none)'}")
            st.markdown(f"**Missing skills:** {', '.join(job['missing_skills']) if job['missing_skills'] else '(none)'}")
            st.markdown(f"[Apply Here]({job['url']})")

    st.divider()
    csv_bytes = _build_live_csv(results)
    st.download_button(
        label="📥 Download Live Jobs (CSV)",
        data=csv_bytes,
        file_name="live_jobs_shortlist.csv",
        mime="text/csv",
        use_container_width=True,
    )


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="AI Job Application Prioritizer", page_icon="🎯", layout="wide", initial_sidebar_state="expanded")

    st.title("🎯 AI-Based Job Application Prioritization System")
    st.markdown("### Two signals: Semantic similarity + Required-skill coverage (~100 technical skills). Not a fit score; not for hiring decisions.")

    with st.sidebar:
        st.header("Settings")
        st.markdown("**Model:** `all-MiniLM-L6-v2`")
        st.markdown(f"**Embedding dim:** {get_sentence_embedding_dimension()}")
        st.markdown("**Similarity:** Cosine")
        st.markdown("---")
        st.markdown("⚠️ **Two separate signals.** Semantic score = cosine similarity. Coverage = fraction of job's recognised skills in resume (~100 skills). Neither is a fit percentage or hiring probability.")

    st.subheader("📄 Your Resume")
    resume_source = st.radio("Resume source", options=["Paste text", "Upload file", "Sample resume"], horizontal=True)
    resume_text = ""

    if resume_source == "Paste text":
        resume_text = st.text_area("Paste your resume text here:", height=200, placeholder="Paste resume text...")
    elif resume_source == "Upload file":
        uploaded_file = st.file_uploader("Upload a resume file (PDF/DOCX)", type=["pdf", "docx"])
        if uploaded_file is not None:
            try:
                file_bytes = uploaded_file.read()
                extension = Path(uploaded_file.name).suffix.lower()
                parsed_text = _parse_file(file_bytes, extension)
                if not parsed_text or not parsed_text.strip():
                    st.warning("No text found. This PDF may be scanned or image-only. Please paste the text instead.")
                    resume_text = ""
                else:
                    st.success(f"✅ Extracted text from {uploaded_file.name}")
                    resume_text = parsed_text
            except Exception as e:
                st.error(f"❌ Error reading file: {e}")
                resume_text = ""
    elif resume_source == "Sample resume":
        sample_resume_key = st.selectbox("Sample resumes", options=list(SAMPLE_RESUMES.keys()), index=0)
        resume_text = SAMPLE_RESUMES[sample_resume_key]
        st.info(f"Loaded sample resume: {sample_resume_key}")

    st.divider()

    st.subheader("💼 Job Descriptions to Compare")
    job_source = st.radio(
        "Job source",
        options=["Sample jobs", "Paste my own jobs", "🔴 Live Jobs (Snapshot)"],
        horizontal=True,
    )

    jobs: list[dict] = []

    if job_source == "Sample jobs":
        selected_titles = st.multiselect("Select job descriptions to match against:", options=[j["title"] for j in SAMPLE_JOBS], default=[j["title"] for j in SAMPLE_JOBS])
        job_options = {job["title"]: job for job in SAMPLE_JOBS}
        jobs = [job_options[t] for t in selected_titles]
    elif job_source == "Paste my own jobs":
        st.markdown("**Paste job descriptions below.** Separate jobs with a line containing only `---`.")
        raw_jobs = st.text_area("Job descriptions", height=250, placeholder="Title: Senior Python Engineer\nPython, Django, PostgreSQL, AWS\n---\nTitle: Data Scientist\nPython, PyTorch, SQL, Statistics")
        if raw_jobs.strip():
            jobs = split_job_blocks(raw_jobs)
    elif job_source == "🔴 Live Jobs (Snapshot)":
        st.info("Will load the latest snapshot from `data/live/snapshot_latest.json` and run the funnel.")

    if job_source != "🔴 Live Jobs (Snapshot)" and not jobs:
        st.info("Please select or paste at least one job description.")
        st.stop()

    st.divider()

    run_clicked = st.button("🚀 Run Analysis", type="primary", use_container_width=True)

    if run_clicked:
        if not resume_text or not resume_text.strip():
            st.warning("⚠️ Please provide a resume first.")
            st.stop()

        try:
            if job_source == "🔴 Live Jobs (Snapshot)":
                snapshot_path = Path(__file__).parent.parent / "data" / "live" / "snapshot_latest.json"
                if not snapshot_path.exists():
                    st.error("No snapshot found. Run `python scripts/fetch_snapshot.py` first.")
                    st.stop()

                with st.spinner("Loading snapshot and running funnel (this takes ~15 seconds)..."):
                    with open(snapshot_path, "r", encoding="utf-8") as f:
                        raw_data = json.load(f)

                    job_postings = [JobPosting(**item) for item in raw_data]
                    results, stats = run_funnel(resume_text, job_postings, k=12)

                    st.session_state["results"] = {
                        "type": "live",
                        "data": results,
                        "stats": stats
                    }
            else:
                with st.spinner("Analyzing jobs..."):
                    results = analyze(resume_text, jobs)
                    csv_bytes = _build_csv(results)
                    st.session_state["results"] = {
                        "type": "standard",
                        "analyses": results,
                        "csv": csv_bytes,
                    }

        except EmptyDocumentError as e:
            st.warning(str(e))
            st.session_state.pop("results", None)
        except Exception as e:
            st.error(f"Something went wrong while matching: {e}")
            st.session_state.pop("results", None)

    if "results" in st.session_state:
        if st.session_state["results"].get("type") == "live":
            _render_live_results(st.session_state["results"]["data"], st.session_state["results"]["stats"])
        else:
            _render_results(st.session_state["results"]["analyses"], st.session_state["results"]["csv"])

    with st.expander("📋 View Sample Job Descriptions"):
        for job in SAMPLE_JOBS:
            with st.expander(f"📌 {job['title']}"):
                st.text(job["description"])

    with st.expander("📄 View Sample Resumes"):
        for name in SAMPLE_RESUMES.keys():
            with st.expander(f"📄 {name}"):
                st.text(SAMPLE_RESUMES[name][:500] + "...")

    st.divider()
    st.caption("AI-Based Job Application Prioritization System. Two signals: semantic similarity + required-skill coverage (~100 technical skills). Not for hiring decisions.")


if __name__ == "__main__":
    main()