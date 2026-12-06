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
import sys
from pathlib import Path

import streamlit as st

# Import from backend modules
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from parsers.pdf_parser import PDFParser, parse_pdf
from parsers.docx_parser import DOCXParser, parse_docx
from matching.pipeline import analyze, split_job_blocks, EmptyDocumentError
from matching.similarity import get_sentence_embedding_dimension
from matching.skill_extractor import get_default_extractor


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

Experience:
- Backend Developer at Tech Corp (2 years)
  - Built REST APIs handling 10k+ requests/day
  - Implemented CI/CD pipelines using GitHub Actions
  - Optimized database queries reducing latency by 40%

- Junior Developer at StartupX (2 years)
  - Developed internal tools using Django and React
  - Maintained PostgreSQL database with automated backups
""",
    "ML / Data Scientist Resume": """
Jane Smith
Machine Learning Engineer

Summary:
MSc in Data Science with 3 years experience building ML pipelines and deploying models. Specialized in NLP and computer vision using PyTorch and TensorFlow. Published 2 papers at NeurIPS.

Skills:
- ML/DL: PyTorch, TensorFlow, scikit-learn, transformers
- Languages: Python (expert), R (intermediate), SQL
- Data: Pandas, NumPy, Spark, Hadoop
- Tools: MLflow, Docker, Kubernetes, Airflow
- Experience: NLP (BERT, GPT), Computer Vision (CNN, YOLO)

Experience:
- ML Engineer at AI Corp (2 years)
  - Built BERT-based text classification achieving 95% accuracy
  - Deployed models on AWS SageMaker with auto-scaling
  - Collaborated with data engineers on feature pipelines

- Data Scientist at Research Lab (1 year)
  - Developed CNN models for medical image segmentation
  - Published 2 papers at NeurIPS and ICML
""",
    "Data Analyst Resume": """
Alice Johnson
Data Analyst

Summary:
3 years of experience in business intelligence and data analysis. Proficient in SQL, Excel, and Tableau with strong communication skills. Experience building dashboards for non-technical stakeholders.

Skills:
- Data: SQL (expert), Excel (advanced), Python (Pandas, NumPy)
- Visualization: Tableau, Power BI, Matplotlib, Seaborn
- Tools: Git, Jupyter, Google Analytics, Looker
- Soft skills: Communication, stakeholder management, reporting

Experience:
- Data Analyst at Analytics Corp (2 years)
  - Created 15+ Tableau dashboards for executive reporting
  - Wrote complex SQL queries for 3M+ row datasets
  - Automated weekly KPI reports using Python scripts

- Junior Analyst at StartupY (1 year)
  - Cleaned and processed survey data using Excel and R
  - Built first dashboard for sales team tracking
""",
}


def _parse_file(file_bytes: bytes, extension: str) -> str:
    """Parse uploaded file bytes based on extension.

    Args:
        file_bytes: Raw file content as bytes.
        extension: File extension (e.g., '.pdf', '.docx').

    Returns:
        Extracted text as a string.

    Raises:
        ValueError: If the extension is not supported.
    """
    if extension == ".pdf":
        return parse_pdf(file_bytes)
    elif extension == ".docx":
        return parse_docx(file_bytes)
    else:
        raise ValueError(f"Unsupported file extension: {extension}")


def _build_csv(results: list) -> bytes:
    """Build CSV bytes from analysis results."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "rank",
        "job_title",
        "semantic_score",
        "coverage",
        "n_required",
        "matched_skills",
        "missing_skills",
        "relevance_label",
    ])
    for a in results:
        writer.writerow([
            a.rank,
            a.title,
            f"{a.semantic_score:.4f}",
            f"{a.coverage:.4f}" if a.coverage is not None else "",
            a.n_required,
            "; ".join(a.matched_skills),
            "; ".join(a.missing_skills),
            "",  # relevance_label (empty)
        ])
    return output.getvalue().encode("utf-8")


def _render_results(results: list, csv_bytes: bytes) -> None:
    """Render the results section (ranked list, expanders, download button)."""
    st.subheader("🏆 Ranked Results")
    st.caption(
        "Cosine similarity. Compare ranks within this resume; "
        "it is not a percentage."
    )

    for analysis in results:
        score = analysis.semantic_score
        rank = analysis.rank
        title = analysis.title

        st.markdown(
            f"#{rank} {title}: Semantic score {score:.2f}"
        )

        # Skill coverage expander
        with st.expander(
            f"Required-skill coverage: "
            f"{int(analysis.coverage * 100) if analysis.coverage is not None else 'N/A'}% "
            f"({analysis.matched_skills.__len__() if analysis.coverage is not None else 0} of {analysis.n_required} recognised skills)"
            if analysis.coverage is not None
            else "No recognised skills in this job description (the matcher covers 100 technical skills), so coverage is not available."
        ):
            if analysis.coverage is not None:
                st.markdown(
                    f"**Required-skill coverage:** "
                    f"{analysis.coverage:.0%} "
                    f"({len(analysis.matched_skills)} of {analysis.n_required} recognised skills)"
                )
            else:
                st.markdown(
                    "No recognised skills in this job description "
                    "(the matcher covers ~100 technical skills), "
                    "so coverage is not available."
                )

            if analysis.matched_skills:
                st.markdown("**Matched skills:** " + ", ".join(analysis.matched_skills))
            else:
                st.markdown("**Matched skills:** (none)")

            if analysis.missing_skills:
                st.markdown("**Missing skills:** " + ", ".join(analysis.missing_skills))
            else:
                st.markdown("**Missing skills:** (none)")

            st.caption("Coverage is not a fit score.")

    st.divider()

    # CSV Download
    st.download_button(
        label="📥 Download results (CSV)",
        data=csv_bytes,
        file_name="job_analysis_results.csv",
        mime="text/csv",
        use_container_width=True,
    )


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def main() -> None:
    """Main Streamlit application."""
    st.set_page_config(
        page_title="AI Job Application Prioritizer",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("🎯 AI-Based Job Application Prioritization System")
    st.markdown(
        "### Two signals: Semantic similarity + Required-skill coverage "
        "(~100 technical skills). Not a fit score; not for hiring decisions."
    )

    # Show model info in sidebar
    with st.sidebar:
        st.header("Settings")
        st.markdown("**Model:** `all-MiniLM-L6-v2`")
        st.markdown(f"**Embedding dim:** {get_sentence_embedding_dimension()}")
        st.markdown("**Similarity:** Cosine")
        st.markdown("---")
        st.markdown(
            "⚠️ **Two separate signals.** "
            "Semantic score = cosine similarity (compare ranks within this resume). "
            "Coverage = fraction of job's recognised skills in resume (~100 skills). "
            "Neither is a fit percentage or hiring probability. "
            "Not for hiring decisions."
        )

    # ============================================================
    # Resume source: radio selects ONE source only
    # ============================================================
    st.subheader("📄 Your Resume")

    resume_source = st.radio(
        "Resume source",
        options=["Paste text", "Upload file", "Sample resume"],
        horizontal=True,
        help="Only the chosen source will be used.",
    )

    resume_text = ""

    if resume_source == "Paste text":
        resume_text = st.text_area(
            "Paste your resume text here:",
            height=200,
            placeholder="Paste resume text...",
        )

    elif resume_source == "Upload file":
        uploaded_file = st.file_uploader(
            "Upload a resume file (PDF/DOCX)",
            type=["pdf", "docx"],
            help="Accepted formats: PDF, DOCX",
        )

        if uploaded_file is not None:
            try:
                file_bytes = uploaded_file.read()
                extension = Path(uploaded_file.name).suffix.lower()
                parsed_text = _parse_file(file_bytes, extension)

                if not parsed_text or not parsed_text.strip():
                    st.warning(
                        "No text found. This PDF may be scanned or image-only. "
                        "Please paste the text instead."
                    )
                    resume_text = ""
                else:
                    st.success(f"✅ Extracted text from {uploaded_file.name}")
                    resume_text = parsed_text
            except Exception as e:
                st.error(f"❌ Error reading file: {e}")
                resume_text = ""

    elif resume_source == "Sample resume":
        sample_resume_key = st.selectbox(
            "Sample resumes",
            options=list(SAMPLE_RESUMES.keys()),
            index=0,
        )
        resume_text = SAMPLE_RESUMES[sample_resume_key]
        st.info(f"Loaded sample resume: {sample_resume_key}")

    st.divider()

    # ============================================================
    # Job descriptions: radio between Sample and Paste own
    # ============================================================
    st.subheader("💼 Job Descriptions to Compare")

    job_source = st.radio(
        "Job source",
        options=["Sample jobs", "Paste my own jobs"],
        horizontal=True,
    )

    jobs: list[dict] = []

    if job_source == "Sample jobs":
        selected_titles = st.multiselect(
            "Select job descriptions to match against:",
            options=[j["title"] for j in SAMPLE_JOBS],
            default=[j["title"] for j in SAMPLE_JOBS],
            help="Select all 5 jobs for baseline evaluation",
        )
        job_options = {job["title"]: job for job in SAMPLE_JOBS}
        jobs = [job_options[t] for t in selected_titles]

    else:  # Paste my own jobs
        st.markdown(
            "**Paste job descriptions below.** Separate jobs with a line containing only `---`. "
            "The first non-empty line of each block is used as the title."
        )
        raw_jobs = st.text_area(
            "Job descriptions",
            height=250,
            placeholder=(
                "Title: Senior Python Engineer\n"
                "Python, Django, PostgreSQL, AWS\n"
                "---\n"
                "Title: Data Scientist\n"
                "Python, PyTorch, SQL, Statistics\n"
            ),
        )
        if raw_jobs.strip():
            jobs = split_job_blocks(raw_jobs)

    # Validate at least 1 job
    if not jobs:
        st.info("Please select or paste at least one job description.")
        st.stop()

    st.divider()

    # ============================================================
    # Run matching
    # ============================================================
    run_clicked = st.button("🚀 Run Analysis", type="primary", use_container_width=True)

    if run_clicked:
        if not resume_text or not resume_text.strip():
            st.warning("⚠️ Please provide a resume first.")
            st.stop()

        try:
            # Run analysis (semantic + skill matching)
            results = analyze(resume_text, jobs)
            csv_bytes = _build_csv(results)

            # Store in session state for persistence across reruns
            st.session_state["results"] = {
                "analyses": results,
                "csv": csv_bytes,
            }

        except EmptyDocumentError as e:
            st.warning(str(e))
            # Clear any previous results on error
            st.session_state.pop("results", None)
        except Exception:
            st.error("Something went wrong while matching. Please try again.")
            st.session_state.pop("results", None)

    # ============================================================
    # Render results from session state (persists across widget clicks)
    # ============================================================
    if "results" in st.session_state:
        _render_results(
            st.session_state["results"]["analyses"],
            st.session_state["results"]["csv"],
        )

    # Show job descriptions for reference
    with st.expander("📋 View Sample Job Descriptions"):
        for job in SAMPLE_JOBS:
            with st.expander(f"📌 {job['title']}"):
                st.text(job["description"])

    # Show sample resumes
    with st.expander("📄 View Sample Resumes"):
        for name in SAMPLE_RESUMES.keys():
            with st.expander(f"📄 {name}"):
                st.text(SAMPLE_RESUMES[name][:500] + "...")

    # Footer
    st.divider()
    st.caption(
        "AI-Based Job Application Prioritization System. "
        "Two signals: semantic similarity + required-skill coverage (~100 technical skills). "
        "Not for hiring decisions."
    )


if __name__ == "__main__":
    main()