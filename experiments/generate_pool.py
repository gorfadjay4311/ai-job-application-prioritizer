import json
import random
import sys
from pathlib import Path
import pandas as pd

# Add root to path so we can import jobfeed
sys.path.insert(0, str(Path(__file__).parent.parent))

from jobfeed.schema import JobPosting
from jobfeed.funnel import run_funnel

# UPDATED: 5 distinct personas for better variance (Software, ML, Data, Frontend, Embedded)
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
    "Frontend Developer Resume": """
Sam Lee
Frontend Engineer
Summary:
3 years of experience building responsive web applications using React, TypeScript, and modern CSS.
Skills:
- Languages: JavaScript (ES6+), TypeScript, HTML5, CSS3
- Frameworks: React, Next.js, Redux, Tailwind CSS
- Tools: Webpack, Jest, Cypress, Git, Figma
- APIs: REST, GraphQL
""",
    "Embedded Systems Resume": """
Priya Patel
Embedded Systems Engineer
Summary:
Recent graduate with strong coursework and 1 year internship experience in firmware development and microcontroller programming.
Skills:
- Languages: C, C++, Python (basic)
- Hardware: ARM Cortex, AVR, Raspberry Pi, Arduino
- Concepts: RTOS, I2C, SPI, UART, PCB Design
- Tools: Git, Logic Analyzers, Oscilloscopes
"""
}

def main():
    random.seed(42)
    snapshot_path = Path("data/live/snapshot_latest.json")
    
    if not snapshot_path.exists():
        print("Error: snapshot_latest.json not found. Run scripts/fetch_snapshot.py first.")
        return

    with open(snapshot_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    
    all_jobs = [JobPosting(**item) for item in raw_data]
    print(f"Loaded {len(all_jobs)} jobs from snapshot.")
    
    pool = []
    
    for resume_name, resume_text in SAMPLE_RESUMES.items():
        print(f"Running funnel for: {resume_name}")
        # 1. Get top 20 from the funnel
        results, stats = run_funnel(resume_text, all_jobs, k=20)
        top_ids = {r["id"] for r in results}
        
        # 2. Get 10 random jobs that the funnel DID NOT pick
        remaining_jobs = [j for j in all_jobs if j.id not in top_ids]
        
        # Make sure we don't crash if there are fewer than 10 remaining
        num_random = min(10, len(remaining_jobs))
        random_jobs = random.sample(remaining_jobs, num_random)
        
        # 3. Add to pool
        for r in results:
            job = next((j for j in all_jobs if j.id == r["id"]), None)
            if job:
                pool.append({
                    "resume_name": resume_name,
                    "job_id": job.id,
                    "title": job.title,
                    "company": job.company,
                    "description": job.description_text[:1000].replace("\n", " "), # Truncate & clean
                    "funnel_selected": 1
                })
            
        for j in random_jobs:
            pool.append({
                "resume_name": resume_name,
                "job_id": j.id,
                "title": j.title,
                "company": j.company,
                "description": j.description_text[:1000].replace("\n", " "),
                "funnel_selected": 0
            })
            
    df = pd.DataFrame(pool)
    Path("data").mkdir(exist_ok=True)
    df.to_csv("data/pool_to_label.csv", index=False)
    print(f"\nSuccess! Generated pool of {len(df)} pairs for labeling.")
    print(f"Saved to: data/pool_to_label.csv")

if __name__ == "__main__":
    main()