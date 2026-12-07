"""Sample resumes for the demo.

Copied from experiments/generate_pool.py (the five personas used in the
pooled evaluation) so the UI does not import pandas or the experiment script.
Keys are the labels shown in the "Try a sample resume" picker.
"""

from __future__ import annotations

SAMPLE_RESUMES: dict[str, str] = {
    'Software developer': """John Doe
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
    'ML engineer': """Jane Smith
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
    'Data analyst': """Alice Johnson
Data Analyst
Summary:
3 years of experience in business intelligence and data analysis. Proficient in SQL, Excel, and Tableau with strong communication skills.
Skills:
- Data: SQL (expert), Excel (advanced), Python (Pandas, NumPy)
- Visualization: Tableau, Power BI, Matplotlib, Seaborn
- Tools: Git, Jupyter, Google Analytics, Looker
""",
    'Frontend developer': """Sam Lee
Frontend Engineer
Summary:
3 years of experience building responsive web applications using React, TypeScript, and modern CSS.
Skills:
- Languages: JavaScript (ES6+), TypeScript, HTML5, CSS3
- Frameworks: React, Next.js, Redux, Tailwind CSS
- Tools: Webpack, Jest, Cypress, Git, Figma
- APIs: REST, GraphQL
""",
    'Embedded systems': """Priya Patel
Embedded Systems Engineer
Summary:
Recent graduate with strong coursework and 1 year internship experience in firmware development and microcontroller programming.
Skills:
- Languages: C, C++, Python (basic)
- Hardware: ARM Cortex, AVR, Raspberry Pi, Arduino
- Concepts: RTOS, I2C, SPI, UART, PCB Design
- Tools: Git, Logic Analyzers, Oscilloscopes
""",
}
