FROM python:3.11-slim

WORKDIR /app

# CPU-only PyTorch keeps the image far smaller than the default CUDA build
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the embedding model into the image so the first request is not slow
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# App code: backend (parsers, matching), jobfeed (live fetch + ranking),
# frontend (app.py, style.css, samples.py) and data (skill ontology and
# data/live/snapshot_latest.json, the offline fallback).
COPY backend ./backend
COPY jobfeed ./jobfeed
COPY frontend ./frontend
COPY data ./data
COPY .streamlit/config.toml ./.streamlit/config.toml

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"
CMD ["streamlit", "run", "frontend/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
