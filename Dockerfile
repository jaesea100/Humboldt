# ---------------------------------------------------------------------------
# Backend container for Puzzle — FastAPI + sentence-transformers.
# Packaged to run on any container host (Hugging Face Spaces, Google Cloud
# Run, Fly.io, etc.). The host runs this image 24/7 and gives it a public URL;
# your laptop is no longer involved.
#
# Secrets (SUPABASE_URL, SUPABASE_SERVICE_KEY, DEEPSEEK_API_KEY) are NOT baked
# in — set them in the host's environment-variable / secrets UI.
# ---------------------------------------------------------------------------
FROM python:3.11-slim

# Hugging Face Spaces runs containers as a non-root user (uid 1000).
# Create it and give it a writable home for the model cache.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1

WORKDIR /home/user/app

# 1) Install Python dependencies (this layer is cached unless requirements change)
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# 2) Pre-download the embedding model at build time so the FIRST real /query is
#    fast. Without this, the ~1.3 GB model downloads on the first request and
#    that request can take minutes (or time out).
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-large-en-v1.5')"

# 3) Copy the backend code. server.py depends on two local modules —
#    verify_hook.py (adversarial grounding gate) and terminology.py (query-time
#    abbreviation expansion) — both must ship or the container crash-loops on
#    ModuleNotFoundError at import time (see .dockerignore's 2026-07-12 note).
COPY --chown=user server.py verify_hook.py terminology.py .

# HF Spaces expects port 7860; Cloud Run injects $PORT (8080). Honor both.
EXPOSE 7860
CMD uvicorn server:app --host 0.0.0.0 --port ${PORT:-7860}
