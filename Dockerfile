# Everything runs in Linux. Windows only runs Docker Desktop.
FROM python:3.12-slim

# Models are downloaded INTO the image (step 3) and stay there. They are not in a volume,
# so a container restart or a new container never downloads them again.
# To use other models, change these three values and run: docker compose build
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ARG EMBEDDING_DIM=384
ARG BM25_MODEL=Qdrant/bm25

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/models/hf \
    FASTEMBED_CACHE_PATH=/opt/models/fastembed

# No apt packages and no compiler are needed: every dependency ships a Linux wheel.

WORKDIR /app

# 1. CPU-only PyTorch (the default Linux build pulls several GB of GPU libraries)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2. Project packages. This layer is reused until the requirements files change.
COPY requirements.txt requirements-dev.txt ./
RUN pip install -r requirements-dev.txt

# 3. Download and verify both models. This layer is reused when only code changes.
COPY docker/download_models.py docker/download_models.py
RUN python docker/download_models.py

# 4. Application code, run as a non-root user. No secrets are copied (see .dockerignore).
COPY . .
RUN useradd --create-home appuser && chown -R appuser /app /opt/models
USER appuser

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
