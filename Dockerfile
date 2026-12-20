FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    REPOLYTIX_ENV=production \
    REPOLYTIX_DEVICE=cpu \
    REPOLYTIX_STORAGE_DIR=/data/repositories \
    REPOLYTIX_METADATA_DB=/data/repolytix.db \
    REPOLYTIX_CHROMA_DIR=/data/chroma \
    PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY app ./app

# Install CPU-only PyTorch to keep cloud container images small and fast.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir . sentence-transformers chromadb fastapi uvicorn

VOLUME ["/data"]
EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
