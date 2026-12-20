FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    REPOLYTIX_ENV=production \
    REPOLYTIX_DEVICE=cpu \
    REPOLYTIX_EMBEDDING_PROVIDER=auto \
    REPOLYTIX_VECTOR_STORE=auto \
    REPOLYTIX_STORAGE_DIR=/data/repositories \
    REPOLYTIX_METADATA_DB=/data/repolytix.db \
    REPOLYTIX_CHROMA_DIR=/data/chroma \
    PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY app ./app

# Default to a slim image (~100 MB RAM) safe for 512 MB free tiers (uses lightweight
# feature-hashing embeddings + in-memory vector store). Pass --build-arg INSTALL_ML=true
# on 2 GB+ hosts (e.g. Hugging Face Spaces / Docker Compose) for PyTorch + ChromaDB.
ARG INSTALL_ML=false
RUN if [ "$INSTALL_ML" = "true" ]; then \
        pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
        && pip install --no-cache-dir . sentence-transformers chromadb fastapi uvicorn; \
    else \
        pip install --no-cache-dir . fastapi uvicorn; \
    fi

VOLUME ["/data"]
EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
