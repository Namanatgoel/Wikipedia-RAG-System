# ──────────────────────────────────────────────────────────────────────────────
# Multi-stage Dockerfile for the Wikipedia RAG System
# Base image: python:3.10-slim  (Debian Bookworm)
# ──────────────────────────────────────────────────────────────────────────────

# ── Stage 1: dependency builder ───────────────────────────────────────────────
FROM python:3.10-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

# System dependencies required for faiss-cpu wheel compilation
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip \
 && pip install --prefix=/install -r requirements.txt


# ── Stage 2: runtime image ────────────────────────────────────────────────────
FROM python:3.10-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app" \
    HF_HOME="/app/.cache/huggingface" \
    RAG_DEVICE="auto"

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Application source
COPY src/ ./src/

# Artefact directories (indices, cache)
RUN mkdir -p data artifacts/index .cache/huggingface

# Non-root user for security
RUN useradd --create-home --shell /bin/bash raguser \
 && chown -R raguser:raguser /app
USER raguser

# Default entrypoint – can be overridden by docker run commands
# e.g.:  docker run rag-system python -m src.run_query "What is gravity?"
CMD ["python", "-c", "from src.config import settings; print('RAG System ready. Config:', settings.model_dump())"]

# ── Labels ────────────────────────────────────────────────────────────────────
LABEL maintainer="naman" \
      version="1.0.0" \
      description="Wikipedia RAG System – Hybrid Dense+Sparse Retrieval with Cross-Encoder Re-ranking"
