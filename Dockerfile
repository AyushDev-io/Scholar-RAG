# Stage 1: Build React + Vite production SPA bundle
FROM node:20-slim AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Slim Python 3.11 runtime with CPU PyTorch + Starlette + SPA
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    PORT=7860 \
    SCHOLARRAG_DEBUG=0 \
    SCHOLARRAG_RATE_LIMIT_RPM=30

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to avoid multi-GB CUDA wheels on free Spaces
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend source, configs, evaluation artifacts, and built SPA
COPY api/ ./api/
COPY configs/ ./configs/
COPY evaluation/ ./evaluation/
COPY generation/ ./generation/
COPY ingestion/ ./ingestion/
COPY retrieval/ ./retrieval/
COPY scripts/ ./scripts/
COPY data/ ./data/
COPY storage/ ./storage/
COPY main.py ./
COPY --from=frontend-builder /build/frontend/dist ./frontend/dist

# Ensure runtime directories exist (data/metadata and storage/qdrant may also be bootstrapped via SCHOLARRAG_HF_DATASET_REPO)
RUN mkdir -p data/metadata data/raw data/processed storage/qdrant logs /app/.cache/huggingface

# Pre-cache BGE embedding model inside image for fast cold starts
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-base-en-v1.5', device='cpu')"

# Hugging Face Spaces runs containers as non-root UID 1000
RUN useradd -m -u 1000 user && chown -R user:user /app
USER user

EXPOSE 7860

CMD ["python", "scripts/hf_entrypoint.py"]
