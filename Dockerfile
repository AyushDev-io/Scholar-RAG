# Stage 1: Build React + Vite production SPA bundle
FROM node:20-slim AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Ultra-slim Python 3.11 runtime (~120 MB RAM, no PyTorch) for Render Free (512 MB)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    PORT=10000 \
    SCHOLARRAG_DEBUG=0 \
    SCHOLARRAG_RATE_LIMIT_RPM=30 \
    EMBEDDING__PROVIDER=cloudflare \
    LLM__PROVIDER=groq \
    LLM__MAX_TOKENS=2048

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-cloud.txt ./
RUN pip install --no-cache-dir -r requirements-cloud.txt

# Copy backend source, configs, evaluation artifacts, and built SPA
COPY api/ ./api/
COPY configs/ ./configs/
COPY evaluation/ ./evaluation/
COPY generation/ ./generation/
COPY retrieval/ ./retrieval/
COPY scripts/ ./scripts/
COPY data/ ./data/
COPY storage/ ./storage/
COPY main.py ./
COPY --from=frontend-builder /build/frontend/dist ./frontend/dist

RUN mkdir -p data/metadata data/raw data/processed storage/qdrant logs /app/.cache/huggingface

RUN useradd -m -u 1000 user && chown -R user:user /app
USER user

EXPOSE 10000

CMD ["python", "scripts/cloud_entrypoint.py"]
