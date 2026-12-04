# Single-container build for Hugging Face Spaces (free, no card): the app plus its own Postgres and Redis.
# Data lives inside the container and is re-seeded on every start, which is fine for a demo.
# The normal multi-container setup is docker/docker-compose.yml; this file does not replace it.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    postgresql redis-server libpq-dev gcc \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as user 1000; Postgres refuses to run as root anyway.
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ backend/
COPY scripts/ scripts/
COPY evaluation/ evaluation/
COPY finetuning/ finetuning/
COPY data/ data/
COPY frontend/ frontend/
COPY alembic.ini start.sh ./
RUN chown -R user:user /app

USER user
ENV HOME=/home/user \
    PORT=7860 \
    LLM_PROVIDER=groq \
    HYBRID_ALPHA=0.7 \
    GROQ_REASONING_EFFORT=low

EXPOSE 7860
CMD ["bash", "start.sh"]
