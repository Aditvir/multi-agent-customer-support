# Built and run for real with Docker Desktop (WSL2): see docs/LIMITATIONS.md #3. It was first written
# in a sandbox with no Docker daemon, which is why that entry describes the earlier history.

FROM python:3.12-slim

WORKDIR /app

# System dependencies: libpq for psycopg2 (Postgres client library)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ backend/
COPY scripts/ scripts/
COPY evaluation/ evaluation/
COPY finetuning/ finetuning/
COPY data/ data/
COPY frontend/ frontend/
COPY alembic.ini .

EXPOSE 8000

# Runs migrations, seeds data (idempotent - no-ops if already seeded), builds the retrieval
# index, then starts the server. See docker-compose.yml for how this coordinates with the
# postgres/redis service startup order (depends_on + healthchecks).
CMD ["sh", "-c", "alembic upgrade head && python scripts/seed_db.py && python scripts/build_index.py && uvicorn backend.main:app --host 0.0.0.0 --port 8000"]
