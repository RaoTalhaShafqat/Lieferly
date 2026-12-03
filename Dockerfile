# Lieferly demo image: FastAPI app + synthetic database.
#   docker compose up        -> http://localhost:8000
FROM python:3.12-slim

# No .pyc files, and logs appear immediately instead of being buffered.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LLM_MODE=mock \
    DB_PATH=/app/db/lieferly.db

WORKDIR /app

# Dependencies first: this layer is cached until requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY config ./config
COPY data/policy ./data/policy
COPY frontend ./frontend
COPY scripts ./scripts
COPY reports ./reports

EXPOSE 8000

# Build the synthetic database on first start (kept in the /app/db volume),
# then serve. 0.0.0.0 = reachable from outside the container.
CMD ["sh", "-c", "[ -f \"$DB_PATH\" ] || python scripts/generate_data.py --seed 42 --db \"$DB_PATH\"; exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
