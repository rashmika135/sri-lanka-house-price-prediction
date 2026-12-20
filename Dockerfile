# syntax=docker/dockerfile:1
FROM python:3.13-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY requirements-docker.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-docker.txt

COPY app/ app/
COPY src/__init__.py src/features.py src/
COPY frontend/ frontend/
# Keep only the compressed model in the final image. Joblib detects gzip by its header.
RUN --mount=type=bind,source=models,target=/model-source \
    mkdir models && \
    python -m gzip --fast < /model-source/house_price_model.pkl > models/house_price_model.pkl

USER 10001:10001
EXPOSE 8000

CMD ["sh", "-c", "exec python -m uvicorn app.main:app --host 0.0.0.0 --port \"${PORT:-8000}\""]
