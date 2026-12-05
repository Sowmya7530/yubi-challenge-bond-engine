FROM python:3.12.7-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app

# Strictly pinned dependencies (exact versions in requirements.lock)
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock

COPY pyproject.toml Makefile ./
COPY src ./src
COPY data ./data
COPY tests ./tests
COPY bench ./bench

# Default: end-to-end demo on the sample data (finishes in well under 3 minutes).
CMD ["python", "-m", "bondengine", "demo"]
