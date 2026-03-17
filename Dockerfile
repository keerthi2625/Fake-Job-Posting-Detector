# ══════════════════════════════════════════════════════════════════
#  Fake Job Detector — Dockerfile
#  Single-container: FastAPI backend + static frontend
# ══════════════════════════════════════════════════════════════════

# ── Base image: slim Python 3.10 ──────────────────────────────────
FROM python:3.10-slim

# Prevent Python from writing .pyc files and enable unbuffered output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# ── Working directory ─────────────────────────────────────────────
WORKDIR /app

# ── Install system dependencies ───────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# ── Copy requirements and install Python packages ─────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy application source ───────────────────────────────────────
COPY backend/  ./backend/
COPY frontend/ ./frontend/

# ── Expose port ───────────────────────────────────────────────────
EXPOSE 8000

# ── Default command: start the FastAPI server ─────────────────────
# The frontend is served as static files by FastAPI at /static
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
