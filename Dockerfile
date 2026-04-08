# ─────────────────────────────────────────────
# Clinical Triage Env — Dockerfile
# HuggingFace Spaces compatible (port 7860)
# ─────────────────────────────────────────────

FROM python:3.11-slim

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY clinical_triage/ ./clinical_triage/
COPY openenv.yaml .

# HuggingFace Spaces runs as non-root user 1000
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# Expose port (HF Spaces requires 7860)
EXPOSE 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

# Start the server
CMD ["python", "-m", "uvicorn", "clinical_triage.server:app", \
     "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
