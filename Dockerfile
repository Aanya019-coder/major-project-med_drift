FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app
COPY . .

# FastEmbed is optional because model memory/download requirements vary by host.
ARG MEDDRIFTGUARD_ENABLE_FASTEMBED=false
RUN if [ "$MEDDRIFTGUARD_ENABLE_FASTEMBED" = "true" ]; then \
        python -m pip install --no-cache-dir ".[retrieval,ui]"; \
    else \
        python -m pip install --no-cache-dir ".[ui]"; \
    fi \
    && useradd --create-home --uid 10001 meddriftguard \
    && chown -R meddriftguard:meddriftguard /app

USER meddriftguard
EXPOSE 8501
CMD ["python", "deploy/run_services.py"]
