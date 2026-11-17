FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    CONFIG_DIR=/app/configs \
    DATA_DIR=/data \
    TRAINING_OUTPUT_DIR=/outputs/training \
    MODEL_MANIFEST=/app/configs/serving.yaml

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 app && useradd --uid 10001 --gid app --create-home app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir '.[boosting,azure]'
COPY configs ./configs
RUN mkdir -p /data /models /outputs/training && chown -R app:app /outputs
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=3)"
CMD ["uvicorn", "fraud_detection.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
