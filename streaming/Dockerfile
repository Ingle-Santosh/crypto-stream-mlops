FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY streaming/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY common ./common
COPY ingestion/src/schemas ./ingestion/src/schemas
COPY backfill ./backfill
COPY feature_store ./feature_store
COPY streaming ./streaming

CMD ["python", "-m", "streaming.src.app"]
