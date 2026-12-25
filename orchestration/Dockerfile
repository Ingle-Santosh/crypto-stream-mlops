FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY common ./common
COPY ingestion/src/schemas ./ingestion/src/schemas
COPY backfill ./backfill
COPY data_lake/src ./data_lake/src
COPY feature_store ./feature_store
COPY streaming ./streaming
COPY training ./training
COPY monitoring ./monitoring
COPY orchestration ./orchestration

CMD ["python", "-m", "orchestration.scheduler"]
