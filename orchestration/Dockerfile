FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY requirements.txt /tmp/requirements.txt
COPY constraints.txt /tmp/constraints.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt -c /tmp/constraints.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu

COPY common ./common
COPY ingestion/src/schemas ./ingestion/src/schemas
COPY backfill ./backfill
COPY data_lake/src ./data_lake/src
COPY feature_store ./feature_store
COPY streaming ./streaming
COPY training ./training
COPY monitoring ./monitoring
COPY orchestration ./orchestration

RUN useradd --uid 1000 --create-home app && chown app /app
USER app

CMD ["python", "-m", "orchestration.scheduler"]
