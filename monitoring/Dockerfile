FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY monitoring/requirements.txt /tmp/requirements.txt
COPY constraints.txt /tmp/constraints.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt -c /tmp/constraints.txt

COPY common ./common
COPY backfill ./backfill
COPY feature_store ./feature_store
COPY streaming ./streaming
COPY monitoring ./monitoring

RUN useradd --uid 1000 --create-home app && chown app /app
USER app

EXPOSE 9108
CMD ["python", "-m", "monitoring.src.exporter"]
