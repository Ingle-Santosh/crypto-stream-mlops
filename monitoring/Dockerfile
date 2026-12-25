FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY monitoring/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY common ./common
COPY backfill ./backfill
COPY feature_store ./feature_store
COPY streaming ./streaming
COPY monitoring ./monitoring

EXPOSE 9108
CMD ["python", "-m", "monitoring.src.exporter"]
