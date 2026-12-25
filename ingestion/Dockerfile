FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY ingestion/requirements.txt /tmp/requirements.txt
COPY constraints.txt /tmp/constraints.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt -c /tmp/constraints.txt

COPY common ./common
COPY ingestion ./ingestion

RUN useradd --uid 1000 --create-home app && chown app /app
USER app

CMD ["python", "-m", "ingestion.src.main"]
