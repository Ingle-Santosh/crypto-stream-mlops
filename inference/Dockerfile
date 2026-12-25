FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY inference/requirements.txt /tmp/requirements.txt
COPY constraints.txt /tmp/constraints.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt -c /tmp/constraints.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu

COPY common ./common
COPY feature_store ./feature_store
COPY streaming ./streaming
COPY training ./training
COPY inference ./inference

RUN useradd --uid 1000 --create-home app && chown app /app
USER app

EXPOSE 8000
CMD ["uvicorn", "inference.src.main:app", "--host", "0.0.0.0", "--port", "8000"]
