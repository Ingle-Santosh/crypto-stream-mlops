FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY inference/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY common ./common
COPY feature_store ./feature_store
COPY streaming ./streaming
COPY training ./training
COPY inference ./inference

EXPOSE 8000
CMD ["uvicorn", "inference.src.main:app", "--host", "0.0.0.0", "--port", "8000"]
