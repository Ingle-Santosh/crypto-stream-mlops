FROM python:3.12-slim

WORKDIR /mlflow
COPY constraints.txt /tmp/constraints.txt
RUN pip install --no-cache-dir mlflow -c /tmp/constraints.txt

RUN useradd --uid 1000 --create-home app && chown app /mlflow
USER app

EXPOSE 5000
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--backend-store-uri", "sqlite:////mlflow/mlruns/mlflow.db", "--default-artifact-root", "/mlflow/mlartifacts"]
