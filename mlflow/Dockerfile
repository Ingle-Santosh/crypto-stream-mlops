FROM python:3.12-slim

WORKDIR /mlflow
RUN pip install --no-cache-dir mlflow>=2.19.0

EXPOSE 5000
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--backend-store-uri", "sqlite:////mlflow/mlruns/mlflow.db", "--default-artifact-root", "/mlflow/mlartifacts"]
