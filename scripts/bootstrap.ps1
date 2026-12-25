$ErrorActionPreference = "Stop"

Write-Host "=== Bootstrapping crypto-stream-mlops ===" -ForegroundColor Cyan

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example" -ForegroundColor Green
}

Write-Host "1. Syncing Python environment with uv..." -ForegroundColor Yellow
uv sync

Write-Host "2. Starting core infrastructure (Redpanda, Redis, MLflow, Prometheus, Grafana)..." -ForegroundColor Yellow
docker compose up -d redpanda redpanda-init redpanda-console redis mlflow prometheus grafana

Write-Host "3. Building Silver and Gold datasets..." -ForegroundColor Yellow
uv run python main.py silver
uv run python main.py gold

Write-Host "4. Materializing online features to Redis..." -ForegroundColor Yellow
uv run python main.py materialize

Write-Host "5. Training Champion (XGBoost) and Challenger (PyTorch GRU) models..." -ForegroundColor Yellow
uv run python main.py train-xgb
uv run python main.py train-torch

Write-Host "=== Bootstrap complete! Start inference with: uv run python main.py serve ===" -ForegroundColor Green
