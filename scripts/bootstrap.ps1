$ErrorActionPreference = "Stop"

# Native commands do not honour $ErrorActionPreference, so check every exit code
function Invoke-Step([string]$Title, [scriptblock]$Command) {
    Write-Host $Title -ForegroundColor Yellow
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "Step failed (exit $LASTEXITCODE): $Title" }
}

Write-Host "=== Bootstrapping crypto-stream-mlops ===" -ForegroundColor Cyan

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example" -ForegroundColor Green
}

Invoke-Step "1. Syncing Python environment with uv..." { uv sync }

Invoke-Step "2. Starting core infrastructure (Redpanda, Redis, MLflow, Prometheus, Grafana)..." {
    docker compose up -d redpanda redpanda-init redpanda-console redis mlflow prometheus alertmanager grafana
}

if (Test-Path "data_lake/bronze/*/*.parquet") {
    Invoke-Step "3. Recovering missing Bronze candles..." { uv run python main.py recover }
} else {
    Invoke-Step "3. Downloading historical candles..." { uv run python main.py bootstrap }
}

Invoke-Step "4. Building Silver dataset..." { uv run python main.py silver }
Invoke-Step "5. Building Gold dataset..." { uv run python main.py gold }
Invoke-Step "6. Materializing online features to Redis..." { uv run python main.py materialize }
Invoke-Step "7. Training Champion (XGBoost)..." { uv run python main.py train-xgb }
Invoke-Step "8. Training Challenger (PyTorch GRU)..." { uv run python main.py train-torch }

Write-Host "=== Bootstrap complete! Start inference with: uv run python main.py serve ===" -ForegroundColor Green
