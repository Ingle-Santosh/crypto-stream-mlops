# Local Setup & Operations Runbook

## Prerequisites

- Python `3.12+` and [`uv`](https://docs.astral.sh/uv/)
- Docker Desktop (for Redpanda, Redis, MLflow, Prometheus, Grafana)

## 1. Environment Initialization

```powershell
Copy-Item .env.example .env
uv sync
```

## 2. Start Supporting Infrastructure

```powershell
docker compose up -d redpanda redpanda-init redpanda-console redis mlflow prometheus alertmanager grafana
```

Verify containers are healthy:

```powershell
docker compose ps
```

## 3. Data Pipeline Operations

### Load History (first run only)
Downloads `BACKFILL_LOOKBACK_DAYS` of candles from Binance into Bronze:
```powershell
uv run python main.py bootstrap
```

### Inspect & Heal Gaps
```powershell
uv run python main.py detect-gaps
uv run python main.py recover
```

### Run Live Ingestion + Bronze Persistence + Real-Time Features
Open three terminals (or start with `docker compose --profile apps up -d --build`):
```powershell
uv run python main.py ingest
uv run python main.py bronze
uv run python main.py stream-features
```

### Rebuild Silver, Gold & Materialize Online Features
```powershell
uv run python main.py silver
uv run python main.py gold
uv run python main.py materialize
```

## 4. Training, Backtesting & Drift Monitoring

```powershell
# Train both models and log to MLflow
uv run python main.py train-xgb
uv run python main.py train-torch

# Evaluate feature drift (PSI & KS test)
uv run python main.py drift

# Automated end-to-end retraining pipeline
uv run python main.py retrain
```

Run these on a schedule (recovery and materialization hourly, prediction scoring hourly,
drift check with retraining daily; intervals are `SCHEDULE_*` in `.env`):

```powershell
uv run python main.py schedule
```

`main.py evaluate-predictions` compares served predictions with what the market did and writes
`reports/live_performance_<symbol>.json`.

## 5. Inference Serving & Smoke Testing

```powershell
uv run python main.py serve
```

Test a prediction (fetches latest online features from Redis):
```powershell
Invoke-RestMethod -Uri "http://localhost:8000/predict" -Method Post -ContentType "application/json" -Body '{"symbol":"BTCUSDT"}'
```

Run the full smoke test:
```powershell
.\scripts\smoke_test.ps1
```

## 6. Troubleshooting

- **DuckDB lock error**: Ensure no hung Python process is holding `data_lake/metadata.duckdb`. `MetadataStore` retries automatically up to 10 times.
- **Inference returns `503 No models loaded`**: Run `uv run python main.py train-xgb` and `uv run python main.py train-torch` to populate `models/`.
- **Inference returns `503 Online features ... are stale`**: The newest candle is older than `MAX_FEATURE_AGE_SECONDS`. Start `ingest` and `stream-features`, or run `recover` then `materialize`.
- **Inference returns `404 No online features materialized in Redis`**: Ensure Redis is running and run `uv run python main.py materialize` (or pass explicit `features` in the JSON payload).
