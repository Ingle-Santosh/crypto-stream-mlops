# Crypto Stream MLOps

An end-to-end real-time cryptocurrency streaming and MLOps platform built on **1-minute OHLCV klines** (`BTCUSDT`; the data pipeline handles several symbols, models are trained for the first one):

**Binance WebSocket/REST → Redpanda → Medallion Parquet Lake (Bronze / Silver / Gold) → Shared Feature Pipeline → Redis Feature Store → XGBoost & PyTorch GRU (MLflow Registry) → FastAPI Champion/Challenger/Shadow Router → Drift Detection + Prometheus & Grafana**

---

## Architecture Highlights

- **Resilient Ingestion (`ingestion/`)**: Multi-symbol Binance WebSocket client with exponential backoff + jitter, strict Pydantic OHLCV invariants (`high >= max(open, close)`, `low <= min(open, close)`), idempotent Redpanda producer (`acks=all`), and dead-letter queue (`market.dlq.kline.1m`).
- **Reliable Bronze + Self-Healing Backfill (`streaming/`, `backfill/`)**:
  - Atomic, UTC-date-partitioned, deduplicated, sorted Parquet writes (safe across midnight rollovers).
  - Manual Kafka offset commits *after* durable disk + metadata flush, with dual count/time flush triggers.
  - Short-lived DuckDB metadata connections (`PRIMARY KEY (symbol, interval)`) preventing writer lock collisions.
  - Internal **and** tail gap detection & recovery excluding unclosed forming candles.
- **Zero Training-Serving Skew (`streaming/src/features/`, `data_lake/src/`)**:
  - 26 strictly causal OHLCV features (multi-horizon returns, rolling volatility, Wilder RSI, rolling VWAP distance, EMA/MACD ratios, candle buying/selling pressure proxies, volume/trade z-scores, cyclical UTC time).
  - Identical feature pipeline drives offline Gold Parquet tables and the live `StreamingFeatureApp`.
- **Feature Store (`feature_store/`)**: Parquet offline historical store + Redis online store storing both the latest feature vector and a rolling sequence window for deep sequence inference.
- **Dual-Model Training & MLflow Registry (`training/`)**:
  - Purged chronological walk-forward split with embargo gap preventing horizon label leakage.
  - **Champion**: `XGBClassifier` with early stopping + feature reference distributions saved for drift monitoring.
  - **Challenger**: 2-layer PyTorch `GRU` (`CryptoSequenceNet`) with fold-strict `StandardScaler`.
  - Non-overlapping fee- and slippage-adjusted strategy backtest + MLflow Model Registry promotion gates (`@champion` / `@challenger`).
- **Low-Latency Inference (`inference/`)**: FastAPI service supporting `champion`, `challenger`, `ab_split`, and `shadow` routing modes, Redis online feature lookup, and `/metrics` Prometheus scraping.
- **Drift & Observability (`monitoring/`, `orchestration/`)**: PSI + two-sample KS drift reporter, standalone Prometheus exporter, Grafana dashboards, Prometheus alert rules, and automated materialization / drift / retraining jobs.

---

## Quickstart (Local)

```powershell
# 1. Copy environment config & install dependencies
Copy-Item .env.example .env
uv sync

# 2. Start core infrastructure (Redpanda, Console, Redis, MLflow, Prometheus, Grafana)
docker compose up -d redpanda redpanda-init redpanda-console redis mlflow prometheus alertmanager grafana

# 3. Load history (first run only), then inspect or heal Bronze data gaps
uv run python main.py bootstrap
uv run python main.py detect-gaps
uv run python main.py recover

# 4. Build Silver -> Gold -> materialize into Redis
uv run python main.py silver
uv run python main.py gold
uv run python main.py materialize

# 5. Train Champion (XGBoost) & Challenger (PyTorch GRU)
uv run python main.py train-xgb
uv run python main.py train-torch

# 6. Run drift report & start inference API
uv run python main.py drift
uv run python main.py serve
```

Or run the one-step PowerShell bootstrap:

```powershell
.\scripts\bootstrap.ps1
```

---

## Local Service Endpoints

| Service | URL |
| :--- | :--- |
| Inference API (Swagger) | http://localhost:8000/docs |
| Inference Metrics | http://localhost:8000/metrics |
| Redpanda Console | http://localhost:8080 |
| MLflow UI | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Alertmanager | http://localhost:9093 |
| Grafana (`admin` / `GRAFANA_ADMIN_PASSWORD`, default `admin`) | http://localhost:3000 |
| Custom Pipeline Exporter | http://localhost:9108/metrics |

Compose publishes these ports on `127.0.0.1` only. Before exposing any of them, set `API_KEY`,
`REDIS_PASSWORD`, and `GRAFANA_ADMIN_PASSWORD` in `.env`.

---

## Testing

```powershell
uv run pytest
```

See [docs/architecture/system_design.md](docs/architecture/system_design.md) and [docs/runbooks/local_setup.md](docs/runbooks/local_setup.md) for detailed design decisions and operations runbooks.
