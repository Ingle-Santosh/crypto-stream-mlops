# System Design — `crypto-stream-mlops`

## 1. Architectural Overview

`crypto-stream-mlops` is a streaming-first MLOps system that predicts short-horizon (`5m` default) directional crypto returns from 1-minute OHLCV candlesticks while maintaining strict causal parity between offline training and online inference.

```mermaid
flowchart TD
    WS[Binance WS: kline_1m] --> ING[ingestion/src/main.py]
    ING -->|valid closed klines| RP[(Redpanda: market.raw.kline.1m)]
    ING -->|schema errors| DLQ[(Redpanda: market.dlq.kline.1m)]

    RP --> BW[streaming/src/bronze_writer.py]
    REST[Binance REST API] --> BF[backfill/src/recover_missing_candles.py]
    BW --> BRONZE[(Bronze Parquet: daily partitions)]
    BF --> BRONZE
    BW -.watermark.-> DUCK[(DuckDB metadata.duckdb)]
    BF -.watermark.-> DUCK

    BRONZE --> SILVER[data_lake/src/silver_transform.py]
    SILVER --> GOLD[data_lake/src/gold_features.py]
    GOLD --> OFFLINE[(Gold Parquet Feature Store)]

    RP --> SF[streaming/src/app.py]
    SF -->|shared causal features| REDIS[(Redis Online Feature Store)]
    OFFLINE -->|materialize| REDIS

    OFFLINE --> XGB[training/pipelines/train_xgboost.py]
    OFFLINE --> PT[training/pipelines/train_pytorch.py]
    XGB --> MLF[(MLflow Registry)]
    PT --> MLF

    REDIS --> API[inference/src/main.py]
    MLF --> API
    API -->|shadow / A/B / champion| PROM[Prometheus + Grafana]
    OFFLINE --> DRIFT[monitoring/src/drift_reporter.py]
    DRIFT --> PROM
```

## 2. Key Design Decisions & Guarantees

1. **Zero Training-Serving Skew**: Both `data_lake/src/gold_features.py` and `streaming/src/app.py` invoke `streaming.src.features.pipeline.compute_kline_features()`. Parity is enforced by automated unit tests (`streaming/tests/test_features.py`).
2. **Zero Lookahead Leakage**:
   - All rolling indicators (`RSI`, `VWAP`, `EMA`, `MACD`, volatility, volume z-scores) are strictly causal.
   - `purged_time_split()` inserts an embargo gap (`>= max(sequence_length, horizon) + 5`) between Train, Validation, and Test folds.
   - PyTorch `StandardScaler` is fit exclusively on the training fold.
   - Backtest evaluates non-overlapping `horizon_minutes` steps with maker/taker fee + slippage deductions.
3. **Exactly-Once Storage Semantics in Bronze**:
   - `BronzeWriter` disables Kafka auto-commit and commits offsets only after atomic Parquet write (`mkstemp` + `os.replace`) and DuckDB watermark update succeed.
   - `ParquetWriter` groups rows by `(symbol, UTC open_time date)`, deduplicates on `(symbol, open_time)`, and sorts monotonically.
4. **Concurrency-Safe Metadata**: `MetadataStore` uses short-lived DuckDB connections with retry-on-lock so streaming writers and backfill/monitoring jobs can coexist safely.
5. **Safe Dual-Model Deployment**: `ModelRouter` serves the XGBoost `@champion` while running PyTorch GRU `@challenger` in `shadow` mode (logging disagreements and latency without impacting primary prediction SLA).

## 3. Extension Points (v2)

- **Order-Book & Tick Microstructure**: `streaming/src/agents/agg_trade_agent.py`, `book_ticker_agent.py`, and `compute_orderbook_imbalance()` provide typed extension hooks for L1/tick streams.
- **Multi-Symbol Scaling**: Set `SYMBOLS=BTCUSDT,ETHUSDT,SOLUSDT` in `.env` — WebSocket URL builder, Parquet partitioner, Silver/Gold builders, Redis keys, and the data CLI commands are all symbol-scoped. Training and serving still cover only the first symbol: there is one model per role, and the API returns 404 for symbols it was not trained on.
