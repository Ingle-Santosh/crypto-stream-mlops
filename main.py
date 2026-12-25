"""Top-level CLI entrypoint for crypto-stream-mlops."""

import argparse
import asyncio

from common.config import get_settings
from common.logging import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="crypto-stream-mlops",
        description="Crypto Stream MLOps command-line runner",
    )
    parser.add_argument(
        "command",
        choices=[
            "bootstrap",
            "ingest",
            "bronze",
            "stream-features",
            "detect-gaps",
            "recover",
            "silver",
            "gold",
            "materialize",
            "train-xgb",
            "train-torch",
            "drift",
            "evaluate-predictions",
            "retrain",
            "schedule",
            "serve",
        ],
        help="Pipeline component to execute",
    )
    args = parser.parse_args()
    settings = get_settings()
    logger = configure_logging("cli")
    logger.info("running_command", command=args.command, environment=settings.environment)

    if args.command == "bootstrap":
        from backfill.src.historical_loader import bootstrap_historical_data

        for symbol in settings.symbol_list:
            if bootstrap_historical_data(symbol=symbol) == 0:
                raise SystemExit(f"No historical candles were downloaded for {symbol}")
    elif args.command == "ingest":
        from ingestion.src.main import stream_ingestion_engine

        asyncio.run(stream_ingestion_engine())
    elif args.command == "bronze":
        from streaming.src.bronze_writer import BronzeWriter

        BronzeWriter().start()
    elif args.command == "stream-features":
        from streaming.src.app import StreamingFeatureApp

        StreamingFeatureApp().start()
    elif args.command == "detect-gaps":
        from backfill.src.gap_detector import detect_all_gaps

        for symbol in settings.symbol_list:
            detect_all_gaps(symbol=symbol)
    elif args.command == "recover":
        from backfill.src.recover_missing_candles import recover_missing_candles

        for symbol in settings.symbol_list:
            recover_missing_candles(symbol=symbol)
    elif args.command == "silver":
        from data_lake.src.silver_transform import run_silver_transform

        for symbol in settings.symbol_list:
            run_silver_transform(symbol=symbol)
    elif args.command == "gold":
        from data_lake.src.gold_features import run_gold_features

        for symbol in settings.symbol_list:
            run_gold_features(symbol=symbol)
    elif args.command == "materialize":
        from orchestration.jobs.materialize_features import run_materialization

        for symbol in settings.symbol_list:
            run_materialization(symbol=symbol)
    elif args.command == "train-xgb":
        from training.pipelines.train_xgboost import train_xgboost_pipeline

        train_xgboost_pipeline()
    elif args.command == "train-torch":
        from training.pipelines.train_pytorch import train_pytorch_pipeline

        train_pytorch_pipeline()
    elif args.command == "drift":
        from orchestration.jobs.drift_monitor import run_drift_monitor

        run_drift_monitor()
    elif args.command == "evaluate-predictions":
        from orchestration.jobs.evaluate_predictions import run_prediction_evaluation

        for symbol in settings.symbol_list:
            run_prediction_evaluation(symbol=symbol)
    elif args.command == "retrain":
        from orchestration.jobs.retrain import run_retraining_pipeline

        run_retraining_pipeline()
    elif args.command == "schedule":
        from orchestration.scheduler import run_scheduler

        run_scheduler()
    elif args.command == "serve":
        import uvicorn

        uvicorn.run(
            "inference.src.main:app",
            host="0.0.0.0",
            port=settings.inference_port,
            reload=False,
        )


if __name__ == "__main__":
    main()
