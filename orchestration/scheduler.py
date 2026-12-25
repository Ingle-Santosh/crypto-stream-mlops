"""Single-process scheduler for recurring jobs. Run exactly one instance."""

from collections.abc import Callable
from dataclasses import dataclass
import signal
import threading
import time

from common.config import get_settings
from common.logging import configure_logging

logger = configure_logging("orchestration.scheduler")


@dataclass
class Job:
    name: str
    interval_seconds: float
    run: Callable[[], object]
    next_run: float = 0.0


def run_due_jobs(jobs: list[Job], now: float) -> None:
    """Run every due job in order. A failing job is logged and retried at its next interval."""
    for job in jobs:
        if now < job.next_run:
            continue
        job.next_run = now + job.interval_seconds
        started = time.monotonic()
        try:
            job.run()
            logger.info("job_ok", job=job.name, seconds=round(time.monotonic() - started, 1))
        except Exception as exc:
            logger.error("job_failed", job=job.name, error=str(exc), exc_info=True)


def build_jobs() -> list[Job]:
    from backfill.src.recover_missing_candles import recover_missing_candles
    from orchestration.jobs.evaluate_predictions import run_prediction_evaluation
    from orchestration.jobs.materialize_features import run_materialization
    from orchestration.jobs.retrain import run_retraining_pipeline

    settings = get_settings()

    def refresh_features() -> None:
        for symbol in settings.symbol_list:
            recover_missing_candles(symbol=symbol)
            run_materialization(symbol=symbol)

    def evaluate() -> None:
        for symbol in settings.symbol_list:
            run_prediction_evaluation(symbol=symbol)

    return [
        Job("refresh-features", settings.schedule_refresh_minutes * 60, refresh_features),
        Job("evaluate-predictions", settings.schedule_evaluate_minutes * 60, evaluate),
        Job(
            "retrain-on-drift",
            settings.schedule_drift_check_hours * 3600,
            lambda: run_retraining_pipeline(force=False),
        ),
    ]


def run_scheduler() -> None:
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    jobs = build_jobs()
    logger.info("scheduler_started", jobs={j.name: j.interval_seconds for j in jobs})
    while not stop.is_set():
        run_due_jobs(jobs, time.monotonic())
        stop.wait(5.0)
    logger.info("scheduler_stopped")


if __name__ == "__main__":
    run_scheduler()
