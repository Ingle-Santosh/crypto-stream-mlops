from pathlib import Path
import sys
from typing import Any

from common.config import get_settings
from common.logging import configure_logging
from common.stats import DRIFT_WINDOW_ROWS
from monitoring.src.drift_reporter import generate_drift_report

logger = configure_logging("orchestration.drift_monitor")


def run_drift_monitor(
    symbol: str | None = None,
    gold_dir: Path | None = None,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    recent_window_rows: int = DRIFT_WINDOW_ROWS,
) -> dict[str, Any]:
    """Run scheduled feature drift inspection and return the drift report."""
    sym = (symbol or get_settings().primary_symbol).upper()
    report = generate_drift_report(
        symbol=sym,
        gold_dir=gold_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        recent_window_rows=recent_window_rows,
    )
    if report["overall_drift_detected"]:
        logger.warning(
            "drift_threshold_breached_retraining_recommended",
            symbol=sym,
            max_psi=report["max_psi"],
            drifted_features=report["drifted_features"],
        )
    else:
        logger.info("drift_within_bounds", symbol=sym, max_psi=report["max_psi"])
    return report


if __name__ == "__main__":
    result = run_drift_monitor()
    sys.exit(2 if result["overall_drift_detected"] else 0)
