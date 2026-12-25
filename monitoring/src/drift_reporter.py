from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from common.config import get_settings
from common.logging import configure_logging
from common.stats import CALENDAR_FEATURES, DRIFT_WINDOW_ROWS, compute_psi
from feature_store.src.sources import get_gold_kline_source

logger = configure_logging("monitoring.drift")


# How far beyond the training-period range the mean absolute value may move
MAGNITUDE_TOLERANCE = 1.5


def _magnitude_breached(values: np.ndarray, magnitude_range: list[float] | None) -> bool:
    """Catch shifts past the outermost PSI bin, where PSI no longer grows with distance."""
    if not magnitude_range:
        return False
    low, high = magnitude_range
    magnitude = float(np.mean(np.abs(values)))
    return magnitude > high * MAGNITUDE_TOLERANCE or magnitude < low / MAGNITUDE_TOLERANCE


def evaluate_feature_drift(
    reference_stats: dict[str, dict[str, Any]],
    current_df: pd.DataFrame,
    psi_threshold: float = 0.25,
    ks_alpha: float = 0.01,
) -> dict[str, Any]:
    """Evaluate PSI and two-sample KS drift for each feature column."""
    feature_reports: dict[str, dict[str, Any]] = {}
    drifted_features: list[str] = []
    psi_values: list[float] = []
    psi_ratios: list[float] = []
    magnitude_breaches = 0

    for col, ref in reference_stats.items():
        if col not in current_df.columns or col in CALENDAR_FEATURES:
            continue
        actual = current_df[col].dropna().to_numpy(dtype=float)
        if len(actual) < 10:
            continue

        psi = compute_psi(ref["bin_edges"], ref["bin_proportions"], actual)
        psi_values.append(psi)

        ref_sample = np.asarray(ref.get("sample", []), dtype=float)
        if len(ref_sample) >= 10:
            ks_res = ks_2samp(ref_sample, actual)
            ks_stat = round(float(ks_res.statistic), 6)
            ks_pvalue = round(float(ks_res.pvalue), 6)
        else:
            ks_stat, ks_pvalue = 0.0, 1.0

        # A single day never matches a multi-month reference exactly, so the limit is what
        # days inside the training period themselves scored
        limit = max(psi_threshold, float(ref.get("psi_baseline", 0.0)))
        psi_ratios.append(psi / limit)
        out_of_range = _magnitude_breached(actual, ref.get("magnitude_range"))
        magnitude_breaches += out_of_range
        is_drifted = psi >= limit or out_of_range
        if is_drifted:
            drifted_features.append(col)

        feature_reports[col] = {
            "psi": psi,
            "psi_limit": round(limit, 6),
            "ks_statistic": ks_stat,
            "ks_pvalue": ks_pvalue,
            "ks_significant": ks_pvalue < ks_alpha,
            "magnitude_out_of_range": out_of_range,
            "drifted": is_drifted,
            "ref_mean": round(float(ref.get("mean", 0.0)), 6),
            "cur_mean": round(float(np.mean(actual)), 6),
        }

    max_psi = round(max(psi_values), 6) if psi_values else 0.0
    mean_psi = round(float(np.mean(psi_values)), 6) if psi_values else 0.0
    # Overall drift: >= 20% of features drifted, any PSI >= 1.5x its limit, or a magnitude breach
    overall_drift = (
        (
            len(drifted_features) >= max(1, int(0.2 * len(feature_reports)))
            if feature_reports
            else False
        )
        or max(psi_ratios, default=0.0) >= 1.5
        or magnitude_breaches > 0
    )

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_size": len(current_df),
        "psi_threshold": psi_threshold,
        "ks_alpha": ks_alpha,
        "monitored_feature_count": len(feature_reports),
        "drifted_feature_count": len(drifted_features),
        "drifted_features": drifted_features,
        "max_psi": max_psi,
        "mean_psi": mean_psi,
        "overall_drift_detected": overall_drift,
        "features": feature_reports,
    }


def generate_drift_report(
    symbol: str | None = None,
    gold_dir: Path | None = None,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    recent_window_rows: int = DRIFT_WINDOW_ROWS,
) -> dict[str, Any]:
    """Compare recent Gold feature window against training reference stats and persist JSON report."""
    settings = get_settings()
    sym = (symbol or settings.primary_symbol).upper()
    ref_path = (models_dir or settings.models_dir) / "xgboost" / "reference_stats.json"
    if not ref_path.exists():
        raise FileNotFoundError(f"Reference stats not found at {ref_path}. Run training first.")

    reference_stats = json.loads(ref_path.read_text(encoding="utf-8"))
    source = get_gold_kline_source(gold_dir=gold_dir)
    df = source.load_historical_features(sym)
    recent_df = df.tail(recent_window_rows)

    report = evaluate_feature_drift(
        reference_stats=reference_stats,
        current_df=recent_df,
        psi_threshold=settings.drift_psi_threshold,
        ks_alpha=settings.drift_ks_alpha,
    )
    report["symbol"] = sym

    out_dir = reports_dir or settings.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"drift_{sym.lower()}_latest.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info(
        "drift_report_generated",
        symbol=sym,
        max_psi=report["max_psi"],
        drifted_features=report["drifted_feature_count"],
        overall_drift=report["overall_drift_detected"],
        output=str(out_path),
    )
    return report


if __name__ == "__main__":
    generate_drift_report()
