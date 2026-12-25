from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from common.config import get_settings
from common.logging import configure_logging
from feature_store.src.sources import get_gold_kline_source

logger = configure_logging("monitoring.drift")


def compute_psi(
    bin_edges: list[float],
    expected_proportions: list[float],
    actual_values: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between reference bins and actual values."""
    vals = np.asarray(actual_values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0 or len(bin_edges) < 2:
        return 0.0

    edges = np.asarray(bin_edges, dtype=float).copy()
    edges[0] = -np.inf
    edges[-1] = np.inf

    actual_counts, _ = np.histogram(vals, bins=edges)
    actual_props = actual_counts / max(1, actual_counts.sum())
    expected = np.asarray(expected_proportions, dtype=float)

    n = min(len(expected), len(actual_props))
    exp_p = np.clip(expected[:n], eps, 1.0)
    act_p = np.clip(actual_props[:n], eps, 1.0)

    psi = float(np.sum((act_p - exp_p) * np.log(act_p / exp_p)))
    return round(max(0.0, psi), 6)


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

    for col, ref in reference_stats.items():
        if col not in current_df.columns:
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

        is_drifted = psi >= psi_threshold
        if is_drifted:
            drifted_features.append(col)

        feature_reports[col] = {
            "psi": psi,
            "ks_statistic": ks_stat,
            "ks_pvalue": ks_pvalue,
            "ks_significant": ks_pvalue < ks_alpha,
            "drifted": is_drifted,
            "ref_mean": round(float(ref.get("mean", 0.0)), 6),
            "cur_mean": round(float(np.mean(actual)), 6),
        }

    max_psi = round(max(psi_values), 6) if psi_values else 0.0
    mean_psi = round(float(np.mean(psi_values)), 6) if psi_values else 0.0
    # Flag overall drift if >= 20% of monitored features breach PSI or max PSI >= 1.5x threshold
    overall_drift = (
        len(drifted_features) >= max(1, int(0.2 * len(feature_reports)))
        if feature_reports
        else False
    ) or (max_psi >= psi_threshold * 1.5)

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
    recent_window_rows: int = 1440,
) -> dict[str, Any]:
    """Compare recent Gold feature window against training reference stats and persist JSON report."""
    settings = get_settings()
    sym = (symbol or settings.primary_symbol).upper()
    ref_path = (models_dir or settings.models_dir) / "xgboost" / "reference_stats.json"
    if not ref_path.exists():
        raise FileNotFoundError(
            f"Reference stats not found at {ref_path}. Run training first."
        )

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
