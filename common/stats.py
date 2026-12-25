"""Statistics shared by training (reference building) and monitoring (drift checks)."""

import numpy as np

# Rows compared against the reference in one drift check: one day of 1m candles
DRIFT_WINDOW_ROWS = 1440

# Deterministic functions of the clock: any window shorter than a week always "drifts"
CALENDAR_FEATURES = frozenset({"hour_sin", "hour_cos", "dow_sin", "dow_cos"})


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
