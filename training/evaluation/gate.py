from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class GateResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)


def base_rate_log_loss(y_train: np.ndarray, y_test: np.ndarray) -> float:
    """Log loss of always predicting the training positive rate: the bar any model must clear."""
    p = float(np.clip(np.mean(y_train), 1e-6, 1 - 1e-6))
    y = np.asarray(y_test, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def evaluate_gate(
    test_metrics: dict[str, float],
    backtest_metrics: dict[str, float],
    baseline_log_loss: float,
    incumbent_log_loss: float | None = None,
    min_backtest_return: float | None = None,
) -> GateResult:
    """Decide whether a candidate may serve traffic. All log losses are on the same test fold."""
    log_loss = test_metrics["log_loss"]
    reasons: list[str] = []

    if test_metrics["roc_auc"] <= 0.5:
        reasons.append(f"roc_auc {test_metrics['roc_auc']:.4f} is no better than random")
    if log_loss >= baseline_log_loss:
        reasons.append(f"log_loss {log_loss:.6f} does not beat base rate {baseline_log_loss:.6f}")
    if incumbent_log_loss is not None and log_loss > incumbent_log_loss:
        reasons.append(f"log_loss {log_loss:.6f} is worse than incumbent {incumbent_log_loss:.6f}")
    total_return = backtest_metrics["bt_total_return"]
    if min_backtest_return is not None and total_return < min_backtest_return:
        reasons.append(f"backtest return {total_return:.4f} is below {min_backtest_return:.4f}")

    return GateResult(passed=not reasons, reasons=reasons)
