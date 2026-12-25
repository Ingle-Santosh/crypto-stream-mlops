import numpy as np


def run_backtest(
    y_prob: np.ndarray,
    forward_returns: np.ndarray,
    long_threshold: float = 0.52,
    short_threshold: float = 0.48,
    fee_bps: float = 4.0,
    slippage_bps: float = 2.0,
    horizon_minutes: int = 5,
) -> dict[str, float]:
    """Non-overlapping walk-forward strategy backtest accounting for fees & slippage.

    Evaluates decisions at non-overlapping `horizon_minutes` intervals so forward
    returns are never double-counted.
    """
    probs = np.asarray(y_prob, dtype=float)
    rets = np.asarray(forward_returns, dtype=float)
    if len(probs) != len(rets) or len(probs) == 0:
        raise ValueError("y_prob and forward_returns must be non-empty arrays of equal length")

    step = max(1, int(horizon_minutes))
    sampled_probs = probs[::step]
    sampled_rets = rets[::step]

    positions = np.zeros_like(sampled_probs)
    positions[sampled_probs >= long_threshold] = 1.0
    positions[sampled_probs <= short_threshold] = -1.0

    # Round-trip cost applied whenever position changes
    prev_positions = np.concatenate(([0.0], positions[:-1]))
    turnover = np.abs(positions - prev_positions)
    cost_rate = (fee_bps + slippage_bps) / 10_000.0
    net_returns = positions * sampled_rets - turnover * cost_rate

    equity = np.exp(np.cumsum(net_returns))
    running_peak = np.maximum.accumulate(equity)
    drawdowns = (equity / np.where(running_peak == 0, 1.0, running_peak)) - 1.0
    max_drawdown = float(np.min(drawdowns)) if len(drawdowns) else 0.0

    periods_per_year = (365.0 * 24.0 * 60.0) / step
    mean_ret = float(np.mean(net_returns))
    std_ret = float(np.std(net_returns, ddof=1)) if len(net_returns) > 1 else 0.0
    sharpe = (mean_ret / std_ret) * np.sqrt(periods_per_year) if std_ret > 1e-12 else 0.0

    downside = net_returns[net_returns < 0.0]
    downside_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else 0.0
    sortino = (mean_ret / downside_std) * np.sqrt(periods_per_year) if downside_std > 1e-12 else 0.0

    active_mask = positions != 0.0
    active_returns = net_returns[active_mask]
    num_trades = int(np.sum(turnover > 0.0))
    win_rate = float(np.mean(active_returns > 0.0)) if len(active_returns) else 0.0

    gross_profit = float(np.sum(active_returns[active_returns > 0.0]))
    gross_loss = float(np.abs(np.sum(active_returns[active_returns < 0.0])))
    profit_factor = (
        gross_profit / gross_loss if gross_loss > 1e-12 else (1.0 if gross_profit > 0 else 0.0)
    )

    return {
        "bt_total_return": round(float(equity[-1] - 1.0), 6),
        "bt_buy_hold_return": round(float(np.exp(np.sum(sampled_rets)) - 1.0), 6),
        "bt_sharpe": round(float(sharpe), 4),
        "bt_sortino": round(float(sortino), 4),
        "bt_max_drawdown": round(float(max_drawdown), 6),
        "bt_win_rate": round(float(win_rate), 4),
        "bt_profit_factor": round(float(profit_factor), 4),
        "bt_num_trades": float(num_trades),
        "bt_avg_trade_return": round(
            float(np.mean(active_returns)) if len(active_returns) else 0.0, 6
        ),
    }
