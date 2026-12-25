"""Best bid/ask bookTicker stream agent (v2 extension hook for L1 order-book imbalance)."""

from dataclasses import dataclass

from streaming.src.features.imbalance import compute_orderbook_imbalance


@dataclass(frozen=True)
class BookTickerEvent:
    symbol: str
    best_bid_price: float
    best_bid_qty: float
    best_ask_price: float
    best_ask_qty: float
    event_time: int


class BookTickerAgent:
    """Computes L1 spread and order-book imbalance from Binance bookTicker ticks."""

    def process(self, event: BookTickerEvent) -> dict[str, float]:
        mid = 0.5 * (event.best_bid_price + event.best_ask_price)
        spread_bps = (
            ((event.best_ask_price - event.best_bid_price) / mid) * 10_000.0
            if mid > 0
            else 0.0
        )
        return {
            "mid_price": mid,
            "spread_bps": spread_bps,
            "l1_imbalance": compute_orderbook_imbalance(
                event.best_bid_qty, event.best_ask_qty
            ),
        }
