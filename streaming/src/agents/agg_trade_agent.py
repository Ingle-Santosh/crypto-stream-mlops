"""Aggregated trade stream agent (v2 extension hook for tick-level order flow)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AggTradeEvent:
    symbol: str
    trade_id: int
    price: float
    quantity: float
    trade_time: int
    is_buyer_maker: bool


class AggTradeAgent:
    """Maintains rolling signed trade volume for v2 tick microstructure features."""

    def __init__(self) -> None:
        self.buy_volume: dict[str, float] = {}
        self.sell_volume: dict[str, float] = {}

    def process(self, event: AggTradeEvent) -> dict[str, float]:
        sym = event.symbol.upper()
        if event.is_buyer_maker:
            self.sell_volume[sym] = self.sell_volume.get(sym, 0.0) + event.quantity
        else:
            self.buy_volume[sym] = self.buy_volume.get(sym, 0.0) + event.quantity

        buy = self.buy_volume.get(sym, 0.0)
        sell = self.sell_volume.get(sym, 0.0)
        total = buy + sell
        return {
            "buy_volume": buy,
            "sell_volume": sell,
            "trade_imbalance": (buy - sell) / total if total > 0 else 0.0,
        }
