from pydantic import BaseModel, Field, model_validator


class KlineSchema(BaseModel):
    """Validated 1-minute (or configured interval) OHLCV candlestick record."""

    symbol: str = Field(..., min_length=2, max_length=20)

    open_time: int = Field(..., gt=0, description="Candle open timestamp in UTC milliseconds")
    close_time: int = Field(..., gt=0, description="Candle close timestamp in UTC milliseconds")

    open_price: float = Field(..., gt=0)
    high_price: float = Field(..., gt=0)
    low_price: float = Field(..., gt=0)
    close_price: float = Field(..., gt=0)

    volume: float = Field(..., ge=0)
    trade_count: int = Field(..., ge=0)
    is_closed: bool

    @model_validator(mode="after")
    def validate_ohlcv_invariants(self) -> "KlineSchema":
        self.symbol = self.symbol.upper().strip()

        if self.close_time <= self.open_time:
            raise ValueError(
                f"close_time ({self.close_time}) must be greater than open_time ({self.open_time})"
            )

        max_oc = max(self.open_price, self.close_price)
        min_oc = min(self.open_price, self.close_price)
        if self.high_price < max_oc:
            raise ValueError(
                f"high_price ({self.high_price}) cannot be below max(open, close) ({max_oc})"
            )
        if self.low_price > min_oc:
            raise ValueError(
                f"low_price ({self.low_price}) cannot be above min(open, close) ({min_oc})"
            )
        if self.high_price < self.low_price:
            raise ValueError(
                f"high_price ({self.high_price}) cannot be less than low_price ({self.low_price})"
            )

        return self
