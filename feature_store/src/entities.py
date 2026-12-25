from dataclasses import dataclass


@dataclass(frozen=True)
class Entity:
    """Feature Store entity definition."""

    name: str
    join_key: str
    value_type: str = "STRING"
    description: str = ""


SYMBOL_ENTITY = Entity(
    name="crypto_symbol",
    join_key="symbol",
    value_type="STRING",
    description="Spot trading pair symbol (e.g., BTCUSDT)",
)
