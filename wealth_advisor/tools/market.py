"""JSON-backed market context tool."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from wealth_advisor.errors import MarketDataUnavailable
from wealth_advisor.models import MarketSnapshot


class JsonMarketTool:
    """Reads from data/market_context.json."""

    name = "market"

    def __init__(self, market_file: Path = Path("data/market_context.json")) -> None:
        self.market_file = Path(market_file)

    def get_context(self, asof: datetime | None = None) -> MarketSnapshot:
        if not self.market_file.exists():
            raise MarketDataUnavailable(f"market data file missing: {self.market_file}")
        try:
            raw = json.loads(self.market_file.read_text())
            return MarketSnapshot(**raw)
        except (json.JSONDecodeError, ValueError) as e:
            raise MarketDataUnavailable(f"market data corrupt: {e}") from e
