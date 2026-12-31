"""Binance spot market data.  Public endpoints, no API key.

Candle rows are positional; index meaning per Binance's klines documentation.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

from .http import get_json

BASE = "https://api.binance.com"


@dataclass(frozen=True)
class Candle:
    open_time_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time_ms: int
    quote_volume: float
    n_trades: int
    taker_buy_base: float
    taker_buy_quote: float

    @property
    def open_dt(self) -> datetime:
        return datetime.fromtimestamp(self.open_time_ms / 1000, tz=timezone.utc)

    @property
    def is_up(self) -> bool:
        return self.close >= self.open

    @property
    def ret_bps(self) -> float:
        if self.open == 0:
            return 0.0
        return (self.close / self.open - 1.0) * 1e4

    @property
    def taker_buy_ratio(self) -> float | None:
        """Share of volume that was buyer-initiated, or None when volume is zero."""
        if self.volume <= 0:
            return None
        return self.taker_buy_base / self.volume


def _to_candle(row: Sequence) -> Candle:
    return Candle(
        open_time_ms=int(row[0]),
        open=float(row[1]),
        high=float(row[2]),
        low=float(row[3]),
        close=float(row[4]),
        volume=float(row[5]),
        close_time_ms=int(row[6]),
        quote_volume=float(row[7]),
        n_trades=int(row[8]),
        taker_buy_base=float(row[9]),
        taker_buy_quote=float(row[10]),
    )


def klines(
    symbol: str,
    interval: str,
    *,
    limit: int = 120,
    start_time_ms: int | None = None,
    end_time_ms: int | None = None,
    timeout: float | None = None,
) -> list[Candle]:
    params: dict[str, object] = {"symbol": symbol, "interval": interval, "limit": limit}
    if start_time_ms is not None:
        params["startTime"] = start_time_ms
    if end_time_ms is not None:
        params["endTime"] = end_time_ms
    rows = get_json(f"{BASE}/api/v3/klines", params=params, timeout=timeout)
    return [_to_candle(row) for row in rows]


def server_time_ms(timeout: float | None = None) -> int:
    data = get_json(f"{BASE}/api/v3/time", timeout=timeout)
    return int(data["serverTime"])


def server_time_offset_ms(timeout: float | None = None) -> float:
    """Binance clock minus local clock, in milliseconds.

    Positive means the local clock is behind.  The scheduler corrects with this so
    a drifting machine clock cannot make it evaluate the wrong window.
    """
    before = time.time() * 1000
    server = server_time_ms(timeout=timeout)
    after = time.time() * 1000
    local_midpoint = (before + after) / 2
    return server - local_midpoint
