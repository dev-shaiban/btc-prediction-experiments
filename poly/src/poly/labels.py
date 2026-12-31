"""Realized outcome labels, computed the way the market settles.

The market resolves Up when the Chainlink BTC/USD 60-second TWAP at the end of the
window is greater than or equal to the price at the beginning of the window.  We
cannot read Chainlink's stream, so the label is built from Binance 1-second candles
using the same 60-second TWAP construction.

This is a proxy and it is treated as one: Binance is a major constituent of the
aggregate Chainlink prices, so the two agree almost always, but a window that closes
within a few dollars of its strike can resolve the other way.  That residual is why
near-strike windows are guarded rather than scored, and it is unmodelled label noise
in every number the backtest reports.
"""

from __future__ import annotations

from dataclasses import dataclass

from .feeds_spot import Candle, klines

TWAP_SECONDS = 60


@dataclass(frozen=True)
class Label:
    outcome: str | None
    twap_start: float | None
    twap_end: float | None
    distance_bps: float | None
    source: str

    @property
    def known(self) -> bool:
        return self.outcome is not None


def twap60(candles: list[Candle], end_ms: int) -> float | None:
    """Mean close of the 60 one-second candles ending at `end_ms`."""
    window_start = end_ms - TWAP_SECONDS * 1000
    closes = [c.close for c in candles if window_start <= c.open_time_ms < end_ms]
    if not closes:
        return None
    return sum(closes) / len(closes)


def label_from_candles(
    candles: list[Candle], window_start_ms: int, window_end_ms: int
) -> Label:
    start = twap60(candles, window_start_ms)
    end = twap60(candles, window_end_ms)
    if start is None or end is None or start == 0:
        return Label(None, start, end, None, "binance_1s")
    distance = (end / start - 1.0) * 1e4
    return Label(
        outcome="UP" if end >= start else "DOWN",
        twap_start=start,
        twap_end=end,
        distance_bps=distance,
        source="binance_1s",
    )


def fetch_label(
    symbol: str,
    window_start_ms: int,
    window_end_ms: int,
    *,
    timeout: float | None = None,
) -> Label:
    """Fetch the candles a window's label needs, in a single request.

    One window needs 360 seconds of 1-second candles: the 60 seconds before the start,
    the window itself, and enough slack for the closing TWAP.
    """
    candles = klines(
        symbol,
        "1s",
        limit=420,
        start_time_ms=window_start_ms - TWAP_SECONDS * 1000,
        end_time_ms=window_end_ms,
        timeout=timeout,
    )
    return label_from_candles(candles, window_start_ms, window_end_ms)
