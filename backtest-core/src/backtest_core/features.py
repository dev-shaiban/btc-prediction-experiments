"""Indicator calculations, all strictly causal.

Every function returns a list parallel to its input where index `i` uses only bars
`0..i`.  That is the whole contract, and it is what makes the no-lookahead test possible:
the Donchian channel at index `i` is the extreme of the *prior* N bars, so a breakout is
`close[i]` against a level that was already known.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .feeds.klines import Candle


def ema(values: Sequence[float], period: int) -> list[float | None]:
    """Exponential moving average, seeded with a simple mean of the first `period`."""
    out: list[float | None] = [None] * len(values)
    if period <= 0 or len(values) < period:
        return out
    alpha = 2.0 / (period + 1.0)
    seed = sum(values[:period]) / period
    out[period - 1] = seed
    previous = seed
    for index in range(period, len(values)):
        previous = alpha * values[index] + (1 - alpha) * previous
        out[index] = previous
    return out


def true_range(candle: Candle, previous_close: float | None) -> float:
    if previous_close is None:
        return candle.high - candle.low
    return max(
        candle.high - candle.low,
        abs(candle.high - previous_close),
        abs(candle.low - previous_close),
    )


def atr(candles: Sequence[Candle], period: int) -> list[float | None]:
    """Wilder-style average true range.

    Wilder smoothing rather than a simple mean, because a simple mean of true ranges
    makes the stop distance jump when a large bar leaves the window.
    """
    out: list[float | None] = [None] * len(candles)
    if period <= 0 or len(candles) < period:
        return out
    ranges: list[float] = []
    for index, candle in enumerate(candles):
        previous_close = candles[index - 1].close if index > 0 else None
        ranges.append(true_range(candle, previous_close))

    seed = sum(ranges[:period]) / period
    out[period - 1] = seed
    previous = seed
    for index in range(period, len(candles)):
        previous = (previous * (period - 1) + ranges[index]) / period
        out[index] = previous
    return out


def donchian(
    candles: Sequence[Candle], period: int
) -> tuple[list[float | None], list[float | None]]:
    """Highest high and lowest low of the *prior* `period` bars, excluding the current.

    Excluding the current bar is deliberate: a breakout must be measured against a level
    that existed before the bar being tested, otherwise the level moves with the price
    and the signal is meaningless.
    """
    highs: list[float | None] = [None] * len(candles)
    lows: list[float | None] = [None] * len(candles)
    for index in range(period, len(candles)):
        window = candles[index - period : index]
        highs[index] = max(candle.high for candle in window)
        lows[index] = min(candle.low for candle in window)
    return highs, lows


def efficiency_ratio(closes: Sequence[float], period: int) -> list[float | None]:
    """Net move divided by total path length over `period` bars, in [0, 1].

    Near 1 means price travelled in one direction (trend); near 0 means it went nowhere
    the long way round (chop).  Used as context, not as an entry condition.
    """
    out: list[float | None] = [None] * len(closes)
    for index in range(period, len(closes)):
        net = abs(closes[index] - closes[index - period])
        path = sum(abs(closes[i] - closes[i - 1]) for i in range(index - period + 1, index + 1))
        out[index] = net / path if path > 0 else None
    return out


@dataclass(frozen=True)
class FeatureSeries:
    """Per-1H-bar features.  Index i uses only bars 0..i."""

    atr_1h: list[float | None]
    donchian_high: list[float | None]
    donchian_low: list[float | None]
    efficiency_1h: list[float | None]
    bias_4h: list[str | None]
    # (ema_fast - ema_slow) / close on the most recent *closed* 4H bar, as a fraction.
    ema_spread_4h: list[float | None]


def _bias(fast: float | None, slow: float | None, close: float) -> str | None:
    if fast is None or slow is None:
        return None
    if fast > slow and close > slow:
        return "LONG"
    if fast < slow and close < slow:
        return "SHORT"
    return "NEUTRAL"


def build_feature_series(
    bars_1h: Sequence[Candle],
    bars_4h: Sequence[Candle],
    *,
    rules,
) -> FeatureSeries:
    """Compute the 1H features and project the 4H bias onto each 1H bar.

    The projection is a merge on close time: a 1H bar may only use 4H bars that had
    already closed when it closed.  Using the 4H bar currently forming would leak the
    future into every bar of that 4-hour period.
    """
    closes_1h = [bar.close for bar in bars_1h]
    atr_1h = atr(bars_1h, rules.atr_period)
    donchian_high, donchian_low = donchian(bars_1h, rules.donchian_1h)
    efficiency_1h = efficiency_ratio(closes_1h, rules.donchian_1h)

    closes_4h = [bar.close for bar in bars_4h]
    ema_fast_4h = ema(closes_4h, rules.ema_fast_4h)
    ema_slow_4h = ema(closes_4h, rules.ema_slow_4h)
    bias_4h_closed = [
        _bias(ema_fast_4h[i], ema_slow_4h[i], closes_4h[i]) for i in range(len(bars_4h))
    ]

    spread_4h_closed = [
        (
            (ema_fast_4h[i] - ema_slow_4h[i]) / closes_4h[i]
            if ema_fast_4h[i] is not None and ema_slow_4h[i] is not None and closes_4h[i]
            else None
        )
        for i in range(len(bars_4h))
    ]

    # Walk both series in time order, carrying the most recent *closed* 4H readings
    # forward.  A 1H bar may not see a 4H bar that had not closed when it closed.
    bias_1h: list[str | None] = [None] * len(bars_1h)
    spread_1h: list[float | None] = [None] * len(bars_1h)
    cursor = 0
    current: str | None = None
    current_spread: float | None = None
    for index, bar in enumerate(bars_1h):
        while cursor < len(bars_4h) and bars_4h[cursor].close_time_ms <= bar.close_time_ms:
            current = bias_4h_closed[cursor]
            current_spread = spread_4h_closed[cursor]
            cursor += 1
        bias_1h[index] = current
        spread_1h[index] = current_spread

    return FeatureSeries(
        atr_1h=atr_1h,
        donchian_high=donchian_high,
        donchian_low=donchian_low,
        efficiency_1h=efficiency_1h,
        bias_4h=bias_1h,
        ema_spread_4h=spread_1h,
    )
