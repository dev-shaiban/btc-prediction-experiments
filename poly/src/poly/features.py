"""Deterministic price and flow features.

Every number here is computed in code from closed candles; the model is never
asked to do arithmetic on raw rows.  Returns are in basis points (1 bps = 0.01%)
so magnitudes stay readable at 5-minute scale.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .feeds_spot import Candle
from .stats import stdev

ATR_CANDLES = 14
RANGE_CANDLES = 20


def bps(value: float, reference: float) -> float | None:
    """`value` relative to `reference` in basis points."""
    if reference == 0:
        return None
    return (value / reference - 1.0) * 1e4


@dataclass(frozen=True)
class Features:
    ret_1m_bps: float | None
    ret_5m_bps: float | None
    ret_15m_bps: float | None
    ret_60m_bps: float | None
    atr14_5m_bps: float | None
    vol_per_min_bps: float | None
    taker_buy_ratio_last: float | None
    run_len: int | None
    range_pos20: float | None
    big_candle: bool | None
    dist_from_window_open_bps: float | None


def _return_over(candles_1m: Sequence[Candle], minutes: int) -> float | None:
    """Close-to-close return over `minutes` of 1-minute candles."""
    if len(candles_1m) < minutes + 1:
        return None
    return bps(candles_1m[-1].close, candles_1m[-1 - minutes].close)


def _atr_bps(candles: Sequence[Candle], period: int = ATR_CANDLES) -> float | None:
    if len(candles) < period + 1:
        return None
    true_ranges: list[float] = []
    for i in range(len(candles) - period, len(candles)):
        candle = candles[i]
        previous_close = candles[i - 1].close
        true_ranges.append(
            max(
                candle.high - candle.low,
                abs(candle.high - previous_close),
                abs(candle.low - previous_close),
            )
        )
    average = sum(true_ranges) / len(true_ranges)
    last_close = candles[-1].close
    if last_close == 0:
        return None
    return average / last_close * 1e4


def _vol_per_min_bps(candles_1m: Sequence[Candle], period: int = 15) -> float | None:
    """Standard deviation of 1-minute log returns, in bps per minute.

    Not annualised: at a 5-minute horizon the raw per-minute figure is the honest
    input, and annualising it would invite the model to overread its magnitude.
    """
    if len(candles_1m) < period + 1:
        return None
    returns = []
    for candle in candles_1m[-period:]:
        if candle.open > 0 and candle.close > 0:
            returns.append(math.log(candle.close / candle.open) * 1e4)
    sd = stdev(returns)
    return sd


def _run_len(candles: Sequence[Candle]) -> int | None:
    """Signed count of consecutive same-direction closed 5m candles."""
    if not candles:
        return None
    direction_up = candles[-1].is_up
    length = 0
    for candle in reversed(candles):
        if candle.is_up != direction_up:
            break
        length += 1
    return length if direction_up else -length


def _range_position(candles: Sequence[Candle], period: int = RANGE_CANDLES) -> float | None:
    """Where the last close sits inside the recent high-low range, 0..1."""
    window = candles[-period:]
    if len(window) < 2:
        return None
    highest = max(c.high for c in window)
    lowest = min(c.low for c in window)
    if highest == lowest:
        return None
    return (window[-1].close - lowest) / (highest - lowest)


def compute(
    *,
    candles_1m: Sequence[Candle],
    candles_5m: Sequence[Candle],
    window_open_price: float | None,
    last_price: float | None,
) -> Features:
    last_5m = candles_5m[-1] if candles_5m else None
    atr = _atr_bps(candles_5m) if candles_5m else None

    big_candle = None
    if last_5m is not None and atr:
        big_candle = abs(last_5m.ret_bps) > 2 * atr

    return Features(
        ret_1m_bps=_return_over(candles_1m, 1),
        ret_5m_bps=_return_over(candles_1m, 5),
        ret_15m_bps=_return_over(candles_1m, 15),
        ret_60m_bps=_return_over(candles_1m, 60),
        atr14_5m_bps=atr,
        vol_per_min_bps=_vol_per_min_bps(candles_1m),
        taker_buy_ratio_last=last_5m.taker_buy_ratio if last_5m else None,
        run_len=_run_len(candles_5m) if candles_5m else None,
        range_pos20=_range_position(candles_5m) if candles_5m else None,
        big_candle=big_candle,
        dist_from_window_open_bps=(
            bps(last_price, window_open_price)
            if last_price is not None and window_open_price
            else None
        ),
    )
