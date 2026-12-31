"""The pre-registered entry rule: slow trend bias, Donchian breakout, ATR floor.

No model is involved, so this is the baseline every model is compared with.  It is small
on purpose: every added condition is one more thing that can be fitted to noise.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .features import FeatureSeries
from .feeds.klines import Candle

LONG = "LONG"
SHORT = "SHORT"


@dataclass(frozen=True)
class Candidate:
    """An entry signal, in the terms the risk layer needs."""

    direction: str
    signal_index: int
    atr: float
    reason: str


def generate_candidates(
    *,
    bars: Sequence[Candle],
    features: FeatureSeries,
    rules,
) -> dict[int, Candidate]:
    """Signal-bar index -> candidate.  Uses only data available at that bar's close."""
    out: dict[int, Candidate] = {}
    for index, bar in enumerate(bars):
        atr_value = features.atr_1h[index]
        bias = features.bias_4h[index]
        high = features.donchian_high[index]
        low = features.donchian_low[index]
        if atr_value is None or bias is None or high is None or low is None:
            continue

        close = bar.close
        if not close:
            continue
        # Volatility floor: below this the round-trip fee is a material fraction of the
        # risk, and a 1.5xATR stop sits inside ordinary noise.
        if atr_value / close < rules.min_atr_pct:
            continue

        if bias == LONG and close > high:
            out[index] = Candidate(
                direction=LONG,
                signal_index=index,
                atr=atr_value,
                reason="donchian_breakout_up_with_4h_long_bias",
            )
        elif bias == SHORT and close < low:
            out[index] = Candidate(
                direction=SHORT,
                signal_index=index,
                atr=atr_value,
                reason="donchian_breakout_down_with_4h_short_bias",
            )
    return out
