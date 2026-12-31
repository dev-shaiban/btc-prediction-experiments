"""Regime classification from closed candles plus the clocks.

Two properties this module deliberately has:

1. **Purity.** The volatility latch is recomputed from candle history on every
   evaluation rather than held as mutable process state.  A restart mid-cooldown
   therefore cannot silently drop the latch, and the backtest cannot disagree with
   the live loop about what the regime was.

2. **Latched cooldown.** A shock latches VOL_SPIKE for `cooldown_windows` windows
   *after* the spike window (three windows affected in total by default).  Clearing
   the moment the z-score normalises would hand the model an "everything is
   normal" state one candle after a cascade -- exactly the wrong moment to
   re-enable trading.

The shock statistic takes the largest of three z-scores (absolute return, volume,
high-low range) because any one of them alone is a footprint of an event, and the
cooldown latch is what pays for that extra sensitivity.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

from .calendar import CalendarStatus
from .config import Settings
from .feeds_spot import Candle
from .stats import zscore

BASELINE_CANDLES = 20

# Priority order when several regime conditions hold at once.
_PRIORITY = ("EVENT", "VOL_SPIKE", "SESSION_BOUNDARY")


class CandleComponents(NamedTuple):
    ret_z: float | None
    vol_z: float | None
    range_z: float | None
    shock_z: float | None


@dataclass(frozen=True)
class ShockPoint:
    index: int
    components: CandleComponents
    is_shock: bool
    latched_until: int  # highest window index still latched; -1 when none


@dataclass(frozen=True)
class Regime:
    label: str
    flags: tuple[str, ...]
    latched: bool
    initial_spike: bool
    windows_since_shock: int | None
    last_closed: CandleComponents
    detail: dict[str, object]


class _Series(NamedTuple):
    """Precomputed per-candle series, so the walk is a single pass."""

    ret: list[float]
    vol: list[float]
    range: list[float]

    def at(
        self, index: int, baseline: int, min_abs_ret_bps: float = 0.0
    ) -> CandleComponents:
        if index < baseline:
            return CandleComponents(None, None, None, None)
        start = index - baseline
        # A return z-score is relative to the recent baseline, so in a dead market a
        # 2 bps move can look like a 4-sigma event.  The absolute floor keeps that
        # from latching a shock regime on noise.
        ret_move_bps = abs(self.ret[index]) * 1e4
        ret_z = (
            zscore(self.ret[index], self.ret[start:index])
            if ret_move_bps >= min_abs_ret_bps
            else None
        )
        vol_z = zscore(self.vol[index], self.vol[start:index])
        range_z = zscore(self.range[index], self.range[start:index])
        available = [z for z in (ret_z, vol_z, range_z) if z is not None]
        return CandleComponents(
            ret_z, vol_z, range_z, max(available) if available else None
        )


def _build_series(candles: Sequence[Candle]) -> _Series:
    returns = [0.0] * len(candles)
    for i in range(1, len(candles)):
        previous, current = candles[i - 1].close, candles[i].close
        if previous > 0 and current > 0:
            returns[i] = abs(math.log(current / previous))
    volumes = [c.volume for c in candles]
    ranges = [(c.high - c.low) / c.close if c.close > 0 else 0.0 for c in candles]
    return _Series(returns, volumes, ranges)


def shock_series(
    candles: Sequence[Candle],
    *,
    baseline: int = BASELINE_CANDLES,
    on_z: float,
    clear_z: float,
    clear_enabled: bool,
    cooldown_windows: int,
    min_abs_ret_bps: float = 0.0,
) -> list[ShockPoint]:
    """Walk the candles, latching a shock for `cooldown_windows` windows after it.

    Note that a violent *reversal* is itself a footprint, so a spike followed by a
    sharp reversion chains the latch and extends the affected stretch.  That is
    intended: a spike-and-revert is a more dangerous regime than a spike alone.
    """
    series = _build_series(candles)
    points: list[ShockPoint] = []
    latched_until = -1
    for i in range(len(candles)):
        components = series.at(i, baseline, min_abs_ret_bps)
        shock_z = components.shock_z
        is_shock = shock_z is not None and shock_z >= on_z
        if is_shock:
            latched_until = max(latched_until, i + cooldown_windows)
        elif (
            clear_enabled
            and latched_until >= i
            and shock_z is not None
            and shock_z <= clear_z
        ):
            # Optional early decay: the surge has normalised, stop latching.
            latched_until = i - 1
        points.append(ShockPoint(i, components, is_shock, latched_until))
    return points


def classify(
    *,
    candles_5m: Sequence[Candle],
    calendar_status: CalendarStatus,
    settings: Settings,
) -> Regime:
    """Classify the window that starts immediately after the last closed candle."""
    points = shock_series(
        candles_5m,
        baseline=BASELINE_CANDLES,
        on_z=settings.latch_on_z,
        clear_z=settings.latch_clear_z,
        clear_enabled=settings.latch_clear_enabled,
        cooldown_windows=settings.cooldown_windows,
        min_abs_ret_bps=settings.shock_floor_bps,
    )
    next_window = len(candles_5m)
    # The latch is a running value, so the final point is authoritative -- taking the
    # max across all points would let an expired or early-cleared latch linger forever.
    latched_until = points[-1].latched_until if points else -1
    latched = latched_until >= next_window

    last_shock = max((p.index for p in points if p.is_shock), default=-1)
    windows_since = (next_window - 1 - last_shock) if last_shock >= 0 else None

    last_closed = points[-1].components if points else CandleComponents(None, None, None, None)

    flags: list[str] = []
    if latched:
        flags.append("VOL_SPIKE")
    if calendar_status.session_boundary:
        flags.append("SESSION_BOUNDARY")
    if calendar_status.active_event:
        flags.append("EVENT")

    label = next((name for name in _PRIORITY if name in flags), "NORMAL")

    return Regime(
        label=label,
        flags=tuple(flags),
        latched=latched,
        initial_spike=bool(latched and windows_since == 0),
        # Reported whenever a shock exists in the walk, latched or expired, so the
        # journal can separate "initial spike" from "lingering cooldown" windows.
        windows_since_shock=windows_since,
        last_closed=last_closed,
        detail={
            "session": calendar_status.session,
            "minutes_to_session": calendar_status.minutes_to_session,
            "minutes_since_session": calendar_status.minutes_since_session,
            "active_event": calendar_status.active_event,
            "minutes_since_event": calendar_status.minutes_since_event,
            "cooldown_windows": settings.cooldown_windows,
            "latch_on_z": settings.latch_on_z,
            "shock_floor_bps": settings.shock_floor_bps,
            "latched_until_window": latched_until if latched else None,
        },
    )
