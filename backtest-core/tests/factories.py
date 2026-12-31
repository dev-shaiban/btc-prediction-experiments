"""Builders shared by the tests."""

from __future__ import annotations

from pathlib import Path

from backtest_core.config import PERP, BacktestSettings, Instrument, Rules
from backtest_core.features import build_feature_series
from backtest_core.feeds.funding import FundingPoint, FundingSchedule
from backtest_core.feeds.klines import Candle
from backtest_core.history import History

HOUR_MS = 3_600_000
FOUR_HOUR_MS = 14_400_000
# 2026-10-06T12:00:00Z, aligned to both the hour and the 4-hour boundary.
BASE_TS = 1_791_288_000_000


def make_candle(
    index: int,
    *,
    interval_ms: int = HOUR_MS,
    open_: float = 100.0,
    close: float | None = None,
    high: float | None = None,
    low: float | None = None,
) -> Candle:
    close = open_ if close is None else close
    open_time = BASE_TS + index * interval_ms
    return Candle(
        open_time_ms=open_time,
        open=open_,
        high=max(open_, close) + 0.5 if high is None else high,
        low=min(open_, close) - 0.5 if low is None else low,
        close=close,
        volume=10.0,
        close_time_ms=open_time + interval_ms - 1,
    )


def flat_bars(count: int, *, interval_ms: int = HOUR_MS, price: float = 100.0) -> list[Candle]:
    return [make_candle(index, interval_ms=interval_ms, open_=price) for index in range(count)]


def minute(hour_open_ms: int, offset_min: int, open_: float, high: float, low: float, close: float):
    return (hour_open_ms + offset_min * 60_000, open_, high, low, close)


def make_rules(**overrides) -> Rules:
    return Rules(**overrides)


def make_settings(
    *, instrument: Instrument = PERP, slippage_bps: float = 0.0, tp_as_maker: bool = True, **rules
) -> BacktestSettings:
    return BacktestSettings(**settings_fields(instrument, slippage_bps, tp_as_maker, **rules))


def settings_fields(
    instrument: Instrument = PERP, slippage_bps: float = 0.0, tp_as_maker: bool = True, **rules
) -> dict:
    return {
        "instrument": instrument,
        "symbol": "BTCUSDT",
        "rules": make_rules(**rules),
        "risk_pct": 0.01,
        "max_leverage": 3.0,
        "market_slippage_bps": slippage_bps,
        "taker_bps": 4.0,
        "maker_bps": 2.0,
        "tp_as_maker": tp_as_maker,
        "workers": 1,
        "http_timeout_s": 5.0,
        "data_cache_dir": Path("unused"),
    }


def make_funding(rates: dict[int, float]) -> FundingSchedule:
    """FundingSchedule from {hours_from_base: rate}."""
    return FundingSchedule(
        [FundingPoint(BASE_TS + hours * HOUR_MS, rate) for hours, rate in rates.items()]
    )


def make_history(
    bars: list[Candle], bias_bars: list[Candle], *, funding: FundingSchedule | None = None
) -> History:
    return History(
        interval="1h",
        bars=bars,
        bias_bars=bias_bars,
        funding=funding or make_funding({}),
        features=build_feature_series(bars, bias_bars, rules=make_rules()),
        candidates={},
    )
