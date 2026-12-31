"""Shared test factories."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

from poly.feeds_spot import Candle

BASE_TS = int(datetime(2026, 10, 5, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)


def make_candle(
    index: int,
    *,
    open_: float = 100.0,
    close: float | None = None,
    high: float | None = None,
    low: float | None = None,
    volume: float = 10.0,
    interval_ms: int = 300_000,
    taker_buy_ratio: float = 0.5,
) -> Candle:
    """A 5m candle at `index` intervals from BASE_TS."""
    close = open_ if close is None else close
    high = max(open_, close) + 0.05 if high is None else high
    low = min(open_, close) - 0.05 if low is None else low
    open_time = BASE_TS + index * interval_ms
    return Candle(
        open_time_ms=open_time,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        close_time_ms=open_time + interval_ms - 1,
        quote_volume=volume * close,
        n_trades=int(volume * 10),
        taker_buy_base=volume * taker_buy_ratio,
        taker_buy_quote=volume * taker_buy_ratio * close,
    )


def quiet_baseline(count: int, *, start_index: int = 0) -> list[Candle]:
    """Candles with just enough wiggle that z-scores are defined."""
    candles = []
    for i in range(count):
        up = i % 2 == 0
        candles.append(
            make_candle(
                start_index + i,
                open_=100.0,
                close=100.05 if up else 99.95,
                high=100.10 if up else 100.0,
                low=99.90 if up else 99.95,
                volume=10.0 if up else 9.5,
            )
        )
    return candles


def spike_candle(index: int, *, close: float = 101.0, volume: float = 100.0) -> Candle:
    return make_candle(
        index,
        open_=100.0,
        close=close,
        high=close + 0.2,
        low=99.9,
        volume=volume,
    )


def volume_spike_candle(index: int, *, volume: float = 100.0, price: float = 100.0) -> Candle:
    """A volume-only shock, with no meaningful price move.

    Used to isolate latch behaviour: a price spike moves the rolling baseline, and a
    sharp reversion is itself a footprint, so both would chain the latch.
    """
    return make_candle(
        index,
        open_=price,
        close=price,
        high=price + 0.01,
        low=price - 0.01,
        volume=volume,
    )


def volume_spike_after(candles: list[Candle], *, volume: float = 100.0) -> list[Candle]:
    """Append a volume shock whose close matches the previous candle.

    Matching the previous close keeps the return component at zero, so the shock
    registers on volume alone -- which is what the latch tests need to isolate.
    """
    previous_close = candles[-1].close
    return candles + [
        volume_spike_candle(len(candles), volume=volume, price=previous_close)
    ]


def utc(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


def minutes_later(moment: datetime, minutes: float) -> datetime:
    return moment + timedelta(minutes=minutes)


# --- Window context factories -------------------------------------------------
# Built through the real dataclasses rather than stand-ins, so a change to what the
# decision rule reads shows up as a test failure instead of passing silently.


def make_features(**overrides):
    from poly.features import Features

    base = dict(
        ret_1m_bps=1.0,
        ret_5m_bps=2.0,
        ret_15m_bps=3.0,
        ret_60m_bps=4.0,
        atr14_5m_bps=6.0,
        vol_per_min_bps=1.5,
        taker_buy_ratio_last=0.55,
        run_len=1,
        range_pos20=0.5,
        big_candle=False,
        dist_from_window_open_bps=0.0,
    )
    base.update(overrides)
    return Features(**base)


def make_calendar(**overrides):
    from poly.calendar import CalendarStatus

    base = dict(
        session=None,
        minutes_to_session=None,
        minutes_since_session=None,
        session_boundary=False,
        active_event=None,
        minutes_since_event=None,
        minutes_to_event=None,
        events_today=(),
        events_seeded=False,
    )
    base.update(overrides)
    return CalendarStatus(**base)


def make_regime(**overrides):
    from poly.regime import CandleComponents, Regime

    base = dict(
        label="NORMAL",
        flags=(),
        latched=False,
        initial_spike=False,
        windows_since_shock=None,
        last_closed=CandleComponents(None, None, None, None),
        detail={},
    )
    base.update(overrides)
    return Regime(**base)


def make_market(**overrides):
    from poly.polymarket import PolymarketMarket, Side

    base = dict(
        slug="btc-updown-5m-1791315000",
        question="Bitcoin Up or Down - October 6, 3:30PM-3:35PM ET",
        resolution_rule="Up if the TWAP at the end is >= the price at the start.",
        start_utc=utc(2026, 10, 6, 19, 30),
        end_utc=utc(2026, 10, 6, 19, 35),
        accepting_orders=True,
        up_token_id="111",
        down_token_id="222",
        up=Side(bid=0.555, ask=0.57, mid=0.5625, depth_usd=1000.0),
        down=Side(bid=0.41, ask=0.43, mid=0.42, depth_usd=1000.0),
        book_ts_ms=int(time.time() * 1000),
        source="book",
        notes=(),
    )
    base.update(overrides)
    return PolymarketMarket(**base)


def make_context(**overrides):
    from poly.state import WindowContext

    start = utc(2026, 10, 6, 19, 30)
    base = dict(
        symbol="BTCUSDT",
        now_utc=minutes_later(start, 0.1),
        now_ms=int(minutes_later(start, 0.1).timestamp() * 1000),
        server_offset_ms=0.0,
        window_start_utc=start,
        window_end_utc=minutes_later(start, 5),
        window_start_ms=int(start.timestamp() * 1000),
        seconds_elapsed=5.0,
        eval_mode="open",
        candles_5m=quiet_baseline(20),
        candles_1m=[],
        partial_5m=None,
        last_price=100_000.0,
        twap_start=100_000.0,
        twap_now=100_000.0,
        features=make_features(),
        derivatives=None,
        venues=None,
        calendar_status=make_calendar(),
        regime=make_regime(),
        market=make_market(),
        data_gaps=(),
        timings_ms={},
        total_ms=500,
    )
    base.update(overrides)
    return WindowContext(**base)


def make_verdict(**overrides):
    from poly.jev import JevVerdict

    base = dict(
        direction="UP",
        p_dir=0.70,
        probabilities={"UP": 0.70, "DOWN": 0.30},
        confidence=0.40,
        push=0.62,
    )
    base.update(overrides)
    return JevVerdict(**base)


def make_settings(**overrides):
    from pathlib import Path

    from poly.config import Settings

    base = dict(
        symbol="BTCUSDT",
        p_min=0.65,
        quality_min=0.55,
        edge_min=0.04,
        spread_max=0.03,
        deadzone_bps=1.0,
        deadzone_min_elapsed_s=60,
        floor_spread_max=0.05,
        floor_depth_min_usd=200.0,
        floor_freshness_s=60.0,
        cooldown_windows=2,
        latch_on_z=2.5,
        latch_clear_z=1.2,
        latch_clear_enabled=False,
        shock_floor_bps=5.0,
        session_lead_min=10,
        session_linger_min=15,
        regime_policy={k: "none" for k in ("NORMAL", "SESSION_BOUNDARY", "EVENT", "VOL_SPIKE")},
        regime_multiplier={k: 1.0 for k in ("NORMAL", "SESSION_BOUNDARY", "EVENT", "VOL_SPIKE")},
        http_timeout_s=3.0,
        jev_timeout_s=20.0,
        max_venue_skew_ms=1000,
        journal_path=Path("signals.jsonl"),
        journal_full_state=False,
        events_path=Path("events.yaml"),
    )
    base.update(overrides)
    return Settings(**base)
