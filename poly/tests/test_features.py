"""Deterministic feature block."""

from __future__ import annotations

import pytest

from poly.features import bps, compute
from tests.conftest import make_candle


def test_bps_is_relative_and_guards_zero():
    assert bps(101.0, 100.0) == pytest.approx(100.0)
    assert bps(100.0, 100.0) == 0.0
    assert bps(1.0, 0.0) is None


def test_returns_use_the_one_minute_series():
    # Ascending closes: each +1 from the previous.
    candles_1m = [
        make_candle(i, open_=100.0 + i - 1, close=100.0 + i, interval_ms=60_000)
        for i in range(61)
    ]
    features = compute(
        candles_1m=candles_1m,
        candles_5m=[make_candle(0)],
        window_open_price=100.0,
        last_price=100.0,
    )
    # The last 1-minute candle goes 159 -> 160, i.e. +62.9 bps.
    assert features.ret_1m_bps == pytest.approx(1 / 159 * 1e4, abs=1.0)
    assert features.ret_5m_bps is not None and features.ret_5m_bps > features.ret_1m_bps
    assert features.ret_60m_bps is not None and features.ret_60m_bps > features.ret_5m_bps


def test_returns_are_none_when_history_is_short():
    features = compute(
        candles_1m=[make_candle(0, interval_ms=60_000)],
        candles_5m=[],
        window_open_price=100.0,
        last_price=100.0,
    )
    assert features.ret_1m_bps is None
    assert features.ret_60m_bps is None
    assert features.atr14_5m_bps is None


def test_run_length_is_signed_and_counts_only_the_current_streak():
    up = [make_candle(i, open_=100.0, close=101.0) for i in range(3)]
    assert compute(candles_1m=[], candles_5m=up, window_open_price=1.0, last_price=1.0).run_len == 3

    mixed = [
        make_candle(0, open_=100.0, close=99.0),
        make_candle(1, open_=100.0, close=101.0),
        make_candle(2, open_=100.0, close=101.0),
    ]
    assert compute(candles_1m=[], candles_5m=mixed, window_open_price=1.0, last_price=1.0).run_len == 2

    down = [make_candle(i, open_=100.0, close=99.0) for i in range(2)]
    assert compute(candles_1m=[], candles_5m=down, window_open_price=1.0, last_price=1.0).run_len == -2


def test_range_position_spans_zero_to_one():
    candles = [make_candle(i, open_=100.0, close=100.0, high=101.0, low=99.0) for i in range(20)]
    candles[-1] = make_candle(19, open_=100.0, close=101.0, high=101.0, low=99.0)
    at_high = compute(candles_1m=[], candles_5m=candles, window_open_price=1.0, last_price=1.0)
    assert at_high.range_pos20 == pytest.approx(1.0)

    candles[-1] = make_candle(19, open_=100.0, close=99.0, high=101.0, low=99.0)
    at_low = compute(candles_1m=[], candles_5m=candles, window_open_price=1.0, last_price=1.0)
    assert at_low.range_pos20 == pytest.approx(0.0)


def test_flat_range_yields_no_position():
    candles = [make_candle(i, open_=100.0, close=100.0, high=100.0, low=100.0) for i in range(20)]
    features = compute(candles_1m=[], candles_5m=candles, window_open_price=1.0, last_price=1.0)
    assert features.range_pos20 is None


def test_distance_from_open_is_measured_against_the_strike_proxy():
    features = compute(
        candles_1m=[],
        candles_5m=[make_candle(0)],
        window_open_price=100.0,
        last_price=100.5,
    )
    assert features.dist_from_window_open_bps == pytest.approx(50.0)


def test_distance_from_open_is_none_without_a_strike_proxy():
    features = compute(
        candles_1m=[], candles_5m=[make_candle(0)], window_open_price=None, last_price=100.5
    )
    assert features.dist_from_window_open_bps is None


def test_taker_buy_ratio_comes_from_the_last_closed_candle():
    candles = [
        make_candle(0, taker_buy_ratio=0.9),
        make_candle(1, taker_buy_ratio=0.25),
    ]
    features = compute(candles_1m=[], candles_5m=candles, window_open_price=1.0, last_price=1.0)
    assert features.taker_buy_ratio_last == pytest.approx(0.25)


def test_big_candle_flags_an_outlier_move():
    quiet = [make_candle(i, open_=100.0, close=100.01, high=100.02, low=99.99) for i in range(15)]
    calm = compute(candles_1m=[], candles_5m=quiet, window_open_price=1.0, last_price=1.0)
    assert calm.big_candle is False

    spiked = quiet[:-1] + [make_candle(14, open_=100.0, close=102.0, high=102.0, low=99.99)]
    loud = compute(candles_1m=[], candles_5m=spiked, window_open_price=1.0, last_price=1.0)
    assert loud.big_candle is True
