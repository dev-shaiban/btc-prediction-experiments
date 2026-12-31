"""Indicators and the 4H projection.

Causality is the property under test: index `i` may depend on bars `0..i` and nothing
later.  A single leak here would make every downstream number meaningless while leaving
the output looking perfectly reasonable.
"""

from __future__ import annotations

import pytest
from backtest_core.features import atr, build_feature_series, donchian, efficiency_ratio, ema
from factories import FOUR_HOUR_MS, HOUR_MS, flat_bars, make_candle, make_rules


def test_ema_is_none_before_it_has_enough_history():
    values = [float(i) for i in range(10)]
    out = ema(values, 5)
    assert out[:4] == [None, None, None, None]
    assert out[4] == pytest.approx(2.0)  # mean of 0..4
    assert out[-1] is not None


def test_donchian_excludes_the_bar_being_tested():
    """A breakout must be measured against a level that existed beforehand."""
    bars = flat_bars(5, price=100.0)
    bars[4] = make_candle(4, open_=100.0, close=130.0, high=130.0, low=99.5)
    highs, _lows = donchian(bars, 3)
    # Index 4's own high is 130; the channel over bars 1..3 must not include it.
    assert highs[4] == pytest.approx(100.5)
    assert highs[4] < bars[4].high


def test_atr_uses_only_past_and_current_bars():
    bars = flat_bars(20)
    baseline = atr(bars, 14)
    mutated = list(bars)
    for index in range(15, 20):
        mutated[index] = make_candle(index, open_=100.0, close=500.0, high=500.0, low=100.0)
    after = atr(mutated, 14)
    assert baseline[:15] == after[:15], "earlier ATR values must not move"


def test_efficiency_ratio_is_one_for_a_straight_line_and_low_for_chop():
    straight = [100.0 + i for i in range(30)]
    out = efficiency_ratio(straight, 10)
    assert out[-1] == pytest.approx(1.0)

    chop = [100.0 + (1.0 if i % 2 else 0.0) for i in range(30)]
    choppy = efficiency_ratio(chop, 10)
    assert choppy[-1] is not None and choppy[-1] < 0.2


def _series_with_4h_trend(rule_overrides=None):
    rules = make_rules(**(rule_overrides or {}))
    # A rising 4H series so the 4H bias turns LONG once the EMAs have enough history.
    bars_4h = [
        make_candle(index, interval_ms=FOUR_HOUR_MS, open_=100.0 + index, close=101.0 + index)
        for index in range(80)
    ]
    bars_1h = [
        make_candle(index, interval_ms=HOUR_MS, open_=100.0 + index / 4, close=100.1 + index / 4)
        for index in range(400)
    ]
    return bars_1h, bars_4h, rules


def test_one_hour_bars_cannot_see_a_four_hour_bar_that_had_not_closed():
    bars_1h, bars_4h, rules = _series_with_4h_trend()
    baseline = build_feature_series(bars_1h, bars_4h, rules=rules)

    # Change only the 4H bar covering hours 240 to 243.  It closes together with hour 243.
    changed = list(bars_4h)
    changed[60] = make_candle(60, interval_ms=FOUR_HOUR_MS, open_=160.0, close=900.0)
    after = build_feature_series(bars_1h, changed, rules=rules)
    assert after.ema_spread_4h[:243] == baseline.ema_spread_4h[:243]
    assert after.ema_spread_4h[243] != baseline.ema_spread_4h[243]


def test_4h_bias_tracks_the_trend_and_flips_with_it():
    bars_1h, bars_4h, rules = _series_with_4h_trend()
    features = build_feature_series(bars_1h, bars_4h, rules=rules)
    assert features.bias_4h[-1] == "LONG"

    falling_4h = [
        make_candle(index, interval_ms=FOUR_HOUR_MS, open_=500.0 - index, close=499.0 - index)
        for index in range(80)
    ]
    falling = build_feature_series(bars_1h, falling_4h, rules=rules)
    assert falling.bias_4h[-1] == "SHORT"


def test_mutating_later_bars_does_not_change_earlier_features():
    """The whole no-lookahead guarantee, tested at the feature layer."""
    bars_1h, bars_4h, rules = _series_with_4h_trend()
    baseline = build_feature_series(bars_1h, bars_4h, rules=rules)
    cutoff = 200

    mutated_1h = list(bars_1h)
    for index in range(cutoff, len(mutated_1h)):
        mutated_1h[index] = make_candle(
            index, interval_ms=HOUR_MS, open_=900.0, close=900.0, high=901.0, low=899.0
        )
    mutated_4h = list(bars_4h)
    for index in range(60, len(mutated_4h)):
        mutated_4h[index] = make_candle(
            index, interval_ms=FOUR_HOUR_MS, open_=900.0, close=900.0, high=901.0, low=899.0
        )

    after = build_feature_series(mutated_1h, mutated_4h, rules=rules)
    assert baseline.atr_1h[:cutoff] == after.atr_1h[:cutoff]
    assert baseline.donchian_high[:cutoff] == after.donchian_high[:cutoff]
    assert baseline.bias_4h[:cutoff] == after.bias_4h[:cutoff]
    assert baseline.ema_spread_4h[:cutoff] == after.ema_spread_4h[:cutoff]


def test_ema_spread_is_carried_forward_with_the_bias():
    bars_1h, bars_4h, rules = _series_with_4h_trend()
    features = build_feature_series(bars_1h, bars_4h, rules=rules)
    index = len(bars_1h) - 1
    assert features.ema_spread_4h[index] is not None
    if features.bias_4h[index] == "LONG":
        assert features.ema_spread_4h[index] > 0, "a long bias implies fast above slow"
