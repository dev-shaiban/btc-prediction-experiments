"""Comparisons built on top of the engine."""

from __future__ import annotations

import pytest
from backtest_core import replay as replay_module
from backtest_core.metrics import bootstrap_ci, wilson_interval
from backtest_core.replay import buy_and_hold, period_metrics, replay, trade_each_signal
from backtest_core.strategy_rules import Candidate
from factories import (
    FOUR_HOUR_MS,
    flat_bars,
    make_candle,
    make_funding,
    make_history,
    make_settings,
    minute,
)


@pytest.fixture
def quiet_minutes(monkeypatch):
    """Every hour drifts inside the barriers, so trades end at their time stop."""

    class Quiet:
        incomplete_months: list[str] = []

        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def minutes(self, hour):
            return [minute(hour, 0, 100.0, 100.1, 99.9, 100.0)]

    monkeypatch.setattr(replay_module, "IntrabarSource", Quiet)


def _entries(*indices: int) -> dict[int, Candidate]:
    return {i: Candidate(direction="LONG", signal_index=i, atr=1.0, reason="t") for i in indices}


def _history(count: int = 60):
    return make_history(flat_bars(count), flat_bars(20, interval_ms=FOUR_HOUR_MS))


def test_every_signal_gets_an_outcome_even_when_the_replay_was_busy(quiet_minutes):
    settings = make_settings(time_stop_bars=5)
    entries = _entries(2, 3, 4)
    assert len(replay(_history(), settings, entries).trades) == 1
    trades = trade_each_signal(_history(), settings, entries)
    assert sorted(trades) == [2, 3, 4]
    assert {trade.bars_held for trade in trades.values()} == {5}


def test_a_signal_too_close_to_the_end_has_no_outcome(quiet_minutes):
    settings = make_settings(time_stop_bars=5)
    trades = trade_each_signal(_history(20), settings, _entries(14, 15, 19))
    assert sorted(trades) == [14]


def test_period_returns_compound_to_the_total(quiet_minutes):
    history = _history()
    result = replay(history, make_settings(time_stop_bars=5), _entries(2, 20, 35, 50))
    growth = 1.0
    for part in period_metrics(result, history):
        growth *= 1 + part.net_pnl_pct / 100
    assert growth == pytest.approx(result.final_equity / result.initial_equity)


def test_buy_and_hold_pays_fees_and_only_the_funding_inside_the_sample():
    bars = flat_bars(48)
    bars[-1] = make_candle(47, open_=100.0, close=110.0)
    funding = make_funding({-8: 0.5, 8: 0.001, 16: 0.001, 400: 0.5})
    history = make_history(bars, flat_bars(12, interval_ms=FOUR_HOUR_MS), funding=funding)
    held = buy_and_hold(history, make_settings())
    assert held.gross_pnl == pytest.approx(1_000.0)
    assert held.funding_paid == pytest.approx(20.0)
    assert held.fees_paid == pytest.approx(4.0 + 4.4)
    assert held.net_pnl == pytest.approx(1_000.0 - 20.0 - 8.4)


def test_intervals_bracket_the_estimate_and_narrow_with_more_data():
    few = bootstrap_ci([1.0, -1.0] * 10)
    many = bootstrap_ci([1.0, -1.0] * 1_000)
    assert few[0] < 0 < few[1]
    assert many[1] - many[0] < few[1] - few[0]
    assert many == bootstrap_ci([1.0, -1.0] * 1_000), "seeded, so repeatable"

    low, high = wilson_interval(46, 100)
    assert low < 0.46 < high
    assert wilson_interval(0, 0) is None
