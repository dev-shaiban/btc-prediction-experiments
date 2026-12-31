"""Engine behaviour: intrabar ordering, gaps, time stops, costs, and no lookahead.

These are the tests that stop the backtest from inventing returns.  A replay engine can be
wrong in ways that look entirely plausible in the output -- filling at the stop instead of
at the gap, assuming the target came first, charging no funding -- so each of those is
pinned here against a hand-built path where the answer is known.
"""

from __future__ import annotations

import pytest
from backtest_core.config import SPOT
from backtest_core.engine import EngineParams, run_engine
from backtest_core.risk import INITIAL_EQUITY
from backtest_core.strategy_rules import Candidate
from factories import (
    flat_bars,
    make_candle,
    make_funding,
    make_settings,
    minute,
)

ATR = 1.0


def _candidate(index: int, direction: str = "LONG", atr: float = ATR) -> Candidate:
    return Candidate(
        direction=direction,
        signal_index=index,
        atr=atr,
        reason="test",
    )


def _params(settings, funding=None) -> EngineParams:
    return EngineParams(
        taker_bps=settings.taker_bps,
        maker_bps=settings.maker_bps,
        market_slippage_bps=settings.market_slippage_bps,
        tp_as_maker=settings.tp_as_maker,
        initial_equity=INITIAL_EQUITY,
        funding=funding or make_funding({}),
        pays_funding=settings.instrument.pays_funding,
    )


def test_signal_enters_at_the_next_bar_open_not_the_signal_bar_close():
    """The single most common way a backtest invents profit."""
    bars = flat_bars(6)
    bars[3] = make_candle(3, open_=101.0, close=101.5)
    settings = make_settings()
    result = run_engine(
        bars=bars,
        minutes_for=lambda hour: [minute(hour, 0, 101.0, 101.2, 100.9, 101.1)],
        entries={2: _candidate(2)},
        params=_params(settings),
        rules=settings.rules,
        risk_pct=settings.risk_pct,
        max_leverage=settings.max_leverage,
    )
    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.entry_ms == bars[3].open_time_ms
    assert trade.entry_price == pytest.approx(101.0), "filled at bar 3's open, not bar 2's close"


def test_intrabar_path_decides_which_barrier_came_first():
    """The 1H bar contains both barriers; only the 1m path can order them."""
    bars = flat_bars(6)
    # Entry bar: range spans both the stop (98.5) and the target (103.0).
    bars[3] = make_candle(3, open_=100.0, close=101.0, high=103.5, low=98.2)
    hour = bars[3].open_time_ms
    settings = make_settings()

    # Path A: dips first, then rallies.
    dip_first = [
        minute(hour, 0, 100.0, 100.2, 99.8, 99.9),
        minute(hour, 1, 99.9, 100.0, 98.4, 99.5),
        minute(hour, 2, 99.5, 103.4, 99.5, 103.0),
    ]
    result = run_engine(
        bars=bars,
        minutes_for=lambda h: dip_first,
        entries={2: _candidate(2)},
        params=_params(settings),
        rules=settings.rules,
        risk_pct=settings.risk_pct,
        max_leverage=settings.max_leverage,
    )
    trade = result.trades[0]
    assert trade.exit_reason == "stop"
    assert trade.exit_price == pytest.approx(98.5)
    assert trade.gross_r == pytest.approx(-1.0)
    assert trade.net_pnl < 0

    # Path B: rallies first, then dips.
    rally_first = [
        minute(hour, 0, 100.0, 100.5, 99.9, 100.4),
        minute(hour, 1, 100.4, 103.2, 100.4, 103.1),
        minute(hour, 2, 103.1, 103.2, 98.3, 98.4),
    ]
    result = run_engine(
        bars=bars,
        minutes_for=lambda h: rally_first,
        entries={2: _candidate(2)},
        params=_params(settings),
        rules=settings.rules,
        risk_pct=settings.risk_pct,
        max_leverage=settings.max_leverage,
    )
    trade = result.trades[0]
    assert trade.exit_reason == "target"
    assert trade.exit_price == pytest.approx(103.0)
    assert trade.gross_r == pytest.approx(2.0)


def test_single_minute_spanning_both_barriers_resolves_pessimistically_and_is_counted():
    bars = flat_bars(6)
    bars[3] = make_candle(3, open_=100.0, close=100.0, high=103.5, low=98.2)
    hour = bars[3].open_time_ms
    settings = make_settings()
    result = run_engine(
        bars=bars,
        minutes_for=lambda h: [minute(hour, 0, 100.0, 103.5, 98.2, 100.0)],
        entries={2: _candidate(2)},
        params=_params(settings),
        rules=settings.rules,
        risk_pct=settings.risk_pct,
        max_leverage=settings.max_leverage,
    )
    assert result.trades[0].exit_reason == "stop_ambiguous"
    assert result.ambiguous_minutes == 1, "the ambiguity is surfaced, not hidden"


def test_gap_through_the_stop_fills_at_the_open_and_loses_more_than_one_r():
    bars = flat_bars(7)
    bars[3] = make_candle(3, open_=100.0, close=100.0)
    # Next bar gaps straight through the 98.5 stop.
    bars[4] = make_candle(4, open_=97.0, close=97.5)
    settings = make_settings()

    def path(hour: int):
        # The entry bar trades quietly inside its range; the next bar is the gap.
        if hour == bars[3].open_time_ms:
            return [minute(hour, 0, 100.0, 100.4, 99.8, 100.0)]
        return [minute(hour, 0, 97.0, 97.6, 96.9, 97.5)]

    result = run_engine(
        bars=bars,
        minutes_for=path,
        entries={2: _candidate(2)},
        params=_params(settings),
        rules=settings.rules,
        risk_pct=settings.risk_pct,
        max_leverage=settings.max_leverage,
    )
    trade = result.trades[0]
    assert trade.exit_reason == "stop_gap"
    assert trade.exit_price == pytest.approx(97.0)
    # The stop sat 1.5 below entry (1R) and the gap opened 1.5 below the stop, so the
    # realised loss is 2R: the excess is kept, not rounded back to -1R.
    assert trade.gross_r == pytest.approx(-2.0)
    assert trade.gross_r < -1.0, "a gap through the stop must cost more than the stop"
    assert result.gap_fills == 1


def test_missing_intrabar_data_falls_back_to_the_bar_range_and_is_reported():
    bars = flat_bars(6)
    bars[3] = make_candle(3, open_=100.0, close=100.0, high=103.5, low=98.2)
    settings = make_settings()
    result = run_engine(
        bars=bars,
        minutes_for=lambda hour: None,
        entries={2: _candidate(2)},
        params=_params(settings),
        rules=settings.rules,
        risk_pct=settings.risk_pct,
        max_leverage=settings.max_leverage,
    )
    assert result.trades[0].exit_reason == "stop_ambiguous"
    assert result.bars_without_intrabar == 1
    assert result.ambiguous_minutes == 0, "a missing hour is not the same as an ambiguous minute"


def test_time_stop_exits_at_the_close_of_the_nth_bar():
    bars = flat_bars(80)
    settings = make_settings(time_stop_bars=5)
    result = run_engine(
        bars=bars,
        minutes_for=lambda hour: [minute(hour, 0, 100.0, 100.1, 99.9, 100.0)],
        entries={2: _candidate(2)},
        params=_params(settings),
        rules=settings.rules,
        risk_pct=settings.risk_pct,
        max_leverage=settings.max_leverage,
    )
    trade = result.trades[0]
    assert trade.exit_reason == "time_stop"
    assert trade.bars_held == 5
    assert trade.exit_ms == bars[2 + 5].close_time_ms
    assert trade.exit_price == pytest.approx(bars[2 + 5].close)


def test_target_exit_earns_the_maker_fee_when_configured():
    bars = flat_bars(6)
    bars[3] = make_candle(3, open_=100.0, close=100.0, high=103.5, low=99.9)
    hour = bars[3].open_time_ms
    maker = make_settings(tp_as_maker=True)
    taker = make_settings(tp_as_maker=False)
    path = [minute(hour, 0, 100.0, 103.2, 99.9, 103.0)]

    def run(settings):
        return run_engine(
            bars=bars,
            minutes_for=lambda h: path,
            entries={2: _candidate(2)},
            params=_params(settings),
            rules=settings.rules,
            risk_pct=settings.risk_pct,
            max_leverage=settings.max_leverage,
        ).trades[0]

    maker_trade = run(maker)
    taker_trade = run(taker)
    assert maker_trade.exit_fee < taker_trade.exit_fee
    assert maker.maker_bps == 2.0 and taker.taker_bps == 4.0


def test_funding_is_charged_on_a_long_and_received_on_a_short():
    bars = flat_bars(40)
    settings = make_settings()
    funding = make_funding({3: 0.0001})  # charged at the 3rd hour boundary

    def run(direction: str):
        return run_engine(
            bars=bars,
            minutes_for=lambda hour: [minute(hour, 0, 100.0, 100.05, 99.95, 100.0)],
            entries={2: _candidate(2, direction=direction)},
            params=_params(settings, funding),
            rules=settings.rules,
            risk_pct=settings.risk_pct,
            max_leverage=settings.max_leverage,
        ).trades[0]

    long_trade = run("LONG")
    short_trade = run("SHORT")
    expected = abs(long_trade.notional) * 0.0001
    assert long_trade.funding == pytest.approx(expected), "a long pays positive funding"
    assert short_trade.funding == pytest.approx(-expected), "a short receives it"
    assert long_trade.bars_held > 1, "the position must be open across the settlement"


def test_no_funding_is_charged_on_spot():
    bars = flat_bars(40)
    settings = make_settings(instrument=SPOT)
    funding = make_funding({3: 0.0001})
    result = run_engine(
        bars=bars,
        minutes_for=lambda hour: [minute(hour, 0, 100.0, 100.05, 99.95, 100.0)],
        entries={2: _candidate(2)},
        params=_params(settings, funding),
        rules=settings.rules,
        risk_pct=settings.risk_pct,
        max_leverage=settings.max_leverage,
    )
    assert result.trades[0].funding == 0.0


def test_leverage_cap_reduces_size_and_is_recorded():
    bars = flat_bars(40)
    # A tiny stop distance implies a huge notional at 1% risk.
    settings = make_settings(slippage_bps=0.0)
    result = run_engine(
        bars=bars,
        minutes_for=lambda hour: [minute(hour, 0, 100.0, 100.05, 99.95, 100.0)],
        entries={2: _candidate(2, atr=0.001)},
        params=_params(settings),
        rules=settings.rules,
        risk_pct=settings.risk_pct,
        max_leverage=settings.max_leverage,
    )
    trade = result.trades[0]
    assert trade.capped is True
    assert result.cap_binds == 1
    assert trade.notional == pytest.approx(INITIAL_EQUITY * settings.max_leverage)
    assert trade.risk_amount < INITIAL_EQUITY * settings.risk_pct


def test_slippage_makes_market_fills_worse_on_both_sides():
    bars = flat_bars(6)
    bars[3] = make_candle(3, open_=100.0, close=100.0, high=103.5, low=99.9)
    hour = bars[3].open_time_ms
    settings = make_settings(slippage_bps=10.0)
    result = run_engine(
        bars=bars,
        minutes_for=lambda h: [minute(hour, 0, 100.0, 103.2, 99.9, 103.0)],
        entries={2: _candidate(2)},
        params=_params(settings),
        rules=settings.rules,
        risk_pct=settings.risk_pct,
        max_leverage=settings.max_leverage,
    )
    trade = result.trades[0]
    assert trade.entry_price == pytest.approx(100.0 * 1.001)
    assert trade.exit_reason == "target"
    # The target is measured from the fill, so paying slippage on entry moves it out by
    # the same 3xATR.  The limit then fills at its own price, slippage and all.
    assert trade.target == pytest.approx(trade.entry_price + 3.0)
    assert trade.exit_price == pytest.approx(trade.target)


def test_engine_never_reads_bars_after_the_one_it_is_processing():
    """Mutating the future must not change a trade that already closed."""
    bars = flat_bars(40)
    bars[3] = make_candle(3, open_=100.0, close=100.0, high=103.5, low=99.9)
    settings = make_settings()
    entries = {2: _candidate(2)}

    def run(bars_in):
        return run_engine(
            bars=bars_in,
            minutes_for=lambda h: [minute(h, 0, 100.0, 103.2, 99.9, 103.0)],
            entries=entries,
            params=_params(settings),
            rules=settings.rules,
            risk_pct=settings.risk_pct,
            max_leverage=settings.max_leverage,
        )

    baseline = run(bars)
    assert baseline.trades and baseline.trades[0].exit_ms < bars[6].open_time_ms

    mutated = list(bars)
    for index in range(6, len(mutated)):
        mutated[index] = make_candle(index, open_=500.0, close=500.0, high=500.0, low=500.0)

    assert run(mutated).trades[0] == baseline.trades[0]


def test_open_position_is_closed_at_the_end_of_data():
    bars = flat_bars(10)
    settings = make_settings()
    result = run_engine(
        bars=bars,
        minutes_for=lambda hour: [minute(hour, 0, 100.0, 100.05, 99.95, 100.0)],
        entries={2: _candidate(2)},
        params=_params(settings),
        rules=settings.rules,
        risk_pct=settings.risk_pct,
        max_leverage=settings.max_leverage,
    )
    assert result.trades[-1].exit_reason == "end_of_data"
    assert result.final_equity == pytest.approx(
        INITIAL_EQUITY + sum(t.net_pnl for t in result.trades)
    )


def test_signals_are_skipped_while_a_position_is_open():
    bars = flat_bars(20)
    settings = make_settings(time_stop_bars=10)
    entries = {index: _candidate(index) for index in range(2, 8)}
    result = run_engine(
        bars=bars,
        minutes_for=lambda hour: [minute(hour, 0, 100.0, 100.05, 99.95, 100.0)],
        entries=entries,
        params=_params(settings),
        rules=settings.rules,
        risk_pct=settings.risk_pct,
        max_leverage=settings.max_leverage,
    )
    assert result.signals_considered == len(entries)
    assert result.signals_taken == 1, "one position at a time"
    assert result.signals_skipped_busy == len(entries) - 1


def test_short_geometry_is_mirrored():
    bars = flat_bars(6)
    bars[3] = make_candle(3, open_=100.0, close=100.0, high=100.1, low=96.5)
    hour = bars[3].open_time_ms
    settings = make_settings()
    result = run_engine(
        bars=bars,
        minutes_for=lambda h: [minute(hour, 0, 100.0, 100.05, 96.8, 97.0)],
        entries={2: _candidate(2, direction="SHORT")},
        params=_params(settings),
        rules=settings.rules,
        risk_pct=settings.risk_pct,
        max_leverage=settings.max_leverage,
    )
    trade = result.trades[0]
    assert trade.stop == pytest.approx(101.5)
    assert trade.target == pytest.approx(97.0)
    assert trade.exit_reason == "target"
    assert trade.gross_r == pytest.approx(2.0)
