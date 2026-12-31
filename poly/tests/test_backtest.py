"""Backtest sample construction.

The bug this pins: `prepare_windows` used to iterate whatever happened to be labelled,
so when the label cache covered a wider range than the market-replay cache it analysed
completely different windows than the replays were fetched for.  Every market block came
back empty, the sweep tables read n = 0, and the run still reported a clean-looking
calibration table.  Silently analysing a different sample is the worst failure mode a
measurement tool can have, so the sample is now pinned explicitly.
"""

from __future__ import annotations

import pytest

from poly.backtest import History, MarketReplay, prepare_windows
from poly.decision import decide
from poly.labels import Label
from tests.conftest import BASE_TS, make_candle, make_settings, make_verdict

WINDOW_MS = 300_000


def _history() -> History:
    return History(
        candles_5m=[
            make_candle(i, open_=100.0, close=100.05, interval_ms=WINDOW_MS)
            for i in range(80)
        ],
        candles_1m=[
            make_candle(i, open_=100.0, close=100.05, interval_ms=60_000) for i in range(400)
        ],
        funding=[],
        oi=[],
        venues_5m={},
    )


def _label() -> Label:
    return Label(
        outcome="UP", twap_start=100.0, twap_end=100.05, distance_bps=5.0, source="binance_1s"
    )


def _replay(mid: float) -> MarketReplay:
    return MarketReplay(
        mid_at_eval=mid,
        resolution_rule="Up if the end TWAP is at or above the start.",
        token_id="token",
    )


def _epoch(index: int) -> int:
    return (BASE_TS + index * WINDOW_MS) // 1000


def test_analysis_set_is_pinned_to_the_replays_not_to_the_labels():
    """Labels cover the early windows, replays cover the late ones."""
    early = [_epoch(i) for i in range(30, 36)]
    late = [_epoch(i) for i in range(60, 66)]
    labels = {epoch: _label() for epoch in early + late}
    replays = {epoch: _replay(0.5) for epoch in late}

    windows, _ = prepare_windows(
        history=_history(),
        replays=replays,
        labels=labels,
        settings=make_settings(),
        start_ms=BASE_TS,
        end_ms=BASE_TS + 70 * WINDOW_MS,
        epochs=late,
        eval_offset_s=2.0,
        assume_half_spread=0.005,
        assume_depth_usd=1000.0,
    )

    assert [w.epoch for w in windows] == late
    assert all(w.context.market is not None for w in windows), "every window has a market"
    assert all(w.context.market.up.ask == pytest.approx(0.505) for w in windows)


def test_windows_without_a_market_are_dropped_and_counted_not_silently_swapped():
    early = [_epoch(i) for i in range(30, 36)]
    labels = {epoch: _label() for epoch in early}
    replays: dict[int, MarketReplay] = {}

    windows, drops = prepare_windows(
        history=_history(),
        replays=replays,
        labels=labels,
        settings=make_settings(),
        start_ms=BASE_TS,
        end_ms=BASE_TS + 70 * WINDOW_MS,
        epochs=early,
        eval_offset_s=2.0,
        assume_half_spread=0.005,
        assume_depth_usd=1000.0,
    )

    assert windows == [], "no replay means no window, rather than an empty market block"
    assert drops["no_market"] == len(early)


def test_windows_without_enough_history_are_dropped():
    """The no-lookahead requirement needs 25 five-minute and 61 one-minute candles."""
    too_early = [_epoch(i) for i in (2, 3)]
    labels = {epoch: _label() for epoch in too_early}
    replays = {epoch: _replay(0.5) for epoch in too_early}

    windows, _ = prepare_windows(
        history=_history(),
        replays=replays,
        labels=labels,
        settings=make_settings(),
        start_ms=BASE_TS,
        end_ms=BASE_TS + 10 * WINDOW_MS,
        epochs=too_early,
        eval_offset_s=2.0,
        assume_half_spread=0.005,
        assume_depth_usd=1000.0,
    )
    assert windows == []


def test_limit_still_applies_after_pinning():
    epochs = [_epoch(i) for i in range(30, 40)]
    labels = {epoch: _label() for epoch in epochs}
    replays = {epoch: _replay(0.5) for epoch in epochs}

    windows, _ = prepare_windows(
        history=_history(),
        replays=replays,
        labels=labels,
        settings=make_settings(),
        start_ms=BASE_TS,
        end_ms=BASE_TS + 70 * WINDOW_MS,
        epochs=epochs,
        eval_offset_s=2.0,
        assume_half_spread=0.005,
        assume_depth_usd=1000.0,
        limit=4,
    )
    assert len(windows) == 4


def _prepare_one(history: History, index: int, *, eval_offset_s: float = 2.0):
    epoch = _epoch(index)
    (window,), _ = prepare_windows(
        history=history,
        replays={epoch: _replay(0.5)},
        labels={epoch: _label()},
        settings=make_settings(),
        start_ms=BASE_TS,
        end_ms=BASE_TS + 70 * WINDOW_MS,
        epochs=[epoch],
        eval_offset_s=eval_offset_s,
        assume_half_spread=0.005,
        assume_depth_usd=1000.0,
    )
    return window


@pytest.mark.parametrize("eval_offset_s", [2.0, 150.0])
def test_venue_quotes_never_come_from_the_window_being_predicted(eval_offset_s):
    """The candle opening at the window start closes at its end: its close is the answer."""
    history = _history()
    history.venues_5m = {
        "coinbase": [
            make_candle(i, open_=100.0, close=999.0 if i >= 60 else 100.05) for i in range(80)
        ]
    }
    window = _prepare_one(history, 60, eval_offset_s=eval_offset_s)
    assert window.context.venues.quotes["coinbase"].last == pytest.approx(100.05)


def test_recheck_sees_the_minutes_already_printed_and_nothing_later():
    history = _history()
    first_minute = 60 * 5
    history.candles_1m = [
        make_candle(
            i,
            open_=100.0,
            # Minutes 0-1 of the window have closed by +150s; minutes 2 onward have not.
            close=100.05 if i < first_minute else 101.0 if i < first_minute + 2 else 999.0,
            interval_ms=60_000,
        )
        for i in range(400)
    ]
    at_open = _prepare_one(history, 60)
    assert at_open.context.last_price == pytest.approx(100.05)
    assert at_open.context.features.dist_from_window_open_bps == pytest.approx(0.0)

    recheck = _prepare_one(history, 60, eval_offset_s=150.0)
    assert recheck.context.last_price == pytest.approx(101.0)
    assert recheck.context.features.dist_from_window_open_bps > 90
    assert max(c.close for c in recheck.context.candles_1m) < 999.0


def test_replayed_book_is_aged_against_the_replay_clock():
    """Against the wall clock every replayed window fails the freshness floor."""
    window = _prepare_one(_history(), 60)
    assert window.context.market.book_age_s == 0.0
    decision = decide(context=window.context, verdict=make_verdict(), settings=make_settings())
    freshness = next(c for c in decision.checks if c.name == "floor_freshness")
    assert freshness.passed
