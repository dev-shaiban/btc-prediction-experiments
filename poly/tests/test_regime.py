"""Regime classification, with emphasis on the latched cooldown.

The cooldown is the part most likely to be silently wrong: if the latch clears a
window early, the model gets an "everything is normal" state one candle after a
cascade, which is exactly the wrong moment to re-enable trading.

Latch tests use a volume-only shock so they isolate the cooldown arithmetic.  A
price spike plus a sharp reversion chains the latch (a violent reversal is itself a
footprint), which is covered separately.
"""

from __future__ import annotations

from poly.calendar import CalendarStatus
from poly.config import Settings
from poly.regime import classify, shock_series
from tests.conftest import (
    make_candle,
    make_settings,
    quiet_baseline,
    spike_candle,
    volume_spike_after,
)


def _settings(**overrides) -> Settings:
    return make_settings(**overrides)


def _cal(**overrides) -> CalendarStatus:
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
    return CalendarStatus(**base)  # type: ignore[arg-type]


def test_spike_latches_for_exactly_the_cooldown_windows():
    """COOLDOWN_WINDOWS = 2 latches the two windows following the shock candle.

    The shock candle is itself window index 20 (already closed); latched_until is
    20 + 2 = 22, so windows 21 and 22 are affected and 23 is clear.
    """
    candles = volume_spike_after(quiet_baseline(20)) + quiet_baseline(5, start_index=21)
    settings = _settings(cooldown_windows=2)

    # Window 21 is the first window after the shock candle at index 20.
    first = classify(candles_5m=candles[:21], calendar_status=_cal(), settings=settings)
    assert first.latched is True
    assert first.label == "VOL_SPIKE"
    assert first.initial_spike is True
    assert first.windows_since_shock == 0

    # Window 22: still latched, no longer the initial spike.
    second = classify(candles_5m=candles[:22], calendar_status=_cal(), settings=settings)
    assert second.latched is True
    assert second.initial_spike is False
    assert second.windows_since_shock == 1

    # Window 23 is the first clear one, and still reports how long ago the shock was.
    third = classify(candles_5m=candles[:23], calendar_status=_cal(), settings=settings)
    assert third.latched is False
    assert third.label == "NORMAL"
    assert third.windows_since_shock == 2

    later = classify(candles_5m=candles[:24], calendar_status=_cal(), settings=settings)
    assert later.latched is False
    assert later.windows_since_shock == 3


def test_longer_cooldown_extends_the_latch():
    candles = volume_spike_after(quiet_baseline(20)) + quiet_baseline(6, start_index=21)
    settings = _settings(cooldown_windows=4)

    for offset in range(1, 5):
        regime = classify(
            candles_5m=candles[: 20 + offset], calendar_status=_cal(), settings=settings
        )
        assert regime.latched, f"window +{offset} should still be latched"

    expired = classify(candles_5m=candles[:25], calendar_status=_cal(), settings=settings)
    assert expired.latched is False


def test_volume_alone_trips_the_shock():
    """A cascade can arrive as volume without a large candle body."""
    candles = volume_spike_after(quiet_baseline(20)) + quiet_baseline(2, start_index=21)
    points = shock_series(
        candles,
        on_z=2.5,
        clear_z=1.2,
        clear_enabled=False,
        cooldown_windows=2,
        min_abs_ret_bps=5.0,
    )
    assert points[20].is_shock is True
    assert points[20].components.vol_z is not None and points[20].components.vol_z > 2.5
    # The return component is suppressed by the absolute floor, not by its z-score:
    # the shock stores absolute returns, so a flat candle scores below the baseline.
    assert points[20].components.ret_z is None


def test_clear_threshold_ends_the_latch_early_when_enabled():
    """Early decay releases the remaining cooldown windows once the surge normalises.

    The clearing candle has to have closed before the window being classified, so the
    earliest this can bite is the second cooldown window: window 21 is already under
    way by the time candle 21 exists.
    """
    candles = volume_spike_after(quiet_baseline(20)) + quiet_baseline(4, start_index=21)

    with_clear = classify(
        candles_5m=candles[:22],
        calendar_status=_cal(),
        settings=_settings(latch_clear_enabled=True, latch_clear_z=1.2),
    )
    assert with_clear.latched is False
    assert with_clear.windows_since_shock == 1

    without_clear = classify(
        candles_5m=candles[:22],
        calendar_status=_cal(),
        settings=_settings(latch_clear_enabled=False),
    )
    assert without_clear.latched is True


def test_latch_does_not_decay_early_when_clear_is_disabled():
    candles = volume_spike_after(quiet_baseline(20)) + quiet_baseline(4, start_index=21)
    settings = _settings(latch_clear_enabled=False)
    next_window = classify(candles_5m=candles[:21], calendar_status=_cal(), settings=settings)
    assert next_window.latched is True


def test_absolute_return_floor_ignores_micro_moves_in_a_dead_market():
    """A 3 bps drift must not latch a shock just because the baseline is flat."""
    dead = []
    for i in range(20):
        close = 100.01 if i % 2 == 0 else 100.02
        half = 0.03 if i % 2 == 0 else 0.01
        dead.append(
            make_candle(
                i,
                open_=close,
                close=close,
                high=close + half,
                low=close - half,
                volume=10.0 if i % 2 == 0 else 10.1,
            )
        )
    # A +3 bps move: several sigma against this quiet baseline.
    dead.append(
        make_candle(20, open_=100.05, close=100.05, high=100.07, low=100.03, volume=10.05)
    )

    floored = shock_series(
        dead,
        on_z=2.5,
        clear_z=1.2,
        clear_enabled=False,
        cooldown_windows=2,
        min_abs_ret_bps=5.0,
    )
    assert floored[20].components.ret_z is None, "the floor suppresses the return component"
    assert floored[20].is_shock is False

    # Without the floor the same candle registers, which is exactly what the guard
    # exists to prevent in a dead market.
    sensitive = shock_series(
        dead,
        on_z=2.5,
        clear_z=1.2,
        clear_enabled=False,
        cooldown_windows=2,
        min_abs_ret_bps=0.0,
    )
    assert sensitive[20].components.ret_z is not None
    assert sensitive[20].is_shock is True


def test_spike_and_reversion_chain_the_latch():
    """A violent reversal is itself a footprint, so the affected stretch extends."""
    candles = quiet_baseline(20) + [spike_candle(20)] + quiet_baseline(8, start_index=21)
    points = shock_series(
        candles,
        on_z=2.5,
        clear_z=1.2,
        clear_enabled=False,
        cooldown_windows=2,
        min_abs_ret_bps=5.0,
    )
    shocks = [p.index for p in points if p.is_shock]
    assert shocks == [20, 21], "the spike and its reversion both register"

    # The reversion shock extends the latch one window past the spike's own cooldown.
    assert points[20].latched_until == 22
    assert points[21].latched_until == 23

    # And it stops there: the rolling baseline absorbs both moves.
    assert all(not p.is_shock for p in points[22:])


def test_regime_priority_prefers_event_over_shock_over_session():
    candles = quiet_baseline(20) + [spike_candle(20)] + quiet_baseline(2, start_index=21)
    settings = _settings()

    both = classify(
        candles_5m=candles[:21],
        calendar_status=_cal(session_boundary=True, active_event="CPI"),
        settings=settings,
    )
    assert both.label == "EVENT"
    assert set(both.flags) == {"EVENT", "VOL_SPIKE", "SESSION_BOUNDARY"}

    session_only = classify(
        candles_5m=candles[:21],
        calendar_status=_cal(session_boundary=True),
        settings=settings,
    )
    assert session_only.label == "VOL_SPIKE"

    no_shock = classify(
        candles_5m=candles[:20],
        calendar_status=_cal(session_boundary=True),
        settings=settings,
    )
    assert no_shock.label == "SESSION_BOUNDARY"


def test_quiet_history_never_latches():
    points = shock_series(
        quiet_baseline(40),
        on_z=2.5,
        clear_z=1.2,
        clear_enabled=False,
        cooldown_windows=2,
        min_abs_ret_bps=5.0,
    )
    assert all(not p.is_shock for p in points)
    assert all(p.latched_until == -1 for p in points)
