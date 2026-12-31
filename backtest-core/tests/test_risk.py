"""Sizing, stop geometry and the cost functions."""

from __future__ import annotations

import pytest
from backtest_core.risk import funding_cost, plan_trade
from factories import make_funding, make_rules

RULES = make_rules()
EQUITY = 10_000.0


def _plan(direction: str = "LONG", entry: float = 100.0, atr: float = 1.0):
    return plan_trade(
        direction=direction,
        entry_price=entry,
        atr=atr,
        rules=RULES,
        equity=EQUITY,
        risk_pct=0.01,
        max_leverage=3.0,
    )


def test_stop_and_target_sit_at_the_configured_atr_multiples():
    plan = _plan()
    assert plan.stop == pytest.approx(100.0 - 1.5)
    assert plan.target == pytest.approx(100.0 + 3.0)
    assert plan.reward_risk == pytest.approx(2.0)


def test_short_geometry_is_mirrored():
    plan = _plan(direction="SHORT")
    assert plan.stop == pytest.approx(101.5)
    assert plan.target == pytest.approx(97.0)
    assert plan.reward_risk == pytest.approx(2.0)


def test_size_is_derived_from_risk_so_the_stop_always_costs_the_same_fraction():
    tight = _plan(atr=0.5)
    wide = _plan(atr=2.0)
    assert tight.size > wide.size, "a tighter stop buys more units"
    assert tight.risk_amount == pytest.approx(EQUITY * 0.01)
    assert wide.risk_amount == pytest.approx(EQUITY * 0.01)
    # Loss at the stop is the same fraction of equity either way.
    assert tight.size * (tight.entry_price - tight.stop) == pytest.approx(EQUITY * 0.01)
    assert wide.size * (wide.entry_price - wide.stop) == pytest.approx(EQUITY * 0.01)


def test_leverage_cap_reduces_the_trade_instead_of_raising_the_risk():
    plan = _plan(atr=0.05)  # a very tight stop implies an enormous notional
    assert plan.capped is True
    assert plan.notional == pytest.approx(EQUITY * 3.0)
    assert plan.risk_amount < EQUITY * 0.01


def test_atr_and_price_must_be_positive():
    with pytest.raises(ValueError):
        _plan(atr=0.0)
    with pytest.raises(ValueError):
        _plan(entry=0.0)


def test_funding_cost_signs_depend_on_direction():
    schedule = make_funding({1: 0.0001, 2: 0.0002})
    settlements = schedule.between(schedule.points[0].ts_ms, schedule.points[-1].ts_ms + 1)
    assert len(settlements) == 2
    notional = 1_000.0
    # A long pays positive funding; a short receives it.
    assert funding_cost("LONG", notional, settlements) == pytest.approx(notional * 0.0003)
    assert funding_cost("SHORT", notional, settlements) == pytest.approx(-notional * 0.0003)
