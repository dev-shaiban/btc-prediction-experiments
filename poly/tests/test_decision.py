"""The decision rule: thresholds, floors, regime policy and sizing.

The rule is a pure function, so these tests pin the whole contract: what a signal
looks like, what each refusal reason means, and the two behaviours that are easy to
get subtly wrong -- the push gate's polarity and the fact that the dead-zone guard is
a mid-window rule.
"""

from __future__ import annotations

import pytest

from poly.decision import Refusal, Signal, decide
from poly.polymarket import Side
from tests.conftest import (
    make_context,
    make_features,
    make_market,
    make_regime,
    make_settings,
    make_verdict,
)


def _settings(**overrides):
    return make_settings(**overrides)


def test_clean_setup_produces_a_signal_with_the_arithmetic_shown():
    decision = decide(
        context=make_context(),
        verdict=make_verdict(),
        settings=_settings(),
    )
    assert isinstance(decision, Signal)
    assert decision.direction == "UP"
    assert decision.ask == pytest.approx(0.57)
    assert decision.edge == pytest.approx(0.70 - 0.57)
    # $100 buys 100/0.57 shares; payout if UP is that many dollars.
    assert decision.shares_per_100 == pytest.approx(100 / 0.57)
    assert decision.ev_per_100 == pytest.approx(100 * (0.70 / 0.57 - 1))
    # Kelly (0.70-0.57)/(1-0.57) = 0.302, capped at 0.25.
    assert decision.kelly == pytest.approx(0.25)


def test_kelly_is_uncapped_when_it_is_smaller_than_the_cap():
    decision = decide(
        context=make_context(),
        verdict=make_verdict(p_dir=0.66, probabilities={"UP": 0.66, "DOWN": 0.34}),
        settings=_settings(p_min=0.6),
    )
    assert isinstance(decision, Signal)
    assert decision.kelly == pytest.approx((0.66 - 0.57) / (1 - 0.57))


def test_probability_below_threshold_is_refused():
    decision = decide(
        context=make_context(),
        verdict=make_verdict(p_dir=0.60, probabilities={"UP": 0.60, "DOWN": 0.40}),
        settings=_settings(),
    )
    assert isinstance(decision, Refusal)
    assert decision.reason == "probability"


def test_push_gate_reads_the_noul_directly():
    """A confident "no push" must fail the gate, not sail through it.

    Pinning this because mapping the Noul through |2p-1| would turn push=0.02 into a
    strength of 0.96 and let a window the model called push-free produce a signal.
    """
    weak = decide(
        context=make_context(),
        verdict=make_verdict(push=0.18),
        settings=_settings(),
    )
    assert isinstance(weak, Refusal)
    assert weak.reason == "directional_push"

    strong = decide(
        context=make_context(),
        verdict=make_verdict(push=0.55),
        settings=_settings(),
    )
    assert isinstance(strong, Signal)
    assert strong.quality == pytest.approx(0.55)


def test_edge_is_measured_against_the_ask_not_the_mid():
    """The mid is 0.5625, so a mid-based edge would pass a threshold the ask fails."""
    decision = decide(
        context=make_context(),
        verdict=make_verdict(p_dir=0.60, probabilities={"UP": 0.60, "DOWN": 0.40}),
        settings=_settings(p_min=0.55, edge_min=0.05),
    )
    assert isinstance(decision, Refusal)
    assert decision.reason == "edge_over_ask"
    # 0.60 - 0.57 = 0.03, under the 0.05 bar, while 0.60 - 0.5625 would have cleared it.
    edge_check = next(c for c in decision.checks if c.name == "edge_over_ask")
    assert edge_check.value == pytest.approx(0.03)


def test_missing_ask_is_refused_rather_than_guessed():
    decision = decide(
        context=make_context(
            market=make_market(up=Side(bid=0.55, ask=None, mid=0.56, depth_usd=None))
        ),
        verdict=make_verdict(),
        settings=_settings(),
    )
    assert isinstance(decision, Refusal)
    assert decision.reason == "no_ask"


def test_wide_spread_hits_the_hard_floor_before_anything_else():
    decision = decide(
        context=make_context(
            market=make_market(
                up=Side(bid=0.40, ask=0.57, mid=0.485, depth_usd=1000.0)
            )
        ),
        verdict=make_verdict(),
        settings=_settings(),
    )
    assert isinstance(decision, Refusal)
    assert decision.reason == "floor_spread"


def test_thin_book_hits_the_depth_floor():
    decision = decide(
        context=make_context(
            market=make_market(
                up=Side(bid=0.555, ask=0.57, mid=0.5625, depth_usd=50.0)
            )
        ),
        verdict=make_verdict(),
        settings=_settings(),
    )
    assert isinstance(decision, Refusal)
    assert decision.reason == "floor_depth"


def test_hard_skip_policy_refuses_the_window_immediately():
    decision = decide(
        context=make_context(regime=make_regime(label="VOL_SPIKE", flags=("VOL_SPIKE",))),
        verdict=make_verdict(),
        settings=_settings(regime_policy={**{k: "none" for k in ("NORMAL", "SESSION_BOUNDARY", "EVENT", "VOL_SPIKE")}, "VOL_SPIKE": "hard_skip"}),
    )
    assert isinstance(decision, Refusal)
    assert decision.reason == "regime_hard_skip"


def _edge_threshold(policy: str) -> float:
    regimes = ("NORMAL", "SESSION_BOUNDARY", "EVENT", "VOL_SPIKE")
    decision = decide(
        context=make_context(regime=make_regime(label="EVENT", flags=("EVENT",))),
        verdict=make_verdict(),
        settings=_settings(
            edge_min=0.04,
            regime_multiplier={**dict.fromkeys(regimes, 1.0), "EVENT": 1.5},
            regime_policy={**dict.fromkeys(regimes, "none"), "EVENT": policy},
        ),
    )
    return next(c.threshold for c in decision.checks if c.name == "edge_over_ask")


def test_soft_raise_applies_the_multiplier_exactly_once():
    assert _edge_threshold("soft_raise") == pytest.approx(0.04 * 1.5)


def test_policy_none_ignores_the_multiplier():
    assert _edge_threshold("none") == pytest.approx(0.04)


def test_dead_zone_does_not_apply_at_the_window_open():
    """At the open the distance from the strike is zero for everyone."""
    decision = decide(
        context=make_context(
            seconds_elapsed=5.0,
            eval_mode="open",
            features=make_features(dist_from_window_open_bps=0.0),
        ),
        verdict=make_verdict(),
        settings=_settings(),
    )
    assert isinstance(decision, Signal)
    assert all(check.name != "dead_zone" for check in decision.checks)


def test_dead_zone_refuses_a_mid_window_coin_flip():
    decision = decide(
        context=make_context(
            seconds_elapsed=150.0,
            eval_mode="recheck",
            features=make_features(dist_from_window_open_bps=0.4),
        ),
        verdict=make_verdict(),
        settings=_settings(),
    )
    assert isinstance(decision, Refusal)
    assert decision.reason == "dead_zone"


def test_dead_zone_passes_once_the_window_has_moved():
    decision = decide(
        context=make_context(
            seconds_elapsed=150.0,
            eval_mode="recheck",
            features=make_features(dist_from_window_open_bps=4.0),
        ),
        verdict=make_verdict(),
        settings=_settings(),
    )
    assert isinstance(decision, Signal)


def test_data_gaps_about_price_or_market_block_a_signal():
    decision = decide(
        context=make_context(data_gaps=("polymarket prices from 'gamma'; not what you would pay",)),
        verdict=make_verdict(),
        settings=_settings(),
    )
    assert isinstance(decision, Refusal)
    assert decision.reason == "data_gaps"


def test_unrelated_data_gaps_do_not_block_a_signal():
    """An unseeded events file is a gap worth reporting, not a reason to refuse."""
    decision = decide(
        context=make_context(data_gaps=("events.yaml has no events seeded; EVENT regime is inert",)),
        verdict=make_verdict(),
        settings=_settings(),
    )
    assert isinstance(decision, Signal)


def test_down_direction_uses_the_down_side_pricing():
    decision = decide(
        context=make_context(),
        verdict=make_verdict(
            direction="DOWN",
            p_dir=0.72,
            probabilities={"UP": 0.28, "DOWN": 0.72},
        ),
        settings=_settings(),
    )
    assert isinstance(decision, Signal)
    assert decision.direction == "DOWN"
    assert decision.ask == pytest.approx(0.43)
    assert decision.edge == pytest.approx(0.72 - 0.43)
    assert decision.p_other == pytest.approx(0.28)
