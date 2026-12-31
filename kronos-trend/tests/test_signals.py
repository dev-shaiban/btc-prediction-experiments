"""Turning a forecast into a direction, and measuring whether it carries information."""

from __future__ import annotations

import pytest
from kronos_trend.kronos_model import Forecast
from kronos_trend.signals import (
    LONG,
    NEUTRAL,
    SHORT,
    audit_forecasts,
    classify,
    momentum,
    seed_stability,
    selectivity_sweep,
)


def make_forecast(
    *,
    bar_ms: int = 1,
    anchor: float = 100.0,
    predicted_mean: float = 100.0,
    predicted: list[float] | None = None,
    realised: list[float] | None = None,
    seed: int = 7,
) -> Forecast:
    closes = predicted if predicted is not None else [predicted_mean] * 24
    return Forecast(
        bar_ms=bar_ms,
        anchor_close=anchor,
        predicted_close=closes,
        predicted_open=list(closes),
        predicted_high=list(closes),
        predicted_low=list(closes),
        seed=seed,
        latency_ms=0,
        realised_close=realised or [],
    )


def audit(forecasts):
    return audit_forecasts(
        forecasts, atr_value_by_ms={f.bar_ms: 1.0 for f in forecasts}, horizon=24
    )


def test_classify_uses_the_mean_of_the_horizon_not_the_final_step():
    # A path that ends where it started but spends the horizon higher: the mean decides.
    predicted = [104.0] * 23 + [100.0]
    signal = classify(
        index=0,
        forecast=make_forecast(anchor=100.0, predicted=predicted, predicted_mean=104.0),
        atr_value=2.0,
        k_atr=0.5,
    )
    # The threshold is 0.5 * 2.0 / 100 = 1%, and the mean predicted return is +3.8%.
    assert signal.ratio == pytest.approx(0.038333 / 0.02, rel=1e-4)
    assert signal.label == LONG


def test_classify_is_neutral_inside_the_threshold_band():
    signal = classify(
        index=0,
        forecast=make_forecast(anchor=100.0, predicted_mean=100.5),  # +0.5%
        atr_value=2.0,  # threshold 1.0%
        k_atr=0.5,
    )
    assert signal.label == NEUTRAL


def test_classify_mirrors_for_shorts():
    signal = classify(
        index=0,
        forecast=make_forecast(anchor=100.0, predicted_mean=98.0),  # -2%
        atr_value=2.0,
        k_atr=0.5,
    )
    assert signal.label == SHORT


def test_classify_returns_neutral_when_atr_is_unavailable():
    signal = classify(
        index=0,
        forecast=make_forecast(anchor=100.0, predicted_mean=120.0),
        atr_value=None,
        k_atr=0.5,
    )
    assert signal.label == NEUTRAL, "no volatility estimate means no threshold, so no trade"


def test_selectivity_sweep_counts_are_monotone_in_the_threshold():
    signals = [
        classify(
            index=i,
            forecast=make_forecast(bar_ms=i, anchor=100.0, predicted_mean=100.0 + move),
            atr_value=2.0,
            k_atr=0.5,
        )
        for i, move in enumerate([0.2, 0.5, 1.0, 2.0, -0.3, -1.5, -3.0, 0.0])
    ]
    sweep = selectivity_sweep(signals)
    directional = [bucket.directional for bucket in sweep]
    assert directional == sorted(directional, reverse=True), "a higher bar cannot select more"
    assert sum(b.longs + b.shorts + b.neutral for b in sweep) == len(signals) * len(sweep)


def test_audit_measures_hit_rate_and_direction():
    # Four forecasts, three of which point the right way.
    forecasts = [
        make_forecast(bar_ms=1, predicted_mean=101.0, realised=[102.0] * 24),  # hit
        make_forecast(bar_ms=2, predicted_mean=99.0, realised=[98.0] * 24),  # hit
        make_forecast(bar_ms=3, predicted_mean=101.0, realised=[97.0] * 24),  # miss
        make_forecast(bar_ms=4, predicted_mean=103.0, realised=[102.0] * 24),  # hit
    ]
    result = audit(forecasts)
    assert result.n == 4
    assert result.hits == 3
    assert result.hit_rate == pytest.approx(0.75)
    assert result.correlation is not None


def test_audit_flags_a_forecast_worse_than_predicting_no_change():
    # Predicted +10% while price actually drifts -0.5%: wrong direction and wrong size, so
    # the model's error exceeds simply assuming no change.
    forecasts = [
        make_forecast(bar_ms=i, predicted_mean=110.0, realised=[99.5] * 24) for i in range(1, 9)
    ]
    result = audit(forecasts)
    assert result.hit_rate == 0.0
    assert result.mae_bps is not None and result.mae_zero_bps is not None
    assert result.mae_bps > result.mae_zero_bps


def test_audit_of_an_oracle_beats_the_zero_forecast():
    forecasts = [
        make_forecast(bar_ms=i, predicted_mean=102.0, realised=[102.0] * 24) for i in range(1, 9)
    ]
    result = audit(forecasts)
    assert result.hit_rate == 1.0
    assert result.mae_bps < result.mae_zero_bps


def test_only_forecasts_whose_horizon_has_passed_are_scored():
    done = make_forecast(bar_ms=1, predicted_mean=101.0, realised=[102.0] * 24)
    pending = make_forecast(bar_ms=2, predicted_mean=101.0, realised=[102.0] * 23)
    assert audit([done, pending]).n == 1


def test_overlapping_forecasts_do_not_count_as_independent_evidence():
    """1,200 forecasts that are right or wrong in runs of 48 are about 25 observations."""
    forecasts = [
        make_forecast(
            bar_ms=i,
            predicted_mean=101.0 + i % 3,
            realised=[102.0 if (i // 48) % 2 else 98.0] * 24,
        )
        for i in range(1_200)
    ]
    result = audit(forecasts)
    low, high = result.hit_rate_ci
    assert low < result.hit_rate < high
    independent = 2 * 1.96 * (0.25 / 1_200) ** 0.5
    assert high - low > 3 * independent


def test_momentum_is_negative_for_a_model_that_bets_on_reversals():
    closes = {i: 100.0 + 10 * ((i // 40) % 2) + i % 7 for i in range(400)}
    forecasts = [
        make_forecast(
            bar_ms=i,
            anchor=closes[i],
            predicted_mean=closes[i - 24],
            realised=[closes[i]] * 24,
        )
        for i in range(24, 376)
    ]
    assert momentum(forecasts, closes, horizon=24).predicted_after < -0.9


def test_seed_stability_detects_a_changed_signal():
    first = [make_forecast(bar_ms=i, predicted_mean=105.0) for i in range(1, 6)]
    # Same direction, slightly different magnitude: no label change at a wide threshold.
    same = [make_forecast(bar_ms=i, predicted_mean=104.5) for i in range(1, 6)]
    stable = seed_stability(first, same, k_atr=0.5, atr_by_ms={i: 1.0 for i in range(1, 6)})
    assert stable.n == 5
    assert stable.label_changes == 0
    assert stable.direction_flips == 0

    # A flip from +5% to -5% at the same bars is a direction flip.
    flipped = [make_forecast(bar_ms=i, predicted_mean=95.0) for i in range(1, 6)]
    unstable = seed_stability(first, flipped, k_atr=0.5, atr_by_ms={i: 1.0 for i in range(1, 6)})
    assert unstable.direction_flips == 5
    assert unstable.change_rate == pytest.approx(1.0)
