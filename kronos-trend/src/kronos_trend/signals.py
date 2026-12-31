"""Turning a forecast into a direction, and measuring whether it knows anything.

The audit comes first: if the forecast direction does not match what happened next, no stop,
target or position size can rescue it.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from statistics import mean

import numpy as np
from backtest_core.strategy_rules import LONG, SHORT

from .kronos_model import Forecast

NEUTRAL = "NEUTRAL"


@dataclass(frozen=True)
class Signal:
    index: int
    label: str
    # The predicted move in units of ATR.
    ratio: float
    atr_value: float


def _label(ratio: float, k_atr: float) -> str:
    if ratio >= k_atr:
        return LONG
    if ratio <= -k_atr:
        return SHORT
    return NEUTRAL


def _ratio(forecast: Forecast, atr_value: float | None) -> float:
    """Predicted move divided by ATR.  Zero, so no trade, when there is no ATR yet."""
    if not atr_value or not forecast.anchor_close:
        return 0.0
    return forecast.mean_predicted_return / (atr_value / forecast.anchor_close)


def classify(*, index: int, forecast: Forecast, atr_value: float | None, k_atr: float) -> Signal:
    """The pre-registered mapping described in `config.KronosSignal`."""
    ratio = _ratio(forecast, atr_value)
    return Signal(index, _label(ratio, k_atr), ratio, atr_value or 0.0)


@dataclass(frozen=True)
class ForecastAudit:
    """Forecast quality with no trading layer involved."""

    n: int = 0
    hits: int = 0
    hit_rate: float | None = None
    hit_rate_ci: tuple[float, float] | None = None
    # How often the price rose, which is what always answering "up" would score.
    up_share: float | None = None
    correlation: float | None = None
    correlation_ci: tuple[float, float] | None = None
    mae_bps: float | None = None
    mae_zero_bps: float | None = None
    mean_r_pred_bps: float | None = None
    mean_realised_bps: float | None = None
    abs_r_pred_over_atr: float | None = None


def _correlation(predicted: np.ndarray, realised: np.ndarray) -> float | None:
    if len(predicted) < 3 or predicted.std() == 0 or realised.std() == 0:
        return None
    return float(np.corrcoef(predicted, realised)[0, 1])


def block_resamples(
    count: int, block: int, *, draws: int = 2_000, seed: int = 7
) -> list[np.ndarray]:
    """Index sets for a moving-block bootstrap.

    Forecasts made on neighbouring bars look at almost the same future, so they succeed and
    fail together.  Resampling single bars would treat thousands of near-copies as separate
    evidence and make the interval several times too narrow.
    """
    rng = np.random.default_rng(seed)
    blocks = -(-count // block)
    starts = rng.integers(0, count - block + 1, (draws, blocks))
    return [(row[:, None] + np.arange(block)).ravel()[:count] for row in starts]


def audit_forecasts(
    forecasts: list[Forecast], *, atr_value_by_ms: dict[int, float], horizon: int
) -> ForecastAudit:
    """Score every forecast whose whole horizon has happened."""
    scored = sorted(
        (f for f in forecasts if len(f.realised_close) == horizon), key=lambda f: f.bar_ms
    )
    if not scored:
        return ForecastAudit()
    predicted = np.array([f.mean_predicted_return for f in scored])
    realised = np.array([f.realised_return for f in scored])
    hits = np.sign(predicted) == np.sign(realised)
    ratios = [abs(_ratio(f, atr_value_by_ms.get(f.bar_ms))) for f in scored]

    hit_rate_ci = correlation_ci = None
    block = 2 * horizon
    if len(scored) >= 5 * block:
        samples = block_resamples(len(scored), block)
        hit_rate_ci = _percentiles([hits[sample].mean() for sample in samples])
        correlations = [_correlation(predicted[s], realised[s]) for s in samples]
        correlation_ci = _percentiles([value for value in correlations if value is not None])
    return ForecastAudit(
        n=len(scored),
        hits=int(hits.sum()),
        hit_rate=float(hits.mean()),
        hit_rate_ci=hit_rate_ci,
        up_share=float((realised > 0).mean()),
        correlation=_correlation(predicted, realised),
        correlation_ci=correlation_ci,
        mae_bps=float(np.abs(predicted - realised).mean() * 1e4),
        mae_zero_bps=float(np.abs(realised).mean() * 1e4),
        mean_r_pred_bps=float(predicted.mean() * 1e4),
        mean_realised_bps=float(realised.mean() * 1e4),
        abs_r_pred_over_atr=mean(ratios),
    )


def _percentiles(values: list[float]) -> tuple[float, float] | None:
    if not values:
        return None
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


@dataclass(frozen=True)
class YearRow:
    year: int
    n: int
    mean_predicted: float
    mean_realised: float
    hit_rate: float


@dataclass(frozen=True)
class Momentum:
    """Whether the forecasts continue the recent move or reverse it."""

    predicted_after: float | None
    realised_after: float | None
    years: list[YearRow]


def momentum(forecasts: list[Forecast], closes: dict[int, float], *, horizon: int) -> Momentum:
    """Correlate the last `horizon` bars' return with what was predicted, and what happened."""
    times = sorted(closes)
    position = {ts: index for index, ts in enumerate(times)}
    rows = []
    for forecast in forecasts:
        index = position[forecast.bar_ms]
        if index < horizon or len(forecast.realised_close) != horizon:
            continue
        trailing = forecast.anchor_close / closes[times[index - horizon]] - 1.0
        year = datetime.fromtimestamp(forecast.bar_ms / 1000, tz=UTC).year
        rows.append((year, trailing, forecast.mean_predicted_return, forecast.realised_return))
    if not rows:
        return Momentum(None, None, [])
    data = np.array(rows)
    years = []
    for year in sorted(set(data[:, 0])):
        part = data[data[:, 0] == year]
        years.append(
            YearRow(
                year=int(year),
                n=len(part),
                mean_predicted=float(part[:, 2].mean()),
                mean_realised=float(part[:, 3].mean()),
                hit_rate=float((np.sign(part[:, 2]) == np.sign(part[:, 3])).mean()),
            )
        )
    return Momentum(
        predicted_after=_correlation(data[:, 1], data[:, 2]),
        realised_after=_correlation(data[:, 1], data[:, 3]),
        years=years,
    )


@dataclass(frozen=True)
class Selectivity:
    """How many bars each threshold would choose, and in which direction."""

    k_atr: float
    longs: int = 0
    shorts: int = 0
    neutral: int = 0

    @property
    def directional(self) -> int:
        return self.longs + self.shorts

    @property
    def share(self) -> float:
        total = self.longs + self.shorts + self.neutral
        return self.directional / total if total else 0.0


def selectivity_sweep(
    signals: list[Signal], thresholds: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
) -> list[Selectivity]:
    """Re-label every bar at each threshold, without running the model again."""
    out = []
    for k in thresholds:
        labels = Counter(_label(signal.ratio, k) for signal in signals)
        out.append(Selectivity(k, labels[LONG], labels[SHORT], labels[NEUTRAL]))
    return out


@dataclass(frozen=True)
class SeedStability:
    """How much the signal depends on the random seed rather than on the market."""

    n: int = 0
    label_changes: int = 0
    direction_flips: int = 0
    mean_abs_delta_bps: float | None = None

    @property
    def change_rate(self) -> float | None:
        return self.label_changes / self.n if self.n else None


def seed_stability(
    first: list[Forecast], second: list[Forecast], *, k_atr: float, atr_by_ms: dict[int, float]
) -> SeedStability:
    """Compare two runs over the same bars with different seeds."""
    by_ms = {forecast.bar_ms: forecast for forecast in second}
    pairs = [(a, by_ms[a.bar_ms]) for a in first if a.bar_ms in by_ms]
    if not pairs:
        return SeedStability()

    def label(forecast: Forecast) -> str:
        return _label(_ratio(forecast, atr_by_ms.get(forecast.bar_ms)), k_atr)

    labels = [(label(a), label(b)) for a, b in pairs]
    return SeedStability(
        n=len(pairs),
        label_changes=sum(a != b for a, b in labels),
        direction_flips=sum({a, b} == {LONG, SHORT} for a, b in labels),
        mean_abs_delta_bps=mean(
            abs(a.mean_predicted_return - b.mean_predicted_return) * 1e4 for a, b in pairs
        ),
    )
