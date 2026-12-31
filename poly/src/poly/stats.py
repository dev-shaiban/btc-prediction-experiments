"""Small statistics helpers shared by the feature and regime blocks."""

from __future__ import annotations

from collections.abc import Sequence


def stdev(sample: Sequence[float]) -> float | None:
    """Sample standard deviation, or None when it is not meaningfully defined.

    A baseline that is effectively constant has no scale to judge against, and
    dividing by floating-point jitter produces astronomically large z-scores -- a
    dead market would report every candle as a 10-sigma event.  Variation that is
    indistinguishable from rounding error is therefore treated as no variation.
    """
    if len(sample) < 2:
        return None
    mu = sum(sample) / len(sample)
    deviations = [x - mu for x in sample]
    if max(abs(d) for d in deviations) <= max(1e-12, abs(mu) * 1e-9):
        return None
    variance = sum(d * d for d in deviations) / (len(sample) - 1)
    if variance <= 0:
        return None
    return variance**0.5


def zscore(value: float, sample: Sequence[float]) -> float | None:
    """How unusual `value` is against `sample`, or None when it cannot be judged.

    `sample` should exclude `value` itself, so "unusual" is measured against the
    baseline rather than against the point being tested.
    """
    sd = stdev(sample)
    if sd is None:
        return None
    mu = sum(sample) / len(sample)
    return (value - mu) / sd


def percentile_rank(value: float, sample: Sequence[float]) -> float | None:
    """Share of `sample` at or below `value`, in [0, 1]."""
    if not sample:
        return None
    return sum(1 for x in sample if x <= value) / len(sample)
