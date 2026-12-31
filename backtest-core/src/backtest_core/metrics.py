"""Performance metrics, and the uncertainty attached to them.

A win rate or Sharpe computed from a few hundred trades is a point estimate with a wide
interval around it.  Everything here that can carry an interval does.

Costs are reported separately from gross P&L on purpose: the fee and funding drag is the
part a backtest can most easily hide, and on a strategy holding for days it is the part
most likely to decide the outcome.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from statistics import mean, pstdev

import numpy as np

from .engine import EngineResult
from .feeds.klines import DAY_MS


@dataclass
class Metrics:
    name: str
    trades: int = 0
    wins: int = 0
    losses: int = 0
    win_rate: float | None = None
    win_rate_ci: tuple[float, float] | None = None
    avg_win_r: float | None = None
    avg_loss_r: float | None = None
    expectancy_r: float | None = None
    expectancy_ci: tuple[float, float] | None = None
    profit_factor: float | None = None
    net_pnl: float = 0.0
    net_pnl_pct: float = 0.0
    gross_pnl: float = 0.0
    fees_paid: float = 0.0
    funding_paid: float = 0.0
    max_drawdown_pct: float | None = None
    sharpe: float | None = None
    sortino: float | None = None
    exposure_pct: float = 0.0
    avg_hold_hours: float | None = None
    # Per trade, in units of the amount risked, so a shrinking account does not distort them.
    avg_gross_r: float | None = None
    avg_fee_r: float | None = None

    @property
    def break_even_win_rate(self) -> float | None:
        """The win rate at which the realised average win and loss would cancel out."""
        if self.avg_win_r is None or self.avg_loss_r is None:
            return None
        return -self.avg_loss_r / (self.avg_win_r - self.avg_loss_r)


def bootstrap_ci(
    values: list[float], *, draws: int = 10_000, seed: int = 7
) -> tuple[float, float] | None:
    """95% percentile bootstrap interval for the mean.

    Seeded, so a rerun cannot look better by luck.  It treats the values as independent,
    which is fair for trades (one position at a time) but not for overlapping forecasts.
    """
    if len(values) < 3:
        return None
    rng = np.random.default_rng(seed)
    data = np.asarray(values, dtype=float)
    # In chunks, so a long trade list does not need gigabytes.
    chunks = 10
    means = np.concatenate(
        [
            data[rng.integers(0, len(data), (draws // chunks, len(data)))].mean(axis=1)
            for _ in range(chunks)
        ]
    )
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% interval for a proportion that stays sensible on small samples."""
    if total <= 0:
        return None
    rate = successes / total
    denominator = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total**2)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def daily_equity(
    equity_curve: list[tuple[int, float]], start_ms: int, end_ms: int
) -> list[tuple[int, float]]:
    """Equity sampled at each day's end, forward-filled from trade closes."""
    if not equity_curve:
        return []
    out: list[tuple[int, float]] = []
    cursor = 0
    current = equity_curve[0][1]
    day = (start_ms // DAY_MS) * DAY_MS
    while day <= end_ms:
        day_end = day + DAY_MS
        while cursor < len(equity_curve) and equity_curve[cursor][0] < day_end:
            current = equity_curve[cursor][1]
            cursor += 1
        out.append((day, current))
        day = day_end
    return out


def sharpe_and_sortino(daily: list[tuple[int, float]]) -> tuple[float | None, float | None]:
    if len(daily) < 3:
        return None, None
    returns = []
    for index in range(1, len(daily)):
        previous = daily[index - 1][1]
        if previous:
            returns.append(daily[index][1] / previous - 1.0)
    if len(returns) < 2:
        return None, None
    sd = pstdev(returns)
    mu = mean(returns)
    sharpe = (mu / sd * math.sqrt(365)) if sd > 0 else None
    downside = [value for value in returns if value < 0]
    if downside:
        dd = math.sqrt(sum(value**2 for value in downside) / len(downside))
        sortino = (mu / dd * math.sqrt(365)) if dd > 0 else None
    else:
        sortino = None
    return sharpe, sortino


def max_drawdown_pct(daily: list[tuple[int, float]]) -> float | None:
    """Peak-to-trough decline as a percentage (not a fraction), per the name."""
    if not daily:
        return None
    peak = daily[0][1]
    worst = 0.0
    for _day, equity in daily:
        peak = max(peak, equity)
        if peak > 0:
            worst = min(worst, equity / peak - 1.0)
    return abs(worst) * 100


def compute_metrics(
    name: str,
    result: EngineResult,
    *,
    start_ms: int,
    end_ms: int,
) -> Metrics:
    trades = result.trades
    metrics = Metrics(
        name=name,
        trades=len(trades),
        gross_pnl=sum(t.gross_pnl for t in trades),
        fees_paid=sum(t.entry_fee + t.exit_fee for t in trades),
        funding_paid=sum(t.funding for t in trades),
        net_pnl=result.final_equity - result.initial_equity,
        net_pnl_pct=(
            (result.final_equity / result.initial_equity - 1.0) * 100
            if result.initial_equity
            else 0.0
        ),
        exposure_pct=result.exposure_pct * 100,
    )
    if not trades:
        return metrics

    r_values = [t.r_multiple for t in trades]
    wins = [t for t in trades if t.is_win]
    losses = [t for t in trades if not t.is_win]
    metrics.wins = len(wins)
    metrics.losses = len(losses)
    metrics.win_rate = len(wins) / len(trades)
    metrics.win_rate_ci = bootstrap_ci([1.0 if t.is_win else 0.0 for t in trades])
    metrics.expectancy_r = mean(r_values)
    metrics.expectancy_ci = bootstrap_ci(r_values)
    metrics.avg_win_r = mean([t.r_multiple for t in wins]) if wins else None
    metrics.avg_loss_r = mean([t.r_multiple for t in losses]) if losses else None
    gross_wins = sum(t.net_pnl for t in wins)
    gross_losses = abs(sum(t.net_pnl for t in losses))
    metrics.profit_factor = (gross_wins / gross_losses) if gross_losses else None
    metrics.avg_hold_hours = mean([t.hold_hours for t in trades])
    metrics.avg_gross_r = mean([t.gross_r for t in trades])
    metrics.avg_fee_r = mean([(t.entry_fee + t.exit_fee) / t.risk_amount for t in trades])
    daily = daily_equity(result.equity_curve, start_ms, end_ms)
    metrics.max_drawdown_pct = max_drawdown_pct(daily)
    metrics.sharpe, metrics.sortino = sharpe_and_sortino(daily)
    return metrics


def brier_score(pairs: list[tuple[float, float]]) -> float | None:
    """Brier score for stated probabilities against realised binary outcomes.

    0.25 is what an uninformative "always 0.5" scores.  Anything above that means the
    stated confidence is worse than saying nothing, which is worth knowing before it is
    used to size anything.
    """
    if not pairs:
        return None
    return sum((p - outcome) ** 2 for p, outcome in pairs) / len(pairs)


def calibration_table(
    pairs: list[tuple[float, float]],
    edges: Sequence[float] = (0.0, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1.01),
) -> list[tuple[str, int, float | None, float | None, float | None]]:
    """Stated probability vs realised frequency, bucketed."""
    out = []
    for low, high in pairwise(edges):
        group = [(p, o) for p, o in pairs if low <= p < high]
        if not group:
            out.append((f"{low:.2f}-{high:.2f}", 0, None, None, None))
            continue
        mean_p = mean([p for p, _ in group])
        realised = mean([o for _, o in group])
        out.append((f"{low:.2f}-{high:.2f}", len(group), mean_p, realised, realised - mean_p))
    return out
