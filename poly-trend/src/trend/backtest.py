"""Analyses specific to this experiment: the parameter grid and the model's scorecard."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from backtest_core.config import BacktestSettings
from backtest_core.engine import EngineResult, Trade
from backtest_core.history import History
from backtest_core.metrics import Metrics, wilson_interval
from backtest_core.replay import metrics_for, replay
from backtest_core.strategy_rules import Candidate

from .jev import GateVerdict


def sensitivity_grid(
    history: History,
    settings: BacktestSettings,
    *,
    sl_values: Sequence[float] = (1.2, 1.5, 1.8, 2.0),
    rr_values: Sequence[float] = (1.5, 2.0, 2.5, 3.0),
) -> dict[tuple[float, float], Metrics]:
    """The rule re-run across stop sizes and reward-to-risk ratios.

    Reported, never used to choose: the shipped parameters stay as pre-registered.
    """
    out = {}
    for sl in sl_values:
        for rr in rr_values:
            rules = replace(settings.rules, sl_atr=sl, tp_atr=sl * rr)
            result = replay(history, settings, history.candidates, rules=rules)
            out[sl, rr] = metrics_for(f"sl={sl} rr={rr}", result, history)
    return out


def thesis_sweep(
    history: History,
    settings: BacktestSettings,
    gate: dict[int, GateVerdict],
    *,
    quantiles: Sequence[float] = (0.0, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0),
) -> list[tuple[float, int, Metrics]]:
    """What each thesis threshold would have produced, from the answers already collected.

    Thresholds are quantiles of the answers actually given, so each row admits a known share
    of the setups.
    """
    theses = sorted(verdict.thesis for verdict in gate.values())
    out = []
    for quantile in quantiles if theses else ():
        threshold = theses[int(quantile * (len(theses) - 1))]
        entries: dict[int, Candidate] = {
            index: history.candidates[index]
            for index, verdict in gate.items()
            if verdict.thesis >= threshold
        }
        result = replay(history, settings, entries)
        out.append((threshold, len(entries), metrics_for(f"{threshold:.2f}", result, history)))
    return out


def scored_answers(stated: dict[int, float], trades: dict[int, Trade]) -> list[tuple[float, float]]:
    """(stated probability, 1.0 if that signal won) for every signal with an outcome."""
    return [
        (stated[index], float(trade.is_win))
        for index, trade in sorted(trades.items())
        if index in stated
    ]


def win_rate_by_fifth(
    pairs: list[tuple[float, float]], *, buckets: int = 5
) -> list[tuple[float, float, int, float]]:
    """(lowest answer, highest answer, n, win rate) for equal-sized groups by answer.

    If the top group does not win more often than the bottom one, the answers carry no
    information, whatever their calibration.
    """
    if len(pairs) < buckets * 5:
        return []
    ordered = sorted(pairs)
    out = []
    for bucket in range(buckets):
        low = len(ordered) * bucket // buckets
        high = len(ordered) * (bucket + 1) // buckets
        chunk = ordered[low:high]
        wins = sum(outcome for _stated, outcome in chunk)
        out.append((chunk[0][0], chunk[-1][0], len(chunk), wins / len(chunk)))
    return out


@dataclass(frozen=True)
class Group:
    name: str
    n: int
    win_rate: float
    win_rate_ci: tuple[float, float]
    expectancy_r: float


def group(name: str, trades: list[Trade]) -> Group | None:
    if not trades:
        return None
    wins = sum(trade.is_win for trade in trades)
    return Group(
        name=name,
        n=len(trades),
        win_rate=wins / len(trades),
        win_rate_ci=wilson_interval(wins, len(trades)),
        expectancy_r=sum(trade.r_multiple for trade in trades) / len(trades),
    )


def funding_split(history: History, result: EngineResult, *, periods: int = 4) -> list[Group]:
    """Trades split by the sign of funding at entry, then the negative ones by period.

    This split was noticed after seeing the results, so it is a hypothesis.  The test that
    matters is whether it repeats from one period to the next.
    """
    rates = {trade.entry_ms: history.funding.rate_at(trade.entry_ms) for trade in result.trades}
    negative = [t for t in result.trades if (rate := rates[t.entry_ms]) is not None and rate < 0]
    positive = [t for t in result.trades if (rate := rates[t.entry_ms]) is not None and rate >= 0]
    span = history.end_ms - history.start_ms
    groups = [group("funding >= 0", positive), group("funding < 0", negative)]
    for index in range(periods):
        low = history.start_ms + span * index // periods
        high = history.start_ms + span * (index + 1) // periods
        part = [trade for trade in negative if low <= trade.entry_ms < high]
        groups.append(group(f"  of which part {index + 1} of {periods}", part))
    return [entry for entry in groups if entry]
