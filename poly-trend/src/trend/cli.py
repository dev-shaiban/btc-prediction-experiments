"""Command line entry points."""

from __future__ import annotations

import argparse
from collections import Counter

from backtest_core.display import (
    console,
    note,
    render_comparison,
    render_costs,
    render_geometry,
    render_mechanics,
    render_parts,
)
from backtest_core.history import load_history, parse_end
from backtest_core.replay import (
    buy_and_hold,
    direction_metrics,
    metrics_for,
    period_metrics,
    replay,
    trade_each_signal,
)

from .backtest import (
    funding_split,
    group,
    scored_answers,
    sensitivity_grid,
    thesis_sweep,
    win_rate_by_fifth,
)
from .config import Settings, load_settings
from .display import (
    render_answers,
    render_calibration,
    render_fifths,
    render_grid,
    render_groups,
    render_header,
    render_thesis_sweep,
)
from .jev import decide_bars, entries_from_decisions, entries_from_gate, judge_candidates
from .positioning import fetch_open_interest, retention_days
from .run_live import run_live

# Bars skipped at the start of strategy C, so every bar it sees has full indicators.
WARMUP_BARS = 300


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="trend", description="Hourly BTC trend rule, with and without an AI model"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    backtest = sub.add_parser("backtest", help="replay hourly history and report the results")
    backtest.add_argument(
        "--strategy",
        default="a",
        choices=("a", "b", "c", "all"),
        help="a: rule only. b: rule filtered by the model. c: the model decides (b and c cost "
        "money unless the answers are cached)",
    )
    backtest.add_argument("--days", type=int, default=None, help="override BACKTEST_DAYS")
    backtest.add_argument(
        "--end", type=parse_end, default=None, help="end of the sample, e.g. 2026-10-06T08:00 UTC"
    )
    backtest.add_argument("--grid", action="store_true", help="also sweep stop and target sizes")
    backtest.add_argument(
        "--max-bars", type=int, default=None, help="strategy C: only the last N bars"
    )

    positioning = sub.add_parser(
        "positioning", help="the last month of trades, split by open interest"
    )
    positioning.add_argument("--days", type=float, default=29.0)

    run = sub.add_parser("run", help="watch each closed hourly bar and print setups")
    run.add_argument("--max-cycles", type=int, default=None, help="stop after N bars")

    args = parser.parse_args(argv)
    settings = load_settings()
    if args.command == "backtest":
        _backtest(settings, args)
    elif args.command == "positioning":
        _positioning(settings, args.days)
    else:
        run_live(settings, max_cycles=args.max_cycles)
    return 0


def _backtest(settings: Settings, args: argparse.Namespace) -> None:
    days = args.days or settings.backtest_days
    history = load_history(
        settings, interval="1h", bias_interval="4h", days=days, end_ms=args.end, progress=note
    )
    render_header(settings, history, days)
    chosen = "abc" if args.strategy == "all" else args.strategy

    metrics = []
    if "a" in chosen:
        metrics.append(_rules_only(settings, history))
    if "b" in chosen:
        metrics.append(_rules_with_filter(settings, history))
    if "c" in chosen:
        metrics.append(_model_decides(settings, history, args.max_bars))
    metrics.append(buy_and_hold(history, settings))

    render_comparison(metrics)
    render_geometry(metrics)
    render_costs(metrics)
    if args.grid:
        render_grid(sensitivity_grid(history, settings))


def _rules_only(settings: Settings, history):
    result = replay(history, settings, history.candidates)
    render_mechanics(result)
    render_parts("A by period", period_metrics(result, history))
    render_parts("A by direction", direction_metrics(result, history))
    render_groups(
        "A by funding at entry (noticed afterwards, so a hypothesis)",
        funding_split(history, result),
    )
    return metrics_for("A: rule only", result, history)


def _rules_with_filter(settings: Settings, history):
    run = judge_candidates(history, settings, progress=note)
    entries = entries_from_gate(run, history.candidates)
    render_answers(
        "strategy B filter",
        {"accepted": len(entries), "vetoed": len(run.gate) - len(entries)},
        run,
    )
    regimes = Counter(verdict.regime for verdict in run.gate.values())
    note("regimes " + "  ".join(f"{name} {count}" for name, count in sorted(regimes.items())))
    regime_failures = sum(
        verdict.regime_probability < settings.jev_regime_min for verdict in run.gate.values()
    )
    thesis_failures = sum(verdict.thesis < settings.jev_thesis_min for verdict in run.gate.values())
    note(
        f"below the regime threshold {regime_failures}, below the thesis threshold "
        f"{thesis_failures}"
    )

    # Every setup gets an outcome, including those the filter or an open trade blocked.
    outcomes = trade_each_signal(history, settings, history.candidates)
    pairs = scored_answers({i: verdict.thesis for i, verdict in run.gate.items()}, outcomes)
    render_calibration("B: thesis answer against outcome, every setup", pairs)
    render_fifths("B: win rate by thesis answer", win_rate_by_fifth(pairs))
    render_thesis_sweep(thesis_sweep(history, settings, run.gate))
    return metrics_for("B: rule + model filter", replay(history, settings, entries), history)


def _model_decides(settings: Settings, history, max_bars: int | None):
    indices = range(WARMUP_BARS, len(history.bars))
    if max_bars:
        indices = indices[-max_bars:]
    run = decide_bars(history, settings, indices, progress=note)
    render_answers(
        "strategy C decisions",
        Counter(decision.direction for decision in run.decisions.values()),
        run,
    )
    entries = entries_from_decisions(run, history, settings)
    note(
        f"{len(entries)} entries pass the volatility floor and conviction >= "
        f"{settings.jev_conviction_min:.2f}"
    )

    # The model is scored on every directional call, not only the confident ones it traded.
    every_call = entries_from_decisions(run, history, settings, min_conviction=0.0)
    outcomes = trade_each_signal(history, settings, every_call)
    pairs = scored_answers({i: d.conviction for i, d in run.decisions.items()}, outcomes)
    render_calibration("C: conviction against outcome, every directional call", pairs)
    render_fifths("C: win rate by conviction", win_rate_by_fifth(pairs))
    return metrics_for("C: model decides", replay(history, settings, entries), history)


def _positioning(settings: Settings, days: float) -> None:
    """Describe the last month.  It is one month, so it cannot settle anything."""
    reach = retention_days(settings)
    console.print(f"open interest reaches back {reach} days")
    series = fetch_open_interest(settings, days=days)
    history = load_history(
        settings, interval="1h", bias_interval="4h", days=settings.backtest_days, progress=note
    )
    trades = replay(history, settings, history.candidates).trades
    rising, falling = [], []
    for trade in trades:
        change = series.change_pct(trade.entry_ms, lookback=6)
        if change is not None:
            (rising if change > 0 else falling).append(trade)
    groups = [
        group("open interest rising over 6h", rising),
        group("open interest falling or flat over 6h", falling),
    ]
    render_groups(
        f"trades inside the open-interest window ({len(rising) + len(falling)} of {len(trades)})",
        [entry for entry in groups if entry],
    )
    console.print("[yellow]one month of trades: a description, not a result[/yellow]")


if __name__ == "__main__":
    raise SystemExit(main())
