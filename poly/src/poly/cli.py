"""Command line entry points."""

from __future__ import annotations

import argparse
import json
import sys

from .config import Settings, load_settings
from .decision import decide
from .display import (
    console,
    render_context,
    render_decision,
    render_jev,
    render_report,
    render_state,
)
from .jev import ask
from .state import StateError, load_context, to_jev_state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="poly",
        description="5-minute BTC up/down signal rig (Binance + Polymarket -> Jev)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_state = sub.add_parser(
        "state", help="assemble and print the current window's state (no Jev call)"
    )
    p_state.add_argument("--json", action="store_true", help="print only the state JSON")
    p_state.add_argument("--no-state", action="store_true", help="skip the state JSON dump")
    p_state.add_argument("--no-gaps", action="store_true", help="skip the data-gap list")

    p_once = sub.add_parser(
        "once", help="one full evaluation for the current window (calls Jev, no journal)"
    )
    p_once.add_argument("--json", action="store_true", help="print machine-readable output")
    p_once.add_argument("--state", action="store_true", help="also dump the state sent")

    p_run = sub.add_parser(
        "run", help="watch every 5-minute window and print signals as they appear"
    )
    p_run.add_argument(
        "--recheck",
        action="store_true",
        help="also evaluate each window at +150s, where the window has already moved",
    )
    p_run.add_argument(
        "--dry-run",
        action="store_true",
        help="assemble state and schedule without calling the model or journaling",
    )
    p_run.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="stop after this many scheduling cycles (for testing)",
    )

    p_backtest = sub.add_parser(
        "backtest",
        help="replay history with no lookahead and report hit rate, calibration and PnL",
    )
    p_backtest.add_argument("--days", type=float, default=3.0, help="how far back to replay")
    p_backtest.add_argument(
        "--limit", type=int, default=None, help="use only the last N windows"
    )
    p_backtest.add_argument(
        "--eval-offset",
        type=float,
        default=2.0,
        help="seconds into the window to evaluate at",
    )
    p_backtest.add_argument(
        "--half-spread",
        type=float,
        default=0.005,
        help="assumed half-spread added to the replayed mid to approximate the ask",
    )
    p_backtest.add_argument("--workers", type=int, default=4, help="concurrent model calls")
    p_backtest.add_argument("--no-ablations", action="store_true", help="skip block ablations")
    p_backtest.add_argument("--no-cache", action="store_true", help="ignore the on-disk cache")
    p_backtest.add_argument("--csv", default=None, help="write per-window results to this CSV")

    sub.add_parser(
        "report",
        help="score the live journal: hit rate, calibration and PnL on settled windows",
    )

    args = parser.parse_args(argv)
    settings = load_settings()

    if args.command == "state":
        return _cmd_state(settings, args)
    if args.command == "once":
        return _cmd_once(settings, args)
    if args.command == "run":
        return _cmd_run(settings, args)
    if args.command == "backtest":
        return _cmd_backtest(settings, args)
    if args.command == "report":
        return _cmd_report(settings)

    parser.error(f"unknown command {args.command!r}")
    return 2


def _cmd_state(settings: Settings, args: argparse.Namespace) -> int:
    try:
        context = load_context(settings)
    except StateError as exc:
        console.print(f"[red]cannot evaluate this window: {exc}[/red]")
        return 2

    state = to_jev_state(context, settings)
    if args.json:
        json.dump(state, sys.stdout, indent=2, default=str)
        sys.stdout.write("\n")
        return 0

    render_context(context, notes=not args.no_gaps)
    if not args.no_state:
        render_state(state)
    return 0


def _cmd_once(settings: Settings, args: argparse.Namespace) -> int:
    """One evaluation, without writing to the journal.

    Deliberately journal-free: ad-hoc runs should not contaminate the live record that
    the report and the calibration analysis are built from.
    """
    try:
        context = load_context(settings)
    except StateError as exc:
        console.print(f"[red]cannot evaluate this window: {exc}[/red]")
        return 2

    state = to_jev_state(context, settings)
    result = ask(state, settings=settings)
    decision = (
        decide(context=context, verdict=result.verdict, settings=settings)
        if result.ok and result.verdict is not None
        else None
    )

    if args.json:
        json.dump(
            {
                "window": {
                    "start_utc": context.window_start_utc.isoformat(),
                    "end_utc": context.window_end_utc.isoformat(),
                    "seconds_elapsed": round(context.seconds_elapsed, 1),
                    "eval_point": context.eval_mode,
                },
                "price": context.last_price,
                "regime": context.regime.label,
                "data_gaps": list(context.data_gaps),
                "jev": {
                    "ok": result.ok,
                    "error": result.error,
                    "direction": result.verdict.direction if result.verdict else None,
                    "p_dir": result.verdict.p_dir if result.verdict else None,
                    "probabilities": result.verdict.probabilities if result.verdict else None,
                    "confidence": result.verdict.confidence if result.verdict else None,
                    "push": result.verdict.push if result.verdict else None,
                    "input_tokens": result.input_tokens,
                    "latency_ms": result.latency_ms,
                },
                "decision": (
                    {
                        "kind": type(decision).__name__.lower(),
                        "reason": getattr(decision, "reason", None),
                        "detail": getattr(decision, "detail", None),
                        "direction": getattr(decision, "direction", None),
                        "ask": getattr(decision, "ask", None),
                        "edge": getattr(decision, "edge", None),
                        "shares_per_100": getattr(decision, "shares_per_100", None),
                        "ev_per_100": getattr(decision, "ev_per_100", None),
                        "kelly": getattr(decision, "kelly", None),
                    }
                    if decision
                    else None
                ),
                "timings_ms": context.timings_ms,
            },
            sys.stdout,
            indent=2,
            default=str,
        )
        sys.stdout.write("\n")
        return 0 if result.ok else 3

    render_context(context)
    if args.state:
        render_state(state)
    render_jev(result)
    if decision is not None:
        render_decision(decision)
    return 0 if result.ok else 3


def _cmd_run(settings: Settings, args: argparse.Namespace) -> int:
    from .loop import run

    stats = run(
        settings,
        recheck=args.recheck,
        dry_run=args.dry_run,
        max_cycles=args.max_cycles,
    )
    return 0 if stats.failures == 0 else 3


def _cmd_backtest(settings: Settings, args: argparse.Namespace) -> int:
    from .backtest import run_backtest
    from .display import render_backtest_report

    result = run_backtest(
        settings,
        days=args.days,
        eval_offset_s=args.eval_offset,
        limit=args.limit,
        assume_half_spread=args.half_spread,
        ablations=not args.no_ablations,
        workers=args.workers,
        use_cache=not args.no_cache,
        progress=lambda message: console.print(f"[dim]{message}[/dim]"),
    )
    render_backtest_report(result)

    calls = len(result.results) + sum(len(v) for v in result.ablations.values()) + len(
        result.ablation_baseline
    )
    tokens = sum(r.input_tokens or 0 for r in result.results)
    console.print(
        f"[dim]{calls} model calls, ~{tokens:,} input tokens on the main pass "
        f"(about ${tokens * 0.042 / 1e6:.4f})[/dim]"
    )

    if args.csv:
        _write_backtest_csv(result, args.csv)
        console.print(f"[dim]per-window results written to {args.csv}[/dim]")
    return 0


def _cmd_report(settings: Settings) -> int:
    from .report import settle

    report = settle(settings, timeout=settings.http_timeout_s)
    render_report(report)
    return 0


def _write_backtest_csv(result, path: str) -> None:
    import csv
    from dataclasses import asdict

    rows = [asdict(r) for r in result.results]
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
