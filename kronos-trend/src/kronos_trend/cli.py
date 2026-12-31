"""Command line entry points."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace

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
from backtest_core.replay import buy_and_hold, metrics_for, period_metrics, replay

from .config import load_settings
from .display import (
    render_audit,
    render_header,
    render_momentum,
    render_seed,
    render_selectivity,
    render_time_stops,
)
from .forecast_cache import model_fingerprint
from .kronos_model import VENDOR_DIR, WEIGHTS
from .pipeline import agreement_entries, entries_from_signals, run_forecasts, signals_for
from .signals import audit_forecasts, momentum, seed_stability, selectivity_sweep

BIAS_FOR = {"1h": "4h", "1d": "1w"}
DEFAULT_DAYS = {"1h": 730, "1d": 3000}
# History before the first bar, so the slow bias average is settled when trading starts.
BIAS_WARMUP_BARS = 400
SEED_AUDIT_OFFSET = 101


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kronos-trend", description="Backtest of the Kronos forecasting model on Bitcoin"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    backtest = sub.add_parser("backtest", help="forecast every bar, trade it, and report")
    backtest.add_argument("--interval", default="1d", choices=sorted(BIAS_FOR))
    backtest.add_argument("--days", type=int, default=None)
    backtest.add_argument(
        "--end", type=parse_end, default=None, help="end of the sample, e.g. 2026-10-20 (UTC)"
    )
    backtest.add_argument("--max-bars", type=int, default=None, help="only the last N bars")
    backtest.add_argument(
        "--seed-audit-bars",
        type=int,
        default=0,
        help="also forecast the last N bars with another random seed and compare",
    )
    backtest.add_argument("--force", action="store_true", help="ignore cached forecasts")
    backtest.add_argument("--json", action="store_true", help="also print the results as JSON")

    sub.add_parser("check", help="show whether the model files are in place")

    args = parser.parse_args(argv)
    settings = load_settings()
    if args.command == "check":
        return _check(settings)
    _backtest(settings, args)
    return 0


def _check(settings) -> int:
    files = {
        "model code": VENDOR_DIR / "model" / "kronos.py",
        "weights": settings.model_dir / WEIGHTS,
        "tokenizer": settings.tokenizer_dir / WEIGHTS,
    }
    missing = [name for name, path in files.items() if not path.exists()]
    for name, path in files.items():
        console.print(f"{'missing' if name in missing else 'ok':<8}{name:<11}{path}")
    if "weights" not in missing:
        console.print(f"weights fingerprint {model_fingerprint(settings.model_dir)}")
    return 1 if missing else 0


def _backtest(settings, args) -> None:
    interval = args.interval
    history = load_history(
        settings,
        interval=interval,
        bias_interval=BIAS_FOR[interval],
        days=args.days or DEFAULT_DAYS[interval],
        end_ms=args.end,
        bias_warmup_bars=BIAS_WARMUP_BARS,
        progress=note,
    )
    if len(history.bars) < settings.signal.lookback:
        raise SystemExit(
            f"only {len(history.bars)} bars; the model needs {settings.signal.lookback}"
        )
    render_header(settings, history)
    forecasts = run_forecasts(
        settings, history, force=args.force, max_bars=args.max_bars, progress=note
    )
    signals = signals_for(history, forecasts, settings)
    atr_by_ms = {
        history.bars[signal.index].open_time_ms: signal.atr_value
        for signal in signals
        if signal.atr_value
    }
    audit = audit_forecasts(forecasts, atr_value_by_ms=atr_by_ms, horizon=settings.signal.pred_len)
    render_audit(audit, bars=interval)
    closes = {bar.open_time_ms: bar.close for bar in history.bars}
    render_momentum(momentum(forecasts, closes, horizon=settings.signal.pred_len))
    render_selectivity(selectivity_sweep(signals), shipped_k=settings.signal.k_atr)

    kronos = entries_from_signals(signals)
    # The rule trades the same bars the model was asked about in a --max-bars run.
    first = signals[0].index if args.max_bars else 0
    donchian = {index: entry for index, entry in history.candidates.items() if index >= first}
    if args.max_bars:
        console.print(
            f"[yellow]only the last {args.max_bars} bars are traded, while buy and hold covers "
            "the whole sample: a smoke test, not a result[/yellow]"
        )

    kronos_result = replay(history, settings, kronos)
    render_mechanics(kronos_result)
    render_parts("Kronos by period", period_metrics(kronos_result, history))
    metrics = [
        metrics_for("Kronos", kronos_result, history),
        metrics_for("Donchian rule", replay(history, settings, donchian), history),
        metrics_for(
            "both agree", replay(history, settings, agreement_entries(kronos, donchian)), history
        ),
        buy_and_hold(history, settings),
    ]
    render_comparison(metrics)
    render_geometry(metrics)
    render_costs(metrics)

    if not args.max_bars:
        rows = []
        for bars in (12, 24, 48, 96):
            rules = replace(settings.rules, time_stop_bars=bars)
            result = replay(history, settings, kronos, rules=rules)
            rows.append((bars, metrics_for(f"{bars}", result, history)))
        render_time_stops(rows, shipped=settings.rules.time_stop_bars)

    if args.seed_audit_bars:
        other = run_forecasts(
            settings,
            history,
            seed=settings.signal.seed + SEED_AUDIT_OFFSET,
            max_bars=args.seed_audit_bars,
            progress=note,
        )
        render_seed(
            seed_stability(forecasts, other, k_atr=settings.signal.k_atr, atr_by_ms=atr_by_ms)
        )

    if args.json:
        console.print_json(
            json.dumps(
                {
                    "interval": interval,
                    "bars": len(history.bars),
                    "signal_fingerprint": settings.signal.fingerprint(),
                    "audit": asdict(audit),
                    "strategies": [asdict(m) for m in metrics],
                }
            )
        )


if __name__ == "__main__":
    raise SystemExit(main())
