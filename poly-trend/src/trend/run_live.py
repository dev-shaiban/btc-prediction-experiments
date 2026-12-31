"""The live loop: one evaluation per closed hourly bar.

It prints each setup with its stop, target and size, and appends every bar to the journal.
It holds no exchange key and never places an order.

The signal comes from the same pre-registered rule the backtest measured.  Its averages are
started from the last 250 4-hour bars rather than two years, so a value can differ slightly.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from backtest_core.display import console
from backtest_core.features import build_feature_series
from backtest_core.feeds.klines import INTERVAL_MS, fetch_klines
from backtest_core.risk import INITIAL_EQUITY, plan_trade
from backtest_core.strategy_rules import generate_candidates

from .clock import Clock
from .config import Settings
from .journal import Journal

HOUR_MS = INTERVAL_MS["1h"]
OPEN_OFFSET_S = 5.0


def next_hour_ms(now_ms: int, offset_s: float = OPEN_OFFSET_S) -> int:
    """The next hour boundary plus a few seconds, at or after `now_ms`."""
    boundary = (now_ms // HOUR_MS) * HOUR_MS
    candidate = boundary + int(offset_s * 1000)
    return candidate if candidate > now_ms else candidate + HOUR_MS


@dataclass
class LiveStats:
    evaluations: int = 0
    setups: int = 0
    skipped: int = 0
    failures: int = 0

    def summary(self) -> str:
        return (
            f"{self.evaluations} bars watched, {self.setups} setups found, "
            f"{self.skipped} already seen, {self.failures} failed"
        )


def evaluate_once(settings: Settings, *, clock: Clock) -> dict | None:
    """One evaluation of the most recently closed hourly bar."""
    now_ms = clock.now_ms()
    bars_1h = fetch_klines(
        settings.instrument, settings.symbol, "1h", limit=400, timeout=settings.http_timeout_s
    )
    bars_4h = fetch_klines(
        settings.instrument, settings.symbol, "4h", limit=250, timeout=settings.http_timeout_s
    )
    closed_1h = [bar for bar in bars_1h if bar.close_time_ms < now_ms]
    closed_4h = [bar for bar in bars_4h if bar.close_time_ms < now_ms]
    if len(closed_1h) < 60 or len(closed_4h) < 60:
        return None

    features = build_feature_series(closed_1h, closed_4h, rules=settings.rules)
    candidates = generate_candidates(bars=closed_1h, features=features, rules=settings.rules)
    last_index = len(closed_1h) - 1
    candidate = candidates.get(last_index)
    bar = closed_1h[last_index]

    record = {
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "bar_close_utc": datetime.fromtimestamp(bar.close_time_ms / 1000, tz=UTC).isoformat(),
        "symbol": settings.symbol,
        "instrument": settings.instrument.name,
        "close": bar.close,
        "atr_1h": features.atr_1h[last_index],
        "bias_4h": features.bias_4h[last_index],
        "efficiency_ratio": features.efficiency_1h[last_index],
        "setup": None,
    }

    if candidate is not None:
        plan = plan_trade(
            direction=candidate.direction,
            entry_price=bar.close,
            atr=candidate.atr,
            rules=settings.rules,
            equity=INITIAL_EQUITY,
            risk_pct=settings.risk_pct,
            max_leverage=settings.max_leverage,
        )
        record["setup"] = {
            "direction": candidate.direction,
            "reason": candidate.reason,
            "entry_reference": bar.close,
            "stop": plan.stop,
            "target": plan.target,
            "reward_risk": plan.reward_risk,
            "risk_amount_per_10k": plan.risk_amount,
            "notional_per_10k": plan.notional,
            "capped": plan.capped,
        }
    return record


def run_live(
    settings: Settings,
    *,
    max_cycles: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
    evaluate: Callable[..., dict | None] = evaluate_once,
) -> LiveStats:
    clock = Clock(
        base_url=settings.instrument.base_url,
        time_path=settings.instrument.time_path,
        timeout=settings.http_timeout_s,
    )
    journal = Journal(settings.journal_path)
    seen = {str(record.get("bar_close_utc")) for record in journal.records()}
    stats = LiveStats()
    cycles = 0

    console.print(
        f"[bold]watching {settings.symbol} {settings.instrument.name} every hour[/bold] "
        f"[dim]rules {settings.rules.fingerprint()}, "
        f"risk {settings.risk_pct:.1%}/trade, stop {settings.rules.sl_atr}xATR, "
        f"target {settings.rules.tp_atr}xATR[/dim]"
    )
    console.print("[dim]prints and journals only: no keys, no orders. Ctrl+C to stop.[/dim]")

    try:
        while True:
            if max_cycles is not None and cycles >= max_cycles:
                break
            cycles += 1
            now_ms = clock.now_ms()
            delay = (next_hour_ms(now_ms) - now_ms) / 1000
            if delay > 0:
                sleep(delay)

            stats.evaluations += 1
            try:
                record = evaluate(settings, clock=clock)
            except Exception as exc:  # a dead feed must not kill the loop
                stats.failures += 1
                console.print(f"[red]evaluation failed:[/red] {type(exc).__name__}: {exc}")
                continue
            if record is None:
                stats.failures += 1
                console.print("[red]not enough closed bars to evaluate[/red]")
                continue

            key = str(record["bar_close_utc"])
            if key in seen:
                stats.skipped += 1
                console.print(f"[dim]{record['bar_close_utc'][:16]} already recorded[/dim]")
                continue
            seen.add(key)
            journal.append(record)

            setup = record.get("setup")
            if setup:
                stats.setups += 1
                console.print(
                    f"[bold green]{record['bar_close_utc'][:16]}Z  "
                    f"{setup['direction']}  {record['symbol']}[/bold green]  "
                    f"entry {setup['entry_reference']:,.0f}  "
                    f"stop {setup['stop']:,.0f}  target {setup['target']:,.0f}  "
                    f"({setup['reward_risk']:.1f}R)"
                )
                console.print(
                    f"[dim]  risk {setup['risk_amount_per_10k']:,.0f} per $10k equity, "
                    f"notional {setup['notional_per_10k']:,.0f}"
                    + ("  (leverage cap bound)" if setup["capped"] else "")
                    + f"  reason {setup['reason']}[/dim]"
                )
            else:
                console.print(
                    f"[dim]{record['bar_close_utc'][:16]}Z  no setup  "
                    f"(4h bias {record['bias_4h']}, ATR "
                    f"{(record['atr_1h'] or 0) / record['close']:.3%})[/dim]"
                )
    except KeyboardInterrupt:
        console.print("\n[dim]stopped[/dim]")

    console.print(f"[dim]{stats.summary()}[/dim]")
    return stats
