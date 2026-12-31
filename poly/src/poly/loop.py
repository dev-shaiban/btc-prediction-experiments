"""Candle-aligned runtime loop.

Four properties matter here:

* **Alignment.**  It wakes a couple of seconds after each 5-minute boundary using the
  exchange clock, so it evaluates the window that just opened and leaves nearly the
  whole window to act on.  A drifting local clock cannot shift it onto the wrong
  window because the offset is measured against Binance and refreshed periodically.
* **One evaluation per window.**  Keys are checked against the journal, so restarting
  mid-window cannot double-count a window in the record the calibration is built from.
* **Fail-safe.**  A dead feed or a failed model call is recorded as a gap and the loop
  moves on.  Nothing is retried into the next window, because a stale judgement about
  a window that has already closed is worse than no judgement.
* **The recheck is a separate evaluation point**, journaled and scored separately: the
  open has maximum time to act but no information about the window, while +150s has
  more information and less time.  Which one is worth trading is a question for the
  backtest, not for intuition.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .clock import Clock
from .config import Settings
from .decision import Signal, decide
from .display import console, render_decision, render_jev, render_loop_line
from .jev import JevResult, ask
from .journal import Journal, build_record
from .state import StateError, load_context, to_jev_state

WINDOW_MS = 300_000
DEFAULT_OPEN_OFFSET_S = 2.0
DEFAULT_RECHECK_OFFSET_S = 150.0


@dataclass
class LoopStats:
    evaluations: int = 0
    signals: int = 0
    refusals: int = 0
    failures: int = 0
    skipped: int = 0
    state_errors: int = 0

    def summary(self) -> str:
        parts = [
            f"{self.evaluations} evaluations",
            f"{self.signals} signals",
            f"{self.refusals} refusals",
        ]
        if self.failures:
            parts.append(f"{self.failures} failed")
        if self.state_errors:
            parts.append(f"{self.state_errors} unusable windows")
        if self.skipped:
            parts.append(f"{self.skipped} already recorded")
        return ", ".join(parts)


def next_scheduled_ms(now_ms: int, offsets_s: Sequence[float]) -> int:
    """The earliest upcoming `boundary + offset` at or after `now_ms`."""
    window_start = (now_ms // WINDOW_MS) * WINDOW_MS
    candidates = [
        window_start + int(offset * 1000) for offset in offsets_s
    ] + [window_start + WINDOW_MS + int(offset * 1000) for offset in offsets_s]
    upcoming = [candidate for candidate in candidates if candidate > now_ms]
    return min(upcoming)


def scheduled_offsets(*, recheck: bool, settings: Settings) -> tuple[float, ...]:
    offsets = [DEFAULT_OPEN_OFFSET_S]
    if recheck:
        if DEFAULT_RECHECK_OFFSET_S < settings.deadzone_min_elapsed_s:
            raise ValueError(
                "the recheck offset must be at least SIGNAL_DEADZONE_MIN_ELAPSED_S, "
                "otherwise it is classified as a window-open evaluation and collides "
                "with the open record"
            )
        offsets.append(DEFAULT_RECHECK_OFFSET_S)
    return tuple(offsets)


def run(
    settings: Settings,
    *,
    clock: Clock | None = None,
    client: object | None = None,
    recheck: bool = False,
    dry_run: bool = False,
    max_cycles: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> LoopStats:
    """Run until interrupted, or for `max_cycles` scheduling cycles.

    `max_cycles` bounds loop iterations rather than completed evaluations, so the run
    terminates predictably even when most windows are skipped as already recorded.
    """
    clock = clock or Clock(timeout=settings.http_timeout_s)
    journal = Journal(settings.journal_path)
    stats = LoopStats()
    offsets = scheduled_offsets(recheck=recheck, settings=settings)
    evaluated = journal.evaluated_keys()
    cycles = 0

    if evaluated:
        console.print(
            f"[dim]resuming: {len(evaluated)} evaluations already in "
            f"{settings.journal_path.name}[/dim]"
        )
    console.print(
        f"[dim]watching {settings.symbol} every {WINDOW_MS // 60000} minutes; "
        f"evaluation points +{', +'.join(f'{o:.0f}s' for o in offsets)}"
        + (" (dry run: no model calls, no journal)" if dry_run else "")
        + "[/dim]"
    )

    try:
        while True:
            if max_cycles is not None and cycles >= max_cycles:
                break
            cycles += 1

            now_ms = clock.now_ms()
            target_ms = next_scheduled_ms(now_ms, offsets)
            delay_s = (target_ms - now_ms) / 1000
            if delay_s > 0:
                sleep(delay_s)

            try:
                context = load_context(settings, clock=clock)
            except StateError as exc:
                stats.state_errors += 1
                console.print(f"[red]window unusable:[/red] {exc}")
                continue

            key = (context.window_start_ms, context.eval_mode)
            if key in evaluated:
                # Already recorded (a restart, or a duplicate evaluation point): nothing
                # was evaluated, so this does not count against the evaluation limit.
                stats.skipped += 1
                console.print(f"[dim]{_stamp(context)} already recorded; skipping[/dim]")
                continue

            if dry_run:
                state = to_jev_state(context, settings)
                stats.evaluations += 1
                render_loop_line(context=context, result=None, decision=None)
                render_jev(JevResult(verdict=None, error="dry run: model not called"))
                console.print(f"[dim]state bytes: {len(str(state))}[/dim]")
                continue

            state = to_jev_state(context, settings)
            result = ask(state, settings=settings, client=client)
            stats.evaluations += 1
            decision = (
                decide(context=context, verdict=result.verdict, settings=settings)
                if result.ok and result.verdict is not None
                else None
            )

            record = build_record(
                context=context,
                state=state,
                result=result,
                decision=decision,
                include_state=settings.journal_full_state,
            )
            journal.append(record)
            evaluated.add(key)

            render_loop_line(context=context, result=result, decision=decision)
            if not result.ok:
                stats.failures += 1
                console.print(f"[red]  model call failed:[/red] {result.error}")
            elif isinstance(decision, Signal):
                stats.signals += 1
                render_decision(decision)
            else:
                stats.refusals += 1
    except KeyboardInterrupt:
        console.print("\n[dim]stopped[/dim]")

    console.print(f"[dim]{stats.summary()}[/dim]")
    return stats


def _stamp(context) -> str:
    return context.window_start_utc.strftime("%H:%M")
