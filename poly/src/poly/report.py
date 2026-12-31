"""Live forward record: what the signals actually did.

The backtest answers "would this have worked on history"; this answers "is it working
now".  Both score the same metrics so the two can be compared directly, and the metric
that matters is the same in both: the hit rate on signal windows against the mean ask
actually paid, because the ask is what has to be overcome to break even.

Outcomes are filled in after the fact from Binance 1-second candles using the market's
own settlement definition, and are cached, because a settled window never changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from .config import Settings
from .journal import Journal
from .labels import Label, fetch_label

WINDOW_MS = 300_000


@dataclass
class SettledRecord:
    """A journal record with its outcome resolved."""

    record: dict
    label: Label | None

    @property
    def window_start_ms(self) -> int:
        return int(self.record["window_start_ms"])

    @property
    def direction(self) -> str | None:
        return (self.record.get("jev") or {}).get("direction")

    @property
    def p_dir(self) -> float | None:
        return (self.record.get("jev") or {}).get("p_dir")

    @property
    def p_up(self) -> float | None:
        probabilities = (self.record.get("jev") or {}).get("probabilities") or {}
        return probabilities.get("UP")

    @property
    def push(self) -> float | None:
        return (self.record.get("jev") or {}).get("push")

    @property
    def is_signal(self) -> bool:
        return (self.record.get("decision") or {}).get("kind") == "signal"

    @property
    def reason(self) -> str | None:
        return (self.record.get("decision") or {}).get("reason")

    @property
    def ask(self) -> float | None:
        decision = self.record.get("decision") or {}
        if decision.get("kind") == "signal":
            return decision.get("ask")
        return None

    @property
    def regime(self) -> str:
        return (self.record.get("regime") or {}).get("label", "UNKNOWN")

    @property
    def outcome(self) -> str | None:
        return self.label.outcome if self.label else None

    @property
    def correct(self) -> bool | None:
        if self.direction is None or self.outcome is None:
            return None
        return self.direction == self.outcome

    @property
    def pnl_per_100(self) -> float | None:
        if not self.is_signal or self.correct is None or not self.ask:
            return None
        return 100.0 * (1.0 / self.ask - 1.0) if self.correct else -100.0


@dataclass
class Report:
    settled: list[SettledRecord] = field(default_factory=list)
    unresolved: int = 0
    by_reason: dict[str, int] = field(default_factory=dict)

    @property
    def signals(self) -> list[SettledRecord]:
        return [r for r in self.settled if r.is_signal]

    @property
    def decidable(self) -> list[SettledRecord]:
        return [r for r in self.settled if r.correct is not None]

    @property
    def hit_rate(self) -> float | None:
        decided = self.decidable
        if not decided:
            return None
        return sum(1 for r in decided if r.correct) / len(decided)

    @property
    def signal_hit_rate(self) -> float | None:
        signals = [r for r in self.signals if r.correct is not None]
        if not signals:
            return None
        return sum(1 for r in signals if r.correct) / len(signals)

    @property
    def break_even(self) -> float | None:
        asks = [r.ask for r in self.signals if r.ask]
        return sum(asks) / len(asks) if asks else None

    @property
    def pnl_per_100(self) -> float | None:
        pnls = [r.pnl_per_100 for r in self.signals if r.pnl_per_100 is not None]
        return sum(pnls) / len(pnls) if pnls else None

    @property
    def breach(self) -> float | None:
        """Hit rate minus break-even: the margin that decides whether this works."""
        if self.signal_hit_rate is None or self.break_even is None:
            return None
        return self.signal_hit_rate - self.break_even


def settle(
    settings: Settings,
    *,
    now_ms: int | None = None,
    timeout: float | None = None,
    labels_cache: dict[int, Label] | None = None,
) -> Report:
    """Resolve every journaled window whose outcome is now knowable."""
    journal = Journal(settings.journal_path)
    now = now_ms if now_ms is not None else int(datetime.now(timezone.utc).timestamp() * 1000)
    cache = labels_cache if labels_cache is not None else {}

    report = Report()
    for record in journal.records():
        start_ms = int(record["window_start_ms"])
        end_ms = int(record.get("window_end_ms") or start_ms + WINDOW_MS)
        store = record.get("decision") or {}
        if store.get("kind") != "signal":
            reason = store.get("reason") or (
                "model_error" if (record.get("jev") or {}).get("ok") is False else "unknown"
            )
            report.by_reason[reason] = report.by_reason.get(reason, 0) + 1

        if end_ms + 60_000 > now:
            report.unresolved += 1
            report.settled.append(SettledRecord(record=record, label=None))
            continue

        label = cache.get(start_ms)
        if label is None:
            label = fetch_label(settings.symbol, start_ms, end_ms, timeout=timeout)
            cache[start_ms] = label
        report.settled.append(SettledRecord(record=record, label=label))
    return report
