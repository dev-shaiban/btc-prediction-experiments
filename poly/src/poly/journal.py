"""Append-only JSONL record of every evaluation.

Every window is recorded whether or not it produced a signal, because the refusals are
the control group: without them there is no way to tell whether the thresholds are
filtering out noise or filtering out the edge.

The realized outcome is not knowable at evaluation time.  It is filled in later from
Binance 1-second candles using the market's own settlement definition (see `labels`),
which is why the journal stores the window bounds rather than an outcome.

One evaluation per (window, eval point) is enforced by `evaluated_keys`, so a restart
cannot double-count a window.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .decision import Decision, Refusal, Signal
from .jev import JevResult
from .state import WindowContext

FULL_STATE_KEY = "state"


def build_record(
    *,
    context: WindowContext,
    state: dict,
    result: JevResult,
    decision: Decision | None,
    include_state: bool = True,
) -> dict:
    record: dict[str, Any] = {
        "window_start_utc": context.window_start_utc.isoformat(),
        "window_end_utc": context.window_end_utc.isoformat(),
        "window_start_ms": context.window_start_ms,
        "window_end_ms": int(context.window_end_utc.timestamp() * 1000),
        "recorded_at_utc": context.now_utc.isoformat(),
        "symbol": context.symbol,
        "eval_point": context.eval_mode,
        "seconds_elapsed": round(context.seconds_elapsed, 2),
        "price": {
            "last": context.last_price,
            "twap_start": context.twap_start,
            "twap_now": context.twap_now,
            "distance_from_open_bps": context.features.dist_from_window_open_bps,
        },
        "features": asdict(context.features),
        "regime": {
            "label": context.regime.label,
            "flags": list(context.regime.flags),
            "latched": context.regime.latched,
            "initial_spike": context.regime.initial_spike,
            "windows_since_shock": context.regime.windows_since_shock,
            "shock_z_last_closed": context.regime.last_closed.shock_z,
        },
        "calendar": {
            "session": context.calendar_status.session,
            "minutes_to_session": context.calendar_status.minutes_to_session,
            "minutes_since_session": context.calendar_status.minutes_since_session,
            "active_event": context.calendar_status.active_event,
            "events_seeded": context.calendar_status.events_seeded,
        },
        "market": _market_block(context),
        "jev": _jev_block(result),
        "decision": _decision_block(decision),
        "data_gaps": list(context.data_gaps),
        "timings_ms": context.timings_ms,
        "total_ms": context.total_ms,
        # The outcome is unknown here on purpose; `labels.fetch_label` fills it in when
        # the report is built.
        "outcome": None,
    }
    if context.derivatives is not None:
        record["derivatives"] = asdict(context.derivatives)
    if context.venues is not None:
        record["venues"] = {
            "quotes": {
                name: {"last": q.last, "bid": q.bid, "ask": q.ask}
                for name, q in context.venues.quotes.items()
            },
            "skew_ms": context.venues.skew_ms,
            "dispersion_bps": context.venues.dispersion_bps,
        }
    if include_state:
        record[FULL_STATE_KEY] = state
    return record


def _market_block(context: WindowContext) -> dict | None:
    market = context.market
    if market is None:
        return None
    return {
        "slug": market.slug,
        "source": market.source,
        "up_bid": market.up.bid,
        "up_ask": market.up.ask,
        "up_mid": market.up.mid,
        "up_spread": market.up.spread,
        "up_depth_usd": market.up.depth_usd,
        "down_bid": market.down.bid,
        "down_ask": market.down.ask,
        "down_mid": market.down.mid,
        "down_depth_usd": market.down.depth_usd,
        "book_age_s": market.book_age_s,
        "accepting_orders": market.accepting_orders,
        "notes": list(market.notes),
    }


def _jev_block(result: JevResult) -> dict:
    verdict = result.verdict
    return {
        "ok": result.ok,
        "error": result.error,
        "direction": verdict.direction if verdict else None,
        "p_dir": verdict.p_dir if verdict else None,
        "p_other": verdict.p_other if verdict else None,
        "probabilities": verdict.probabilities if verdict else None,
        "confidence": verdict.confidence if verdict else None,
        "push": verdict.push if verdict else None,
        "quality": verdict.quality if verdict else None,
        "model": result.model,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "latency_ms": result.latency_ms,
    }


def _decision_block(decision: Decision | None) -> dict | None:
    if decision is None:
        return None
    if isinstance(decision, Signal):
        return {
            "kind": "signal",
            "direction": decision.direction,
            "ask": decision.ask,
            "bid": decision.bid,
            "edge": decision.edge,
            "quality": decision.quality,
            "kelly": decision.kelly,
            "shares_per_100": decision.shares_per_100,
            "ev_per_100": decision.ev_per_100,
            "regime": decision.regime,
        }
    assert isinstance(decision, Refusal)
    return {
        "kind": "refusal",
        "reason": decision.reason,
        "detail": decision.detail,
        "checks": [
            {
                "name": check.name,
                "passed": check.passed,
                "value": check.value,
                "threshold": check.threshold,
            }
            for check in decision.checks
        ],
    }


def record_key(record: dict) -> tuple[int, str]:
    return int(record["window_start_ms"]), str(record.get("eval_point", "open"))


class Journal:
    """Append-only writer and reader for the evaluation record."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def evaluated_keys(self) -> set[tuple[int, str]]:
        return {record_key(record) for record in self.records()}

    def records(self) -> Iterator[dict]:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    # A torn last line from an interrupted write should not make the
                    # rest of the record unreadable.
                    continue

    def append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=_default) + "\n")
            handle.flush()


def _default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    return str(value)
