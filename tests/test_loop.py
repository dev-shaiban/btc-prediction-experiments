"""Loop scheduling, deduplication and journal writing.

The loop is tested with an injected context loader and model call so the tests stay
offline and fast: what matters here is the alignment arithmetic, the one-record-per-
window guarantee, and that a failure is recorded rather than retried.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from poly import loop
from poly.jev import JevResult, JevVerdict
from poly.journal import Journal
from tests.conftest import (
    make_context,
    make_settings,
    minutes_later,
    quiet_baseline,
    utc,
)

WINDOW_MS = 300_000


def test_next_scheduled_ms_waits_for_the_offset_after_the_boundary():
    boundary = 1791315000 * 1000
    # One second after the boundary: the +2s point is still ahead.
    assert loop.next_scheduled_ms(boundary + 1000, [2.0]) == boundary + 2000
    # Three seconds after: the +2s point has passed, so the next window is next.
    assert loop.next_scheduled_ms(boundary + 3000, [2.0]) == boundary + WINDOW_MS + 2000
    # Exactly on the point counts as passed, so it cannot fire twice.
    assert loop.next_scheduled_ms(boundary + 2000, [2.0]) == boundary + WINDOW_MS + 2000


def test_next_scheduled_ms_picks_the_earliest_of_several_points():
    boundary = 1791315000 * 1000
    offsets = [2.0, 150.0]
    assert loop.next_scheduled_ms(boundary + 1000, offsets) == boundary + 2000
    assert loop.next_scheduled_ms(boundary + 10_000, offsets) == boundary + 150_000
    assert loop.next_scheduled_ms(boundary + 200_000, offsets) == boundary + WINDOW_MS + 2000


def test_next_scheduled_ms_never_returns_the_past():
    now = 1791315000 * 1000 + 137_000
    assert loop.next_scheduled_ms(now, [2.0, 150.0]) > now


def test_recheck_offset_must_not_collide_with_the_open_evaluation():
    settings = make_settings()
    assert loop.scheduled_offsets(recheck=False, settings=settings) == (2.0,)
    assert loop.scheduled_offsets(recheck=True, settings=settings) == (2.0, 150.0)

    # A recheck inside the open window would be classified as an open evaluation.
    tight = make_settings(deadzone_min_elapsed_s=200)
    with pytest.raises(ValueError, match="recheck offset"):
        loop.scheduled_offsets(recheck=True, settings=tight)


class _FakeClock:
    def __init__(self, now_ms: int) -> None:
        self._now_ms = now_ms

    def now_ms(self) -> int:
        return self._now_ms

    def offset_ms(self) -> float:
        return 0.0


def _context_for(window_start_epoch: int, *, eval_point: str, elapsed: float):
    start = utc(2026, 10, 6, 19, 30)
    start = start.replace(tzinfo=start.tzinfo)
    from datetime import datetime, timezone

    start = datetime.fromtimestamp(window_start_epoch, tz=timezone.utc)
    return make_context(
        window_start_utc=start,
        window_end_utc=minutes_later(start, 5),
        window_start_ms=window_start_epoch * 1000,
        now_utc=minutes_later(start, elapsed / 60),
        seconds_elapsed=elapsed,
        eval_mode=eval_point,
        candles_5m=quiet_baseline(20),
    )


def test_loop_writes_exactly_one_record_per_window(tmp_path: Path, monkeypatch):
    epoch = 1791315000
    pending = [
        _context_for(epoch, eval_point="open", elapsed=2),
        _context_for(epoch + 300, eval_point="open", elapsed=2),
    ]
    calls: list[int] = []

    def fake_load(settings, **kwargs):
        return pending.pop(0)

    def fake_ask(state, **kwargs):
        calls.append(1)
        return JevResult(
            verdict=JevVerdict(
                direction="UP",
                p_dir=0.70,
                probabilities={"UP": 0.70, "DOWN": 0.30},
                confidence=0.4,
                push=0.62,
            ),
            model="jev-test",
            input_tokens=100,
            output_tokens=10,
            latency_ms=5,
        )

    monkeypatch.setattr(loop, "load_context", fake_load)
    monkeypatch.setattr(loop, "ask", fake_ask)

    journal_path = tmp_path / "signals.jsonl"
    settings = make_settings(journal_path=journal_path, journal_full_state=False)
    stats = loop.run(settings, clock=_FakeClock(epoch * 1000), sleep=lambda s: None, max_cycles=2)

    records = list(Journal(journal_path).records())
    assert len(records) == 2
    assert stats.evaluations == 2
    assert len(calls) == 2
    assert [r["window_start_ms"] for r in records] == [epoch * 1000, (epoch + 300) * 1000]
    assert all(r["outcome"] is None for r in records), "the outcome is filled in later"
    assert records[0]["jev"]["direction"] == "UP"
    assert records[0]["decision"]["kind"] in {"signal", "refusal"}


def test_loop_skips_a_window_already_in_the_journal(tmp_path: Path, monkeypatch):
    epoch = 1791315000
    journal_path = tmp_path / "signals.jsonl"
    journal_path.write_text(
        json.dumps({"window_start_ms": epoch * 1000, "eval_point": "open"}) + "\n",
        encoding="utf-8",
    )

    sequence = [
        _context_for(epoch, eval_point="open", elapsed=2),
        _context_for(epoch + 300, eval_point="open", elapsed=2),
        _context_for(epoch + 600, eval_point="open", elapsed=2),
    ]
    monkeypatch.setattr(loop, "load_context", lambda settings, **kwargs: sequence.pop(0))
    monkeypatch.setattr(
        loop,
        "ask",
        lambda state, **kwargs: JevResult(
            verdict=JevVerdict(
                direction="DOWN",
                p_dir=0.66,
                probabilities={"UP": 0.34, "DOWN": 0.66},
                confidence=0.32,
                push=0.60,
            )
        ),
    )

    settings = make_settings(journal_path=journal_path, journal_full_state=False)
    stats = loop.run(settings, clock=_FakeClock(epoch * 1000), sleep=lambda s: None, max_cycles=3)

    records = list(Journal(journal_path).records())
    starts = [r["window_start_ms"] for r in records]
    assert len(records) == 3, "the pre-existing record plus two new windows"
    assert starts.count(epoch * 1000) == 1, "the pre-existing window is not duplicated"
    assert starts == [epoch * 1000, (epoch + 300) * 1000, (epoch + 600) * 1000]
    assert stats.skipped == 1, "the already-recorded window is skipped, not re-evaluated"
    assert stats.evaluations == 2


def test_a_failed_model_call_is_recorded_and_does_not_stop_the_loop(tmp_path: Path, monkeypatch):
    epoch = 1791315000
    sequence = [
        _context_for(epoch, eval_point="open", elapsed=2),
        _context_for(epoch + 300, eval_point="open", elapsed=2),
    ]
    monkeypatch.setattr(loop, "load_context", lambda settings, **kwargs: sequence.pop(0))

    responses = [
        JevResult(verdict=None, error="TypeSafeAPIError: 503"),
        JevResult(
            verdict=JevVerdict(
                direction="UP",
                p_dir=0.71,
                probabilities={"UP": 0.71, "DOWN": 0.29},
                confidence=0.42,
                push=0.7,
            )
        ),
    ]
    monkeypatch.setattr(loop, "ask", lambda state, **kwargs: responses.pop(0))

    journal_path = tmp_path / "signals.jsonl"
    settings = make_settings(journal_path=journal_path, journal_full_state=False)
    stats = loop.run(settings, clock=_FakeClock(epoch * 1000), sleep=lambda s: None, max_cycles=2)

    records = list(Journal(journal_path).records())
    assert len(records) == 2, "the failure is journaled too"
    assert records[0]["jev"]["ok"] is False
    assert records[0]["jev"]["error"].startswith("TypeSafeAPIError")
    assert records[0]["decision"] is None
    assert stats.failures == 1
    assert records[1]["jev"]["ok"] is True
