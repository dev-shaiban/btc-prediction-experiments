"""The live loop's timing, its journal, and the open-interest lookup."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from factories import BASE_TS, HOUR_MS, make_settings
from trend import run_live
from trend.journal import Journal
from trend.positioning import OpenInterest


def test_next_evaluation_is_just_after_the_hour():
    assert run_live.next_hour_ms(BASE_TS) == BASE_TS + 5_000
    assert run_live.next_hour_ms(BASE_TS + 5_000) == BASE_TS + HOUR_MS + 5_000


def test_each_bar_is_journaled_once_even_after_a_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(run_live.Clock, "now_ms", lambda _self: BASE_TS)
    base = make_settings()
    settings = SimpleNamespace(**vars(base), journal_path=tmp_path / "signals.jsonl")
    bars = iter(["10:00", "10:00", "11:00"])

    def evaluate(_settings, *, clock):
        stamp = f"2026-10-06T{next(bars)}:00"
        return {
            "bar_close_utc": stamp, "setup": None, "bias_4h": "LONG", "atr_1h": 1.0, "close": 100.0,
        }  # fmt: skip

    def watch(cycles):
        return run_live.run_live(
            settings, max_cycles=cycles, sleep=lambda _s: None, evaluate=evaluate
        )

    assert watch(1).skipped == 0
    assert watch(2).skipped == 1
    assert len(list(Journal(settings.journal_path).records())) == 2


def test_open_interest_change_uses_only_what_was_known():
    series = OpenInterest([(i * HOUR_MS, 100.0 + i) for i in range(10)])
    assert series.change_pct(6 * HOUR_MS, lookback=6) == pytest.approx(6.0)
    assert series.change_pct(5 * HOUR_MS, lookback=6) is None
