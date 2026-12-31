"""The model strategies, with the model replaced by a stub: no key, no cost."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from backtest_core.strategy_rules import Candidate
from factories import (
    FOUR_HOUR_MS,
    flat_bars,
    make_candle,
    make_funding,
    make_history,
    settings_fields,
)
from trend import jev
from trend.backtest import scored_answers, win_rate_by_fifth
from trend.config import Settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    fields = settings_fields() | {"data_cache_dir": tmp_path}
    return Settings(
        **fields,
        backtest_days=730,
        jev_timeout_s=1.0,
        jev_regime_min=0.55,
        jev_thesis_min=0.50,
        jev_conviction_min=0.55,
        journal_path=tmp_path / "signals.jsonl",
    )


def _history(change_from: int | None = None):
    """400 hours of quiet prices, optionally violent from hour `change_from` on."""
    hourly = flat_bars(400)
    four_hourly = flat_bars(100, interval_ms=FOUR_HOUR_MS)
    funding = {hour: 0.0001 for hour in range(0, 400, 8)}
    if change_from is not None:
        for i in range(change_from, 400):
            hourly[i] = make_candle(i, open_=900.0)
        for i in range(change_from // 4, 100):
            four_hourly[i] = make_candle(i, interval_ms=FOUR_HOUR_MS, open_=900.0)
        funding |= {hour: 0.5 for hour in funding if hour >= change_from}
    return make_history(hourly, four_hourly, funding=make_funding(funding))


def test_the_model_is_never_shown_anything_after_the_deciding_bar(settings):
    before, after = _history(), _history(change_from=320)
    # Hour 318 closes one hour before the 4-hour bar that contains it.
    for index in (318, 319):
        assert jev.build_decision_state(settings, before, index) == jev.build_decision_state(
            settings, after, index
        )
    candidate = Candidate(direction="LONG", signal_index=319, atr=1.0, reason="test")
    assert jev.build_gate_state(settings, before, candidate) == jev.build_gate_state(
        settings, after, candidate
    )
    assert jev.build_decision_state(settings, before, 320) != jev.build_decision_state(
        settings, after, 320
    )


class StubClient:
    calls = 0
    fail_on_call: int | None = None

    def system_one(self, *, state, questions, timeout):
        StubClient.calls += 1
        if StubClient.calls == StubClient.fail_on_call:
            raise TimeoutError("slow")
        return SimpleNamespace(
            choices={"direction": SimpleNamespace(choice="LONG", probabilities={"LONG": 0.8})},
            nouls={"conviction": SimpleNamespace(noul=0.4)},
            usage=SimpleNamespace(input_tokens=100),
        )


@pytest.fixture
def client(monkeypatch):
    StubClient.calls, StubClient.fail_on_call = 0, None
    monkeypatch.setattr(jev, "TypeSafeClient", StubClient)
    return StubClient


def test_answers_are_bought_once(settings, client):
    first = jev.decide_bars(_history(), settings, range(300, 310), progress=print)
    assert (first.fresh, first.cached, first.input_tokens) == (10, 0, 1_000)
    second = jev.decide_bars(_history(), settings, range(300, 310), progress=print)
    assert (second.fresh, second.cached, second.input_tokens) == (0, 10, 0)
    assert second.decisions == first.decisions
    assert client.calls == 10


def test_a_failed_call_is_reported_and_asked_again_next_time(settings, client):
    client.fail_on_call = 3
    first = jev.decide_bars(_history(), settings, range(300, 305), progress=print)
    assert len(first.decisions) == 4
    assert len(first.errors) == 1
    second = jev.decide_bars(_history(), settings, range(300, 305), progress=print)
    assert (second.fresh, len(second.decisions)) == (1, 5)


def test_scoring_covers_calls_below_the_conviction_threshold(settings, client):
    history = _history()
    run = jev.decide_bars(history, settings, range(300, 305), progress=print)
    assert jev.entries_from_decisions(run, history, settings) == {}, "0.40 is not traded"
    scored = jev.entries_from_decisions(run, history, settings, min_conviction=0.0)
    assert len(scored) == 5, "but it is scored"


def test_filter_needs_both_the_matching_regime_and_the_thesis(settings, monkeypatch):
    history = _history()
    for index in (300, 301, 302):
        history.candidates[index] = Candidate(
            direction="SHORT", signal_index=index, atr=1.0, reason="test"
        )
    answers = {
        300: {
            "regime": "TRENDING_DOWN",
            "regime_probabilities": {"TRENDING_DOWN": 0.9},
            "thesis": 0.6,
        },
        301: {"regime": "TRENDING_UP", "regime_probabilities": {"TRENDING_UP": 0.9}, "thesis": 0.6},
        302: {
            "regime": "TRENDING_DOWN",
            "regime_probabilities": {"TRENDING_DOWN": 0.9},
            "thesis": 0.4,
        },
    }
    monkeypatch.setattr(jev, "_ask", lambda *_args, **_kwargs: (jev.JevRun(), answers))
    run = jev.judge_candidates(history, settings, progress=print)
    assert list(jev.entries_from_gate(run, history.candidates)) == [300]


def test_scorecard_groups_by_the_stated_answer():
    trades = {i: SimpleNamespace(is_win=i >= 50) for i in range(100)}
    pairs = scored_answers({i: i / 100 for i in range(90)}, trades)
    assert len(pairs) == 90
    fifths = win_rate_by_fifth(pairs)
    assert [count for _low, _high, count, _rate in fifths] == [18] * 5
    assert (fifths[0][3], fifths[-1][3]) == (0.0, 1.0)
