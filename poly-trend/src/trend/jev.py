"""The two strategies that use Jev, TypeSafe's judgement model.

**B (filter):** the rule proposes a setup and the model answers two questions about it: what
kind of regime this is, and whether the evidence supports the breakout continuing.  It can
only veto, so the difference from strategy A is the model's contribution.

**C (decides):** the model picks LONG, SHORT or NEUTRAL on every bar, and the same risk layer
sizes the trade.

Answers are collected before the engine runs and cached on disk, so a replay is offline,
free and repeatable.

The text and field names sent to the model are frozen, because the published results were
produced with them and the cache is keyed on them.  Three known flaws are therefore kept and
listed in the README: `atr_pct` and `ema21_minus_ema55_4h_pct` are fractions despite their
names, and `deciding_at_utc` is the open of the bar rather than its close.
"""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backtest_core.feeds.funding import FundingSchedule
from backtest_core.history import History
from backtest_core.strategy_rules import LONG, SHORT, Candidate
from typesafe_sdk import Choice, Noul, TypeSafeClient

from .config import Settings

DIRECTIONS = ("LONG", "SHORT", "NEUTRAL")

GATE_REGIME_INSTRUCTIONS = (
    "Classify the higher-timeframe regime for BTC in the state, judged over the coming "
    "day or two rather than the next hour. TRENDING_UP means the 4H trend is up and the "
    "moves are persistent. TRENDING_DOWN is the mirror. RANGING means price is oscillating "
    "without net progress, so breakouts tend to fail. EXHAUSTED means the prevailing trend "
    "has moved a long way and recent bars show it losing momentum. Use the 4H candles, the "
    "EMA relationship, the efficiency ratio and the funding/positioning numbers. "
    "Answer from the state alone; do not assume an outside view."
)

GATE_REGIME_CRITERIA = {
    "TRENDING_UP": "The 4H trend is up and moves are persistent.",
    "TRENDING_DOWN": "The 4H trend is down and moves are persistent.",
    "RANGING": "Price is oscillating without net progress; breakouts tend to fail.",
    "EXHAUSTED": "A trend has run a long way and recent bars show fading momentum.",
}

THESIS_INSTRUCTIONS = (
    "The state describes a specific breakout setup that has just triggered, with a "
    "direction and an entry. Judge whether the evidence supports continuing in that "
    "direction over the next day or two: is the breakout backed by a real trend, "
    "consistent volume, and positioning that is not already crowded against it? "
    "Answer no if the move looks like a false break into a range, if momentum and funding "
    "disagree, or if the state carries data gaps that hide part of the picture."
)

DECISION_INSTRUCTIONS = (
    "Decide the directional bias for BTC over the next one to two days: LONG, SHORT or "
    "NEUTRAL. Judge only from the state. LONG is warranted when the higher-timeframe trend "
    "and recent momentum agree and positioning is not stretched against the move. SHORT is "
    "the mirror. Answer NEUTRAL when the picture is mixed, when price is mid-range with no "
    "trend, or when funding and open interest show crowding that makes a continuation "
    "unlikely. NEUTRAL is a real answer and should be used whenever the evidence is not "
    "clear; a forced directional call in a range is how a system bleeds fees. "
    "A position risks about 1% of equity with a stop at 1.5x ATR and a target at 3x ATR, "
    "so the trade needs roughly a 37% hit rate to break even after costs."
)

DECISION_CRITERIA = {
    "LONG": "Higher-timeframe trend and momentum agree to the upside.",
    "SHORT": "Higher-timeframe trend and momentum agree to the downside.",
    "NEUTRAL": "Mixed, rangeless, or crowded: no clear directional edge.",
}

CONVICTION_INSTRUCTIONS = (
    "How strong is the directional case you just described? Answer as the probability that "
    "the direction you chose would be profitable if entered now with a stop at 1.5x ATR and "
    "a target at 3x ATR held for up to two days. A value near 0.5 means a coin flip; reserve "
    "values above 0.7 for genuinely one-sided situations."
)


def _normalise_gate(response) -> dict:
    """Pull the gate answers into a plain dict, so cached and fresh answers are identical."""
    answer = response.choices["regime"]
    return {
        "regime": str(answer.choice).upper(),
        "regime_probabilities": {
            str(name).upper(): float(value) for name, value in (answer.probabilities or {}).items()
        },
        "thesis": float(response.nouls["thesis"].noul),
    }


def _normalise_decision(response) -> dict:
    answer = response.choices["direction"]
    return {
        "direction": str(answer.choice).upper(),
        "probabilities": {
            str(name).upper(): float(value) for name, value in (answer.probabilities or {}).items()
        },
        "conviction": float(response.nouls["conviction"].noul),
    }


@dataclass(frozen=True)
class GateVerdict:
    accepted: bool
    regime: str
    # Probability of the trending regime that matches the setup's direction.
    regime_probability: float
    thesis: float


@dataclass(frozen=True)
class BarDecision:
    direction: str
    conviction: float


@dataclass
class JevRun:
    """The answers to one batch of questions, and what collecting them cost."""

    gate: dict[int, GateVerdict] = field(default_factory=dict)
    decisions: dict[int, BarDecision] = field(default_factory=dict)
    errors: dict[int, str] = field(default_factory=dict)
    cached: int = 0
    fresh: int = 0
    input_tokens: int = 0


# --- State construction -------------------------------------------------------


def _round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(value, digits)


def _return_pct(history: History, index: int, back: int) -> float | None:
    if index < back or not history.bars[index - back].close:
        return None
    return round((history.bars[index].close / history.bars[index - back].close - 1.0) * 100, 3)


def _funding_block(funding: FundingSchedule, ts_ms: int) -> dict:
    rate = funding.rate_at(ts_ms)
    recent = funding.recent(ts_ms, 90)
    percentile = None
    if rate is not None and recent:
        percentile = sum(1 for value in recent if value <= rate) / len(recent)
    last_three = funding.recent(ts_ms, 3)
    return {
        "rate_now_bps": _round(rate * 1e4, 3) if rate is not None else None,
        "mean_last_3_bps": (
            _round(sum(last_three) / len(last_three) * 1e4, 3) if last_three else None
        ),
        "percentile_90d": _round(percentile, 3),
        "annualised_cost_pct_for_long": (
            _round(rate * 3 * 365 * 100, 2) if rate is not None else None
        ),
        "note": (
            "funding settles every 8h; a positive rate means longs pay shorts, so it is a "
            "running cost for a long position and a credit for a short"
        ),
    }


def _market_state(
    settings: Settings, history: History, index: int, *, return_hours: tuple[int, ...]
) -> dict:
    """What both strategies show the model: only bars that had closed when bar `index` did."""
    bars = history.bars
    features = history.features
    closed_ms = bars[index].close_time_ms
    n_closed = bisect_right(history.bias_bars, closed_ms, key=lambda bar: bar.close_time_ms)
    return {
        "instrument": settings.instrument.name,
        "symbol": settings.symbol,
        "deciding_at_utc": bars[index].open_dt.strftime("%Y-%m-%d %H:%M"),
        "trend_context": {
            "ema21_minus_ema55_4h_pct": _round(features.ema_spread_4h[index], 4),
            "bias_from_those_emas": features.bias_4h[index],
            "efficiency_ratio_20h": _round(features.efficiency_1h[index], 3),
            "prior_20h_high": _round(features.donchian_high[index], 2),
            "prior_20h_low": _round(features.donchian_low[index], 2),
        },
        "recent_returns_pct": {
            f"{hours}h": _return_pct(history, index, hours) for hours in return_hours
        },
        "candles_1h": [
            {
                "t": bar.open_dt.strftime("%m-%d %H:%M"),
                "o": bar.open,
                "h": bar.high,
                "l": bar.low,
                "c": bar.close,
                "v": round(bar.volume, 1),
            }
            for bar in bars[max(0, index - 9) : index + 1]
        ],
        "candles_4h": [
            {
                "t": bar.open_dt.strftime("%m-%d %H:%M"),
                "o": bar.open,
                "h": bar.high,
                "l": bar.low,
                "c": bar.close,
            }
            for bar in history.bias_bars[max(0, n_closed - 6) : n_closed]
        ],
        "funding": _funding_block(history.funding, closed_ms),
        "candle_times_note": "times are MM-DD HH:MM UTC",
        "data_gaps": (
            [
                "open interest is outside the exchange's ~30 day retention for this bar; "
                "positioning is missing from this picture"
            ]
            if settings.instrument.pays_funding
            else []
        ),
    }


def build_gate_state(settings: Settings, history: History, candidate: Candidate) -> dict:
    index = candidate.signal_index
    close = history.bars[index].close
    atr = candidate.atr
    side = 1 if candidate.direction == LONG else -1
    return {
        **_market_state(settings, history, index, return_hours=(1, 4, 12, 24)),
        "proposed_setup": {
            "direction": candidate.direction,
            "reason": candidate.reason,
            "close": close,
            "atr_1h": _round(atr, 2),
            "atr_pct": _round(atr / close, 5),
            "stop_would_be": _round(close - side * settings.rules.sl_atr * atr, 2),
            "target_would_be": _round(close + side * settings.rules.tp_atr * atr, 2),
            "max_hold_hours": settings.rules.time_stop_bars,
        },
    }


def build_decision_state(settings: Settings, history: History, index: int) -> dict:
    close = history.bars[index].close
    atr = history.features.atr_1h[index]
    return {
        **_market_state(settings, history, index, return_hours=(1, 4, 12, 24, 72)),
        "price": {
            "close": close,
            "atr_1h": _round(atr, 2),
            "atr_pct": _round(atr / close, 5) if atr and close else None,
        },
    }


# --- Batch calls --------------------------------------------------------------


def _questions_for_gate() -> dict[str, Any]:
    return {
        "regime": Choice(instructions=GATE_REGIME_INSTRUCTIONS, criteria=GATE_REGIME_CRITERIA),
        "thesis": Noul(instructions=THESIS_INSTRUCTIONS),
    }


def _questions_for_decision() -> dict[str, Any]:
    return {
        "direction": Choice(instructions=DECISION_INSTRUCTIONS, criteria=DECISION_CRITERIA),
        "conviction": Noul(instructions=CONVICTION_INSTRUCTIONS),
    }


def _state_key(state: dict) -> str:
    blob = json.dumps(state, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _load_answers(path: Path) -> dict[str, dict]:
    """Fingerprint of the exact state -> the model's answers."""
    if not path.exists():
        return {}
    cached = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # a line cut short by an interrupted run
        cached[str(row["key"])] = row["answers"]
    return cached


def _ask(
    states: dict[int, dict],
    questions: dict[str, Any],
    normalise: Callable[[Any], dict],
    settings: Settings,
    *,
    label: str,
    progress: Callable[[str], None],
) -> tuple[JevRun, dict[int, dict]]:
    """Answer every state, from the cache where possible and from the model otherwise.

    Each new answer is written as it arrives, so an interrupted run keeps what it paid for.
    A failed call is recorded and never cached.
    """
    path = settings.data_cache_dir / "jev" / f"{label}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    known = _load_answers(path)
    keys = {index: _state_key(state) for index, state in states.items()}
    answers = {index: known[key] for index, key in keys.items() if key in known}
    missing = [index for index in sorted(states) if index not in answers]
    run = JevRun(cached=len(answers), fresh=len(missing))
    if not missing:
        return run, answers

    client = TypeSafeClient()
    with path.open("a", encoding="utf-8") as cache, ThreadPoolExecutor(settings.workers) as pool:
        futures = {
            index: pool.submit(
                client.system_one,
                state=states[index],
                questions=questions,
                timeout=settings.jev_timeout_s,
            )
            for index in missing
        }
        for done, (index, future) in enumerate(futures.items(), start=1):
            try:
                response = future.result()
                answers[index] = normalise(response)
            except Exception as exc:  # one bad call must not lose the rest of the batch
                run.errors[index] = f"{type(exc).__name__}: {exc}"
                continue
            tokens = getattr(getattr(response, "usage", None), "input_tokens", None) or 0
            run.input_tokens += tokens
            row = {
                "index": index,
                "key": keys[index],
                "answers": answers[index],
                "usage": {"input_tokens": tokens},
            }
            cache.write(json.dumps(row) + "\n")
            if done % 200 == 0:
                cache.flush()
                progress(f"{label}: {done}/{len(missing)} calls")
    return run, answers


def judge_candidates(
    history: History, settings: Settings, *, progress: Callable[[str], None]
) -> JevRun:
    """Strategy B: ask the model to accept or veto each setup the rule found."""
    states = {
        index: build_gate_state(settings, history, candidate)
        for index, candidate in history.candidates.items()
    }
    run, answers = _ask(
        states, _questions_for_gate(), _normalise_gate, settings, label="gate", progress=progress
    )
    for index, parsed in answers.items():
        is_long = history.candidates[index].direction == LONG
        wanted = "TRENDING_UP" if is_long else "TRENDING_DOWN"
        probability = float(parsed["regime_probabilities"].get(wanted, 0.0))
        thesis = float(parsed["thesis"])
        run.gate[index] = GateVerdict(
            accepted=(probability >= settings.jev_regime_min and thesis >= settings.jev_thesis_min),
            regime=parsed["regime"],
            regime_probability=probability,
            thesis=thesis,
        )
    return run


def decide_bars(
    history: History,
    settings: Settings,
    indices: Iterable[int],
    *,
    progress: Callable[[str], None],
) -> JevRun:
    """Strategy C: ask the model for a direction on each bar."""
    states = {index: build_decision_state(settings, history, index) for index in indices}
    run, answers = _ask(
        states,
        _questions_for_decision(),
        _normalise_decision,
        settings,
        label="decide",
        progress=progress,
    )
    for index, parsed in answers.items():
        if parsed["direction"] in DIRECTIONS:
            run.decisions[index] = BarDecision(parsed["direction"], float(parsed["conviction"]))
        else:
            run.errors[index] = f"unexpected direction {parsed['direction']!r}"
    return run


def entries_from_decisions(
    run: JevRun, history: History, settings: Settings, *, min_conviction: float | None = None
) -> dict[int, Candidate]:
    """The model's directional calls as engine entries, sized by the same risk layer.

    `min_conviction` defaults to the configured threshold.  The volatility floor is shared
    with the rule because it is about cost, not direction: below it, fees are a large part of
    the amount risked.
    """
    threshold = settings.jev_conviction_min if min_conviction is None else min_conviction
    entries: dict[int, Candidate] = {}
    for index, decision in run.decisions.items():
        if decision.direction not in (LONG, SHORT) or decision.conviction < threshold:
            continue
        atr = history.features.atr_1h[index]
        if atr is None or atr / history.bars[index].close < settings.rules.min_atr_pct:
            continue
        entries[index] = Candidate(
            direction=decision.direction,
            signal_index=index,
            atr=atr,
            reason=f"jev_direction_conviction_{decision.conviction:.2f}",
        )
    return entries


def entries_from_gate(run: JevRun, candidates: dict[int, Candidate]) -> dict[int, Candidate]:
    """Keep only the setups the model accepted."""
    return {
        index: candidate
        for index, candidate in candidates.items()
        if (verdict := run.gate.get(index)) is not None and verdict.accepted
    }
