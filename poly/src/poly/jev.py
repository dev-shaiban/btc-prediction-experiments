"""Jev integration: one request per window, two questions, typed answers.

Two questions go in a single request because they are evaluated in parallel over the
same state, so the second one is nearly free:

* ``direction`` -- a Choice between UP and DOWN, worded to mirror the market's own
  resolution rule (end-of-window TWAP60 versus start-of-window price, flat counts as
  UP).  Getting this wording wrong would make every probability meaningless.
* ``directional_push`` -- a Noul asking whether the evidence actually points one way,
  used as a regime gate.  Its probability reads directly as "a push exists", because
  the question's polarity is directional: a confident *no* must not look like strong
  conviction (see ``JevVerdict.quality``).

The model judges; it never does arithmetic.  Every number it reads was computed in
code, and ``data_gaps`` tells it what is missing from the picture.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from typesafe_sdk import Choice, Noul, TypeSafeClient

DIRECTIONS = ("UP", "DOWN")

DIRECTION_INSTRUCTIONS = (
    "Over the NEXT 5-minute window only (the window named in market.window_start_utc "
    "to market.window_end_utc), will the BTC/USD 60-second TWAP at the end of the "
    "window be greater than or equal to the price at the beginning of the window? "
    "This is exactly how the Polymarket market settles, so judge only that comparison "
    "and ignore anything beyond the end of the window. "
    "Answer UP when the end-of-window TWAP is expected to be at or above the "
    "start-of-window price (a flat window counts as UP). "
    "Answer DOWN when it is expected to be strictly below. "
    "Use the price block (last, twap60_at_window_open, twap60_now), the derived "
    "block, the derivatives block (funding, basis, open interest) and the venues "
    "block (whether venues agree or disagree about the price). A large move that has "
    "already happened inside the current window is not evidence about the next one "
    "unless the flow behind it is still pushing. If the state is genuinely mixed, do "
    "not resolve it by guessing a big number: the probabilities should reflect how "
    "uncertain the picture is."
)

DIRECTION_CRITERIA = {
    "UP": (
        "The 60-second TWAP at the end of the coming 5-minute window will be greater "
        "than or equal to the price at the start of that window. A flat or barely "
        "changed window also resolves UP."
    ),
    "DOWN": (
        "The 60-second TWAP at the end of the coming 5-minute window will be strictly "
        "below the price at the start of that window."
    ),
}

PUSH_INSTRUCTIONS = (
    "Does this market state show a clear, persistent directional push, or is it "
    "choppy, contradictory noise? Treat it as a push only when several independent "
    "signals agree on the same direction over the last few candles: short-horizon "
    "returns, the share of buyer-initiated volume (taker_buy_ratio), volume relative "
    "to its recent baseline, venue agreement, and derivatives positioning such as "
    "funding, mark-index basis and open-interest change. "
    "Answer no when the signals disagree, when the move looks like mean-reverting "
    "chop, when volume is thin relative to the move, when venues disagree materially "
    "about the price, or when the state carries data gaps that hide part of the "
    "picture. Answer yes only when the directional evidence is clear and consistent."
)


@dataclass(frozen=True)
class JevVerdict:
    direction: str
    p_dir: float
    probabilities: dict[str, float]
    confidence: float
    push: float

    @property
    def quality(self) -> float:
        """Strength of the directional-push gate, on the same scale as the thresholds.

        This is the Noul's probability *as asked* -- "is there a clear directional
        push?" -- so it reads directly as "the model thinks a push exists with this
        probability".  Mapping it through ``|2p-1|`` would be wrong here: that turns a
        confident *no* (p = 0.02) into a strength of 0.96 and lets a window the model
        explicitly called push-free straight through the gate.  The symmetric mapping
        only makes sense for a Noul whose two poles are both informative.
        """
        return self.push

    @property
    def p_other(self) -> float | None:
        other = "DOWN" if self.direction == "UP" else "UP"
        return self.probabilities.get(other)


@dataclass(frozen=True)
class JevResult:
    verdict: JevVerdict | None
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int | None = None
    error: str | None = None
    raw_answers: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.verdict is not None


def build_questions() -> dict[str, Any]:
    return {
        "direction": Choice(
            instructions=DIRECTION_INSTRUCTIONS,
            criteria=DIRECTION_CRITERIA,
        ),
        "directional_push": Noul(instructions=PUSH_INSTRUCTIONS),
    }


def ask(state: dict, *, settings, client: TypeSafeClient | None = None, model: str | None = None) -> JevResult:
    """Ask Jev about one window.  Never raises for API problems; check `.ok`."""
    import time

    started = time.perf_counter()
    owns_client = client is None
    client = client or TypeSafeClient()
    try:
        response = client.system_one(
            state=state,
            questions=build_questions(),
            model=model,
            timeout=settings.jev_timeout_s,
        )
    except Exception as exc:
        return JevResult(verdict=None, error=f"{type(exc).__name__}: {exc}")
    finally:
        if owns_client:
            close = getattr(client, "close", None)
            if callable(close):
                close()

    latency_ms = int((time.perf_counter() - started) * 1000)

    try:
        choice_answer = response.choices["direction"]
        noul_answer = response.nouls["directional_push"]
    except (KeyError, AttributeError) as exc:
        return JevResult(
            verdict=None,
            latency_ms=latency_ms,
            error=f"response did not contain both answers: {exc}",
            raw_answers=_raw(response),
        )

    direction = str(choice_answer.choice).upper()
    if direction not in DIRECTIONS:
        return JevResult(
            verdict=None,
            latency_ms=latency_ms,
            error=f"unexpected direction {direction!r}",
            raw_answers=_raw(response),
        )

    probabilities = {
        str(name).upper(): float(value)
        for name, value in (choice_answer.probabilities or {}).items()
    }
    p_dir = probabilities.get(direction)
    if p_dir is None:
        # Fall back to the reported choice's own probability if the distribution is
        # keyed differently, rather than silently using a fabricated number.
        return JevResult(
            verdict=None,
            latency_ms=latency_ms,
            error=f"direction {direction!r} missing from probabilities {probabilities!r}",
            raw_answers=_raw(response),
        )

    usage = getattr(response, "usage", None)
    return JevResult(
        verdict=JevVerdict(
            direction=direction,
            p_dir=p_dir,
            probabilities=probabilities,
            confidence=float(choice_answer.confidence),
            push=float(noul_answer.noul),
        ),
        model=getattr(response, "model", None) or model,
        input_tokens=getattr(usage, "input_tokens", None) if usage else None,
        output_tokens=getattr(usage, "output_tokens", None) if usage else None,
        latency_ms=latency_ms,
        raw_answers=_raw(response),
    )


def _raw(response: Any) -> dict[str, Any]:
    answers = getattr(response, "answers", None) or {}
    out: dict[str, Any] = {}
    for name, answer in answers.items():
        dumped = answer.model_dump() if hasattr(answer, "model_dump") else str(answer)
        out[str(name)] = dumped
    return out
