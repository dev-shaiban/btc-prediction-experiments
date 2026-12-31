"""The decision rule.

A pure function from (probability, market price, regime, settings) to either a signal
or a refusal with a reason code.  Keeping it pure means the backtest and the live loop
cannot drift apart, and every refusal can be counted by reason later.

Two things it deliberately does:

* **Edge is measured against the ask, not the mid.**  The ask is what you actually
  pay; a mid-based edge is a number you cannot trade.
* **The dead zone only applies once the window has started moving.**  Settlement
  compares two 60-second TWAPs, so a window sitting on its strike is decided by
  smoothing noise rather than by any forecastable pressure.  But at the *open* of a
  window the distance from the strike is zero for everyone, so applying the guard
  there would reject every window and the tool would look like "no edge" for a purely
  mechanical reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import Settings
from .jev import JevVerdict
from .state import WindowContext

KELLY_CAP = 0.25


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    value: float | None = None
    threshold: float | None = None
    note: str = ""


@dataclass(frozen=True)
class Signal:
    direction: str
    p_dir: float
    p_other: float | None
    ask: float
    bid: float | None
    edge: float
    quality: float
    confidence: float
    regime: str
    kelly: float
    shares_per_100: float
    ev_per_100: float
    checks: tuple[Check, ...] = field(default_factory=tuple)

    @property
    def payout_per_100(self) -> float:
        return self.shares_per_100


@dataclass(frozen=True)
class Refusal:
    reason: str
    detail: str
    checks: tuple[Check, ...] = field(default_factory=tuple)


Decision = Signal | Refusal


def _kelly(p: float, ask: float) -> float:
    """Optimal fraction of bankroll for a binary contract bought at `ask`.

    Bankroll-free on purpose: the report is per $100 staked, so no account size is
    needed anywhere in the repo.
    """
    if ask <= 0 or ask >= 1:
        return 0.0
    return max(0.0, (p - ask) / (1 - ask))


def decide(
    *,
    context: WindowContext,
    verdict: JevVerdict,
    settings: Settings,
    policy: str | None = None,
) -> Decision:
    """Apply the guardrails and thresholds to one judgement."""
    regime = context.regime.label
    policy = policy or settings.regime_policy.get(regime, "none")
    checks: list[Check] = []

    if policy == "hard_skip":
        return Refusal(
            reason="regime_hard_skip",
            detail=f"regime {regime} is configured as hard_skip",
        )

    # The multiplier belongs to the soft_raise policy; "none" must leave thresholds alone.
    raise_by = settings.regime_multiplier.get(regime, 1.0) if policy == "soft_raise" else 1.0
    edge_floor = settings.edge_min * raise_by
    spread_ceiling = settings.spread_max / raise_by

    direction = verdict.direction
    market = context.market
    if market is None:
        return Refusal(
            reason="no_market_price",
            detail="no Polymarket market resolved for this window",
        )

    side = market.side_for(direction)
    ask = side.ask
    if ask is None:
        return Refusal(
            reason="no_ask",
            detail=f"no offer on {direction}; source is '{market.source}' with notes {list(market.notes)}",
        )

    # Hard execution floors: never relaxed by regime policy, because they are about
    # whether the trade is executable at all rather than whether it is attractive.
    spread = side.spread
    checks.append(
        Check(
            "floor_spread",
            spread is not None and spread <= settings.floor_spread_max,
            spread,
            settings.floor_spread_max,
            "an unexecutable spread is refused regardless of edge",
        )
    )
    depth = side.depth_usd
    checks.append(
        Check(
            "floor_depth",
            depth is not None and depth >= settings.floor_depth_min_usd,
            depth,
            settings.floor_depth_min_usd,
            "resting size near the touch, in USD",
        )
    )
    age = market.book_age_s
    checks.append(
        Check(
            "floor_freshness",
            age is not None and age <= settings.floor_freshness_s,
            age,
            settings.floor_freshness_s,
            "how old the quoted book is",
        )
    )
    for check in checks:
        if not check.passed:
            return Refusal(reason=check.name, detail=check.note, checks=tuple(checks))

    resolving_gaps = [
        gap
        for gap in context.data_gaps
        if "polymarket" in gap or "venue reads span" in gap or "candles" in gap
    ]
    if resolving_gaps:
        return Refusal(
            reason="data_gaps",
            detail="; ".join(resolving_gaps),
            checks=tuple(checks),
        )

    checks.append(
        Check(
            "probability",
            verdict.p_dir >= settings.p_min,
            verdict.p_dir,
            settings.p_min,
            "the model's own probability for the chosen direction",
        )
    )
    checks.append(
        Check(
            "directional_push",
            verdict.quality >= settings.quality_min,
            verdict.quality,
            settings.quality_min,
            "probability the model assigns to there being a real directional push",
        )
    )

    edge = verdict.p_dir - ask
    checks.append(
        Check(
            "edge_over_ask",
            edge >= edge_floor,
            edge,
            edge_floor,
            "probability minus the price you would pay",
        )
    )
    checks.append(
        Check(
            "spread",
            spread is not None and spread <= spread_ceiling,
            spread,
            spread_ceiling,
        )
    )

    # The dead zone is a mid-window rule; see the module docstring.
    distance = context.features.dist_from_window_open_bps
    deadzone_active = context.seconds_elapsed >= settings.deadzone_min_elapsed_s
    if deadzone_active:
        threshold = settings.deadzone_bps * raise_by
        checks.append(
            Check(
                "dead_zone",
                distance is not None and abs(distance) >= threshold,
                abs(distance) if distance is not None else None,
                threshold,
                "TWAP distance from the strike; inside this band the outcome is smoothing noise",
            )
        )

    for check in checks:
        if not check.passed:
            return Refusal(reason=check.name, detail=check.note, checks=tuple(checks))

    kelly = min(KELLY_CAP, _kelly(verdict.p_dir, ask))
    return Signal(
        direction=direction,
        p_dir=verdict.p_dir,
        p_other=verdict.p_other,
        ask=ask,
        bid=side.bid,
        edge=edge,
        quality=verdict.quality,
        confidence=verdict.confidence,
        regime=regime,
        kelly=kelly,
        shares_per_100=100.0 / ask if ask > 0 else 0.0,
        ev_per_100=100.0 * (verdict.p_dir / ask - 1.0) if ask > 0 else 0.0,
        checks=tuple(checks),
    )
