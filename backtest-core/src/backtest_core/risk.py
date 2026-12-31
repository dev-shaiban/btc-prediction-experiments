"""Position sizing, stop/target geometry, and the costs a trade actually pays.

Size is derived from risk, never from a notional guess: the stop distance is the
denominator, so a wider stop buys fewer units and the loss at the stop is the same
fraction of equity either way.  That property is what makes the R multiple comparable
across trades and across volatility regimes, and it is the reason the risk layer is
separate from the signal layer.
"""

from __future__ import annotations

from dataclasses import dataclass

from .feeds.funding import FundingPoint
from .strategy_rules import LONG

INITIAL_EQUITY = 10_000.0


@dataclass(frozen=True)
class RiskPlan:
    direction: str
    entry_price: float
    stop: float
    target: float
    size: float
    notional: float
    risk_amount: float
    risk_per_unit: float
    capped: bool

    @property
    def reward_risk(self) -> float:
        risk = abs(self.entry_price - self.stop)
        reward = abs(self.target - self.entry_price)
        return reward / risk if risk else 0.0


def plan_trade(
    *,
    direction: str,
    entry_price: float,
    atr: float,
    rules,
    equity: float,
    risk_pct: float,
    max_leverage: float,
) -> RiskPlan:
    """Stop, target and size for one entry.

    Returns the plan including whether the leverage cap bound.  When it binds, the trade
    risks less than requested rather than silently taking more leverage than allowed.
    """
    if entry_price <= 0:
        raise ValueError("entry price must be positive")
    if atr <= 0:
        raise ValueError("atr must be positive")

    risk_per_unit = rules.sl_atr * atr
    stop = entry_price - risk_per_unit if direction == LONG else entry_price + risk_per_unit
    target = (
        entry_price + rules.tp_atr * atr if direction == LONG else entry_price - rules.tp_atr * atr
    )

    risk_amount = equity * risk_pct
    size = risk_amount / risk_per_unit
    notional = size * entry_price

    capped = False
    ceiling = equity * max_leverage
    if notional > ceiling:
        notional = ceiling
        size = notional / entry_price
        risk_amount = size * risk_per_unit
        capped = True

    return RiskPlan(
        direction=direction,
        entry_price=entry_price,
        stop=stop,
        target=target,
        size=size,
        notional=notional,
        risk_amount=risk_amount,
        risk_per_unit=risk_per_unit,
        capped=capped,
    )


def fee(notional: float, bps: float) -> float:
    return abs(notional) * bps / 10_000.0


def funding_cost(direction: str, notional: float, points: list[FundingPoint]) -> float:
    """Funding paid while the position is open.  Positive means it cost money.

    A long pays when the rate is positive and receives when it is negative; a short is the
    mirror.  Over two years this averages about 5.2% annualised for a long, which is large
    enough that ignoring it would flatter every long trade in the record.
    """
    sign = 1.0 if direction == LONG else -1.0
    return sign * sum(point.rate for point in points) * abs(notional)
