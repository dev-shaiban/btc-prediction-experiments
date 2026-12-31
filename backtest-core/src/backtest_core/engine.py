"""The replay engine.

The order of operations inside one bar is the part that has to be exactly right, because
this is where retail backtests quietly manufacture returns:

1. **Fill a pending entry at this bar's open.**  A signal produced by bar *i*'s close is
   filled at bar *i+1*'s open.  Nothing is ever filled on the bar that produced it.
2. **Gap check.**  If the bar *opens* beyond the stop or the target, the resting order
   filled there, not at its own price.  Checked before the intrabar walk so a gap is never
   quietly filled at the level it gapped straight through.
3. **Intrabar path.**  That bar's 1-minute candles are walked in time order to decide
   which barrier was touched first.  Where a single minute spans both, it is resolved
   pessimistically *and counted*: `ambiguous_minutes` is the honest measure of how much of
   the result still rests on an assumption instead of on data.
4. **Time stop** at the close, if the position is still unresolved after N bars.
5. **Queue a new signal** from this bar's close.

When a bar has no 1-minute data the engine falls back to the bar's own high/low, which
resolves pessimistically and is counted separately as `bars_without_intrabar`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .feeds.funding import FundingSchedule
from .feeds.klines import Candle
from .intrabar import Minute
from .risk import fee, funding_cost, plan_trade
from .strategy_rules import LONG, Candidate


@dataclass(frozen=True)
class EngineParams:
    taker_bps: float
    maker_bps: float
    market_slippage_bps: float
    tp_as_maker: bool
    initial_equity: float
    funding: FundingSchedule
    pays_funding: bool

    @property
    def slip(self) -> float:
        return self.market_slippage_bps / 10_000.0


@dataclass
class Trade:
    direction: str
    signal_index: int
    entry_ms: int
    entry_price: float
    exit_ms: int
    exit_price: float
    stop: float
    target: float
    notional: float
    risk_amount: float
    exit_reason: str
    gross_pnl: float
    entry_fee: float
    exit_fee: float
    funding: float
    net_pnl: float
    r_multiple: float
    gross_r: float
    bars_held: int
    capped: bool

    @property
    def is_win(self) -> bool:
        return self.net_pnl > 0

    @property
    def hold_hours(self) -> float:
        return (self.exit_ms - self.entry_ms) / 3_600_000


@dataclass
class EngineResult:
    trades: list[Trade] = field(default_factory=list)
    initial_equity: float = 0.0
    final_equity: float = 0.0
    equity_curve: list[tuple[int, float]] = field(default_factory=list)
    ambiguous_minutes: int = 0
    bars_without_intrabar: int = 0
    gap_fills: int = 0
    cap_binds: int = 0
    exposure_bars: int = 0
    total_bars: int = 0
    signals_considered: int = 0
    signals_taken: int = 0
    signals_skipped_busy: int = 0
    # Months whose sub-bars came back short, so the reader can see how much of the
    # intrabar resolution rests on the bar-range fallback.
    incomplete_months: list[str] = field(default_factory=list)

    @property
    def exposure_pct(self) -> float:
        return self.exposure_bars / self.total_bars if self.total_bars else 0.0


@dataclass
class _Position:
    direction: str
    entry_ms: int
    entry_price: float
    stop: float
    target: float
    size: float
    notional: float
    risk_amount: float
    risk_per_unit: float
    capped: bool
    signal_index: int
    bars_held: int = 0


def _stop_fill(direction: str, stop: float, minute_open: float, slip: float) -> float:
    """Worse of the stop and the minute's open, then slippage if it filled at the stop.

    A minute that opens beyond the stop means the order filled at the open; charging
    slippage on top of a gap would double-count the same bad luck.
    """
    if direction == LONG:
        if minute_open <= stop:
            return minute_open
        return stop * (1.0 - slip)
    if minute_open >= stop:
        return minute_open
    return stop * (1.0 + slip)


def _market_fill(direction: str, price: float, slip: float) -> float:
    return price * (1.0 + slip) if direction == LONG else price * (1.0 - slip)


def run_engine(
    *,
    bars: Sequence[Candle],
    minutes_for: Callable[[int], list[Minute] | None],
    entries: dict[int, Candidate],
    params: EngineParams,
    rules,
    risk_pct: float,
    max_leverage: float,
) -> EngineResult:
    """Replay `bars` with the given entry signals.  No network, no lookahead."""
    result = EngineResult(
        initial_equity=params.initial_equity,
        total_bars=len(bars),
    )
    equity = params.initial_equity
    result.equity_curve.append((bars[0].open_time_ms if bars else 0, equity))

    position: _Position | None = None
    pending: Candidate | None = None
    slip = params.slip

    for index, bar in enumerate(bars):
        # --- 1. fill a pending entry at this bar's open -------------------------
        if position is None and pending is not None:
            candidate = pending
            pending = None
            direction = candidate.direction
            entry_price = _market_fill(direction, bar.open, slip)
            plan = plan_trade(
                direction=direction,
                entry_price=entry_price,
                atr=candidate.atr,
                rules=rules,
                equity=equity,
                risk_pct=risk_pct,
                max_leverage=max_leverage,
            )
            if plan.capped:
                result.cap_binds += 1
            position = _Position(
                direction=direction,
                entry_ms=bar.open_time_ms,
                entry_price=plan.entry_price,
                stop=plan.stop,
                target=plan.target,
                size=plan.size,
                notional=plan.notional,
                risk_amount=plan.risk_amount,
                risk_per_unit=plan.risk_per_unit,
                capped=plan.capped,
                signal_index=candidate.signal_index,
            )
            result.signals_taken += 1

        # --- 2..4. manage the open position through this bar --------------------
        exit_reason: str | None = None
        exit_price = 0.0

        if position is not None:
            result.exposure_bars += 1
            position.bars_held += 1

            # 2. gap: the bar opened beyond a barrier, so that is where we filled.
            if position.direction == LONG:
                if bar.open <= position.stop:
                    exit_reason, exit_price = "stop_gap", bar.open
                elif bar.open >= position.target:
                    exit_reason, exit_price = "target_gap", bar.open
            else:
                if bar.open >= position.stop:
                    exit_reason, exit_price = "stop_gap", bar.open
                elif bar.open <= position.target:
                    exit_reason, exit_price = "target_gap", bar.open
            if exit_reason is not None:
                result.gap_fills += 1

            # 3. intrabar path
            if exit_reason is None:
                minutes = minutes_for(bar.open_time_ms)
                synthetic = False
                if not minutes:
                    # No sub-bar data: fall back to the bar's own range, which resolves
                    # pessimistically in the loop below.
                    minutes = [(bar.open_time_ms, bar.open, bar.high, bar.low, bar.close)]
                    synthetic = True
                    result.bars_without_intrabar += 1

                for _ms, open_, high, low, _close in minutes:
                    if position.direction == LONG:
                        hit_stop = low <= position.stop
                        hit_target = high >= position.target
                    else:
                        hit_stop = high >= position.stop
                        hit_target = low <= position.target

                    if hit_stop and hit_target:
                        # One minute spanning both barriers: unknowable without ticks, so
                        # take the stop and count it.
                        if not synthetic:
                            result.ambiguous_minutes += 1
                        exit_reason = "stop_ambiguous"
                        exit_price = _stop_fill(position.direction, position.stop, open_, slip)
                        break
                    if hit_stop:
                        exit_reason = "stop"
                        exit_price = _stop_fill(position.direction, position.stop, open_, slip)
                        break
                    if hit_target:
                        exit_reason = "target"
                        exit_price = position.target
                        break

            # 4. time stop at the close
            if exit_reason is None and position.bars_held >= rules.time_stop_bars:
                exit_reason = "time_stop"
                exit_price = _market_fill(position.direction, bar.close, slip)

            if exit_reason is not None:
                trade = _close_trade(
                    position=position,
                    exit_reason=exit_reason,
                    exit_price=exit_price,
                    exit_ms=bar.close_time_ms,
                    params=params,
                )
                equity += trade.net_pnl
                result.trades.append(trade)
                result.equity_curve.append((trade.exit_ms, equity))
                position = None

        # --- 5. queue a signal produced by this bar's close ---------------------
        if index in entries:
            result.signals_considered += 1
            if position is None and pending is None:
                pending = entries[index]
            else:
                result.signals_skipped_busy += 1

    # Close anything still open at the last bar's close, so the record has no phantom
    # open position and the equity curve matches the trade list.
    if position is not None and bars:
        final = bars[-1]
        trade = _close_trade(
            position=position,
            exit_reason="end_of_data",
            exit_price=_market_fill(position.direction, final.close, slip),
            exit_ms=final.close_time_ms,
            params=params,
        )
        equity += trade.net_pnl
        result.trades.append(trade)
        result.equity_curve.append((trade.exit_ms, equity))

    result.final_equity = equity
    return result


def _close_trade(
    *,
    position: _Position,
    exit_reason: str,
    exit_price: float,
    exit_ms: int,
    params: EngineParams,
) -> Trade:
    exit_notional = position.size * exit_price
    entry_fee = fee(position.notional, params.taker_bps)
    # A target exit is a resting limit order when configured, so it earns the maker fee;
    # a gapped target is treated the same way for consistency.
    is_limit_exit = exit_reason in {"target", "target_gap"} and params.tp_as_maker
    exit_fee = fee(exit_notional, params.maker_bps if is_limit_exit else params.taker_bps)

    funding = 0.0
    if params.pays_funding:
        funding = funding_cost(
            position.direction,
            position.notional,
            params.funding.between(position.entry_ms, exit_ms),
        )

    sign = 1.0 if position.direction == LONG else -1.0
    gross = (exit_price - position.entry_price) * position.size * sign
    net = gross - entry_fee - exit_fee - funding

    return Trade(
        direction=position.direction,
        signal_index=position.signal_index,
        entry_ms=position.entry_ms,
        entry_price=position.entry_price,
        exit_ms=exit_ms,
        exit_price=exit_price,
        stop=position.stop,
        target=position.target,
        notional=position.notional,
        risk_amount=position.risk_amount,
        exit_reason=exit_reason,
        gross_pnl=gross,
        entry_fee=entry_fee,
        exit_fee=exit_fee,
        funding=funding,
        net_pnl=net,
        r_multiple=net / position.risk_amount if position.risk_amount else 0.0,
        gross_r=(
            (exit_price - position.entry_price) * sign / position.risk_per_unit
            if position.risk_per_unit
            else 0.0
        ),
        bars_held=position.bars_held,
        capped=position.capped,
    )
