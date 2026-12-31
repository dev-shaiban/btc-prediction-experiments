"""Running entry signals through the engine, and the comparisons made from the result."""

from __future__ import annotations

from datetime import UTC, datetime

from .config import BacktestSettings, Rules
from .engine import EngineParams, EngineResult, Trade, run_engine
from .feeds.klines import DAY_MS
from .history import History
from .intrabar import IntrabarSource
from .metrics import Metrics, compute_metrics
from .risk import INITIAL_EQUITY, fee
from .strategy_rules import LONG, SHORT, Candidate


def engine_params(settings: BacktestSettings, history: History) -> EngineParams:
    return EngineParams(
        taker_bps=settings.taker_bps,
        maker_bps=settings.maker_bps,
        market_slippage_bps=settings.market_slippage_bps,
        tp_as_maker=settings.tp_as_maker,
        initial_equity=INITIAL_EQUITY,
        funding=history.funding,
        pays_funding=settings.instrument.pays_funding,
    )


def replay(
    history: History,
    settings: BacktestSettings,
    entries: dict[int, Candidate],
    *,
    rules: Rules | None = None,
) -> EngineResult:
    """One pass of the engine over the whole sample, one position at a time."""
    source = IntrabarSource(settings, interval=history.interval, until_ms=history.end_ms)
    result = run_engine(
        bars=history.bars,
        minutes_for=source.minutes,
        entries=entries,
        params=engine_params(settings, history),
        rules=rules or settings.rules,
        risk_pct=settings.risk_pct,
        max_leverage=settings.max_leverage,
    )
    result.incomplete_months = source.incomplete_months
    return result


def trade_each_signal(
    history: History, settings: BacktestSettings, entries: dict[int, Candidate]
) -> dict[int, Trade]:
    """What each signal would have done on its own, keyed by signal index.

    `replay` skips signals that arrive while a position is open, so scoring a model on its
    trades alone ignores most of its answers.  Signals too close to the end of the sample to
    resolve are left out.
    """
    source = IntrabarSource(settings, interval=history.interval, until_ms=history.end_ms)
    params = engine_params(settings, history)
    trades: dict[int, Trade] = {}
    for index, candidate in sorted(entries.items()):
        result = run_engine(
            bars=history.bars[index : index + settings.rules.time_stop_bars + 1],
            minutes_for=source.minutes,
            entries={0: candidate},
            params=params,
            rules=settings.rules,
            risk_pct=settings.risk_pct,
            max_leverage=settings.max_leverage,
        )
        if result.trades and result.trades[0].exit_reason != "end_of_data":
            trades[index] = result.trades[0]
    return trades


def metrics_for(name: str, result: EngineResult, history: History) -> Metrics:
    return compute_metrics(name, result, start_ms=history.start_ms, end_ms=history.end_ms)


def _part(trades: list[Trade], start_equity: float, start_ms: int) -> EngineResult:
    """A result made of some of the trades, with its own equity curve."""
    equity = start_equity
    curve = [(start_ms, equity)]
    for trade in trades:
        equity += trade.net_pnl
        curve.append((trade.exit_ms, equity))
    return EngineResult(
        trades=trades, initial_equity=start_equity, final_equity=equity, equity_curve=curve
    )


def period_metrics(result: EngineResult, history: History, *, periods: int = 4) -> list[Metrics]:
    """Metrics for consecutive equal parts of the sample.

    Nothing is fitted, so this is not an overfitting test.  It shows whether a result holds
    throughout or comes from one stretch.  Each part starts from the equity the strategy
    actually had, so the returns compound to the total.
    """
    if not result.trades:
        return []
    span = history.end_ms - history.start_ms
    out: list[Metrics] = []
    equity = result.initial_equity
    for index in range(periods):
        low = history.start_ms + span * index // periods
        high = history.start_ms + span * (index + 1) // periods
        part = _part([t for t in result.trades if low <= t.entry_ms < high], equity, low)
        first, last = (datetime.fromtimestamp(ms / 1000, tz=UTC) for ms in (low, high))
        label = f"{first:%Y-%m-%d} to {last:%Y-%m-%d}"
        out.append(compute_metrics(label, part, start_ms=low, end_ms=high))
        equity = part.final_equity
    return out


def direction_metrics(result: EngineResult, history: History) -> list[Metrics]:
    """Longs and shorts separately, which is how a directional bias shows up."""
    out = []
    for direction in (LONG, SHORT):
        trades = [trade for trade in result.trades if trade.direction == direction]
        if trades:
            part = _part(trades, result.initial_equity, history.start_ms)
            out.append(metrics_for(direction, part, history))
    return out


def buy_and_hold(history: History, settings: BacktestSettings) -> Metrics:
    """Hold from the first open to the last close, paying the same fees and funding.

    The equity curve is marked to market daily.  A two-point curve would report no drawdown
    and hide the risk this baseline carries.
    """
    bars = history.bars
    slip = settings.market_slippage_bps / 10_000
    entry_price = bars[0].open * (1 + slip)
    exit_price = bars[-1].close * (1 - slip)
    size = INITIAL_EQUITY / entry_price
    entry_fee = fee(INITIAL_EQUITY, settings.taker_bps)
    exit_fee = fee(size * exit_price, settings.taker_bps)

    settlements = history.funding.between(history.start_ms, history.end_ms)
    funding = 0.0
    cursor = 0
    curve = [(history.start_ms, INITIAL_EQUITY - entry_fee)]
    next_day = history.start_ms // DAY_MS * DAY_MS + DAY_MS
    for bar in bars:
        while cursor < len(settlements) and settlements[cursor].ts_ms < bar.close_time_ms:
            funding += settlements[cursor].rate * INITIAL_EQUITY
            cursor += 1
        while bar.open_time_ms >= next_day:
            equity = INITIAL_EQUITY - entry_fee + (bar.open - entry_price) * size - funding
            curve.append((next_day - 1, equity))
            next_day += DAY_MS

    gross = (exit_price - entry_price) * size
    net = gross - entry_fee - exit_fee - funding
    curve.append((history.end_ms, INITIAL_EQUITY + net))
    trade = Trade(
        direction=LONG,
        signal_index=0,
        entry_ms=history.start_ms,
        entry_price=entry_price,
        exit_ms=history.end_ms,
        exit_price=exit_price,
        stop=0.0,
        target=0.0,
        notional=INITIAL_EQUITY,
        risk_amount=INITIAL_EQUITY,
        exit_reason="buy_and_hold",
        gross_pnl=gross,
        entry_fee=entry_fee,
        exit_fee=exit_fee,
        funding=funding,
        net_pnl=net,
        r_multiple=net / INITIAL_EQUITY,
        gross_r=gross / INITIAL_EQUITY,
        bars_held=len(bars),
        capped=False,
    )
    held = EngineResult(
        trades=[trade],
        initial_equity=INITIAL_EQUITY,
        final_equity=INITIAL_EQUITY + net,
        total_bars=len(bars),
        equity_curve=curve,
        exposure_bars=len(bars),
    )
    return metrics_for("buy and hold", held, history)
