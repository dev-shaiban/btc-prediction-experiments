"""Terminal tables specific to the Kronos experiment."""

from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime

from backtest_core.display import coloured, console, make_table, note, num, pct, plain
from backtest_core.metrics import Metrics

from .signals import ForecastAudit, Momentum, SeedStability, Selectivity


def render_header(settings, history) -> None:
    first, last = (
        datetime.fromtimestamp(ms / 1000, tz=UTC) for ms in (history.start_ms, history.end_ms)
    )
    console.rule(
        f"{settings.instrument.name} {settings.symbol}  {len(history.bars)} x {history.interval} "
        f"bars  {first:%Y-%m-%d} to {last:%Y-%m-%d}  signal {settings.signal.fingerprint()}"
    )
    note("  ".join(f"{name} {value}" for name, value in asdict(settings.signal).items()))
    note(
        f"risk {settings.risk_pct:.1%}/trade  stop {settings.rules.sl_atr}xATR  "
        f"target {settings.rules.tp_atr}xATR  taker {settings.taker_bps:g}bps  "
        f"maker {settings.maker_bps:g}bps  slippage {settings.market_slippage_bps:g}bps"
    )


def render_audit(audit: ForecastAudit, *, bars: str) -> None:
    """Whether the forecast knows anything, before stops and fees."""

    def span(bounds: tuple[float, float] | None, digits: int) -> str:
        return f"{bounds[0]:.{digits}f} to {bounds[1]:.{digits}f}" if bounds else ""

    table = make_table(
        f"raw forecast, {audit.n} {bars} bars (no stops, no fees)",
        "metric",
        "value",
        "95% interval",
    )
    table.add_row("direction right", pct(audit.hit_rate), span(audit.hit_rate_ci, 3))
    table.add_row("always answering up", pct(audit.up_share), "")
    table.add_row("correlation", num(audit.correlation, 3), span(audit.correlation_ci, 3))
    table.add_row("mean error", plain(audit.mae_bps, 0, " bps"), "")
    table.add_row("mean error of 'no change'", plain(audit.mae_zero_bps, 0, " bps"), "")
    table.add_row("mean predicted move", num(audit.mean_r_pred_bps, 1, " bps"), "")
    table.add_row("mean realised move", num(audit.mean_realised_bps, 1, " bps"), "")
    table.add_row("average predicted move in ATRs", plain(audit.abs_r_pred_over_atr), "")
    console.print(table)
    note(
        "neighbouring forecasts share most of their horizon, so the intervals resample "
        "blocks of consecutive bars rather than single bars"
    )


def render_momentum(result: Momentum) -> None:
    table = make_table(
        "forecasts by year", "year", "n", "mean predicted", "mean realised", "direction right"
    )
    for row in result.years:
        table.add_row(
            f"{row.year}",
            f"{row.n}",
            num(row.mean_predicted * 100, 1, "%"),
            num(row.mean_realised * 100, 1, "%"),
            pct(row.hit_rate),
        )
    console.print(table)
    note(
        f"correlation of the recent move with the predicted move "
        f"{num(result.predicted_after, 3)}, with the realised move "
        f"{num(result.realised_after, 3)} (negative means it bets on a reversal)"
    )


def render_selectivity(sweep: list[Selectivity], *, shipped_k: float) -> None:
    table = make_table(
        "what each threshold selects (reported, not used)",
        "k x ATR", "long", "short", "no trade", "traded",
    )  # fmt: skip
    for row in sweep:
        marker = " <- used" if row.k_atr == shipped_k else ""
        table.add_row(
            f"{row.k_atr:.2f}{marker}",
            f"{row.longs}",
            f"{row.shorts}",
            f"{row.neutral}",
            pct(row.share),
        )
    console.print(table)


def render_time_stops(rows: list[tuple[int, Metrics]], *, shipped: int) -> None:
    table = make_table(
        "time stop sensitivity (reported, not used)",
        "bars", "trades", "win rate", "break-even", "expectancy R", "net PnL",
    )  # fmt: skip
    for bars, m in rows:
        marker = " <- used" if bars == shipped else ""
        table.add_row(
            f"{bars}{marker}",
            f"{m.trades}",
            pct(m.win_rate),
            pct(m.break_even_win_rate),
            num(m.expectancy_r, 3),
            coloured(num(m.net_pnl_pct, 1, "%"), m.net_pnl_pct),
        )
    console.print(table)


def render_seed(stability: SeedStability) -> None:
    table = make_table("the same bars forecast with another random seed", "metric", "value")
    table.add_row("bars compared", f"{stability.n}")
    table.add_row("signal changed", f"{stability.label_changes} ({pct(stability.change_rate)})")
    table.add_row("long became short or the reverse", f"{stability.direction_flips}")
    table.add_row("mean change in predicted move", plain(stability.mean_abs_delta_bps, 1, " bps"))
    console.print(table)
