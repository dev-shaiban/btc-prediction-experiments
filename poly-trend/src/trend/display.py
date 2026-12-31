"""Terminal tables specific to this experiment."""

from __future__ import annotations

from backtest_core.display import coloured, console, make_table, note, num, pct, plain
from backtest_core.metrics import Metrics, brier_score, calibration_table

from .backtest import Group

# What the author paid per million input tokens in October 2026.
USD_PER_M_TOKENS = 0.042


def render_header(settings, history, days: int) -> None:
    rules = settings.rules
    console.rule(
        f"{settings.instrument.name} {settings.symbol}  {len(history.bars)} x 1H bars, "
        f"{days} days  rules {rules.fingerprint()}"
    )
    note(
        f"risk {settings.risk_pct:.1%}/trade  stop {rules.sl_atr}xATR  target {rules.tp_atr}xATR"
        f"  time stop {rules.time_stop_bars}h  taker {settings.taker_bps:g}bps  "
        f"maker {settings.maker_bps:g}bps  slippage {settings.market_slippage_bps:g}bps"
    )


def render_grid(grid: dict[tuple[float, float], Metrics]) -> None:
    stops = sorted({sl for sl, _rr in grid})
    ratios = sorted({rr for _sl, rr in grid})
    table = make_table(
        "expectancy R by stop size (rows) and reward:risk (columns)",
        "stop",
        *(f"{rr:.1f}" for rr in ratios),
    )
    for sl in stops:
        cells = (grid[sl, rr].expectancy_r for rr in ratios)
        table.add_row(f"{sl:.1f}x", *(coloured(num(value, 3), value) for value in cells))
    console.print(table)


def render_answers(title: str, counts: dict[str, int], run) -> None:
    total = sum(counts.values()) or 1
    console.print(
        f"[bold]{title}[/bold]  "
        + "  ".join(f"{name} {count} ({count / total:.0%})" for name, count in counts.items())
    )
    note(
        f"{run.cached} answers from cache, {run.fresh} new calls, {len(run.errors)} failed, "
        f"{run.input_tokens:,} new input tokens "
        f"(about ${run.input_tokens * USD_PER_M_TOKENS / 1e6:.2f})"
    )


def render_calibration(title: str, pairs: list[tuple[float, float]]) -> None:
    """Stated probability against how often it came true.

    The Brier score is shown next to that of always answering the average win rate, because
    for a 1:2 strategy that constant already scores about 0.22.
    """
    if not pairs:
        return
    base_rate = sum(outcome for _stated, outcome in pairs) / len(pairs)
    table = make_table(
        f"{title} (Brier {brier_score(pairs):.4f}; always answering {base_rate:.1%} "
        f"scores {base_rate * (1 - base_rate):.4f})",
        "stated", "n", "mean stated", "came true", "gap",
    )  # fmt: skip
    for name, count, stated, realised, gap in calibration_table(pairs):
        if count:
            table.add_row(name, f"{count}", plain(stated, 3), plain(realised, 3), num(gap, 3))
    console.print(table)


def render_fifths(title: str, rows: list[tuple[float, float, int, float]]) -> None:
    if not rows:
        return
    table = make_table(title, "answers", "n", "win rate")
    for low, high, count, win_rate in rows:
        table.add_row(f"{low:.2f} to {high:.2f}", f"{count}", pct(win_rate))
    console.print(table)


def render_thesis_sweep(rows: list[tuple[float, int, Metrics]]) -> None:
    table = make_table(
        "what each thesis threshold would have produced (reported, not used)",
        "thesis >=", "setups kept", "trades", "win rate", "expectancy R", "net PnL",
    )  # fmt: skip
    for threshold, kept, m in rows:
        table.add_row(
            f"{threshold:.2f}",
            f"{kept}",
            f"{m.trades}",
            pct(m.win_rate),
            num(m.expectancy_r, 3),
            coloured(num(m.net_pnl_pct, 1, "%"), m.net_pnl_pct),
        )
    console.print(table)


def render_groups(title: str, groups: list[Group]) -> None:
    if not groups:
        return
    table = make_table(title, "group", "n", "win rate", "95% interval", "expectancy R")
    for entry in groups:
        low, high = entry.win_rate_ci
        table.add_row(
            entry.name,
            f"{entry.n}",
            pct(entry.win_rate, 0),
            f"{low:.0%} to {high:.0%}",
            coloured(num(entry.expectancy_r, 3), entry.expectancy_r),
        )
    console.print(table)
