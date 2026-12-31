"""Terminal tables shared by the experiments."""

from __future__ import annotations

from collections import Counter

from rich.console import Console
from rich.table import Table

from .engine import EngineResult
from .metrics import Metrics

console = Console()


def note(message: str) -> None:
    console.print(message, style="dim", highlight=False)


def num(value: float | None, digits: int = 2, suffix: str = "") -> str:
    """Signed."""
    return "n/a" if value is None else f"{value:+,.{digits}f}{suffix}"


def plain(value: float | None, digits: int = 2, suffix: str = "") -> str:
    return "n/a" if value is None else f"{value:,.{digits}f}{suffix}"


def pct(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value * 100:.{digits}f}%"


def interval(bounds: tuple[float, float] | None, digits: int = 3) -> str:
    return "" if bounds is None else f" [{bounds[0]:+.{digits}f}, {bounds[1]:+.{digits}f}]"


def coloured(text: str, value: float | None) -> str:
    """Green above zero, red below."""
    if not value:
        return text
    colour = "green" if value > 0 else "red"
    return f"[{colour}]{text}[/{colour}]"


def make_table(title: str, *columns: str) -> Table:
    """A table whose first column is a label and the rest are right-aligned numbers."""
    table = Table(title=title, title_justify="left")
    table.add_column(columns[0], style="dim")
    for column in columns[1:]:
        table.add_column(column, justify="right")
    return table


def render_comparison(metrics: list[Metrics]) -> None:
    table = make_table(
        "strategy comparison",
        "strategy", "trades", "win rate", "expectancy R", "profit factor", "net PnL",
        "max DD", "Sharpe", "exposure",
    )  # fmt: skip
    for m in metrics:
        table.add_row(
            m.name,
            f"{m.trades}",
            pct(m.win_rate),
            num(m.expectancy_r, 3) + interval(m.expectancy_ci),
            plain(m.profit_factor),
            coloured(num(m.net_pnl_pct, 1, "%"), m.net_pnl_pct),
            plain(m.max_drawdown_pct, 1, "%"),
            num(m.sharpe),
            plain(m.exposure_pct, 1, "%"),
        )
    console.print(table)
    note("expectancy carries a 95% bootstrap interval: one that spans zero is a null result")


def render_geometry(metrics: list[Metrics]) -> None:
    """The realised average win and loss, and the win rate they would need."""
    table = make_table(
        "realised geometry (intended: +2.0R and -1.0R)",
        "strategy", "avg win R", "avg loss R", "break-even win rate", "actual win rate",
        "avg hold (h)",
    )  # fmt: skip
    for m in metrics:
        needed = m.break_even_win_rate
        if needed is None:
            continue
        table.add_row(
            m.name,
            num(m.avg_win_r, 3),
            num(m.avg_loss_r, 3),
            pct(needed),
            coloured(pct(m.win_rate), m.win_rate - needed),
            plain(m.avg_hold_hours, 1),
        )
    console.print(table)


def render_costs(metrics: list[Metrics]) -> None:
    table = make_table(
        "where the money went",
        "strategy", "gross PnL", "fees", "funding", "net PnL", "gross R/trade", "fees R/trade",
    )  # fmt: skip
    for m in metrics:
        if m.trades:
            table.add_row(
                m.name,
                num(m.gross_pnl, 0),
                num(-m.fees_paid, 0),
                num(-m.funding_paid, 0),
                num(m.net_pnl, 0),
                num(m.avg_gross_r, 3),
                plain(m.avg_fee_r, 3),
            )
    console.print(table)


def render_parts(title: str, parts: list[Metrics]) -> None:
    """Part of a result per row: by period, or by direction."""
    if not parts:
        return
    table = make_table(title, "part", "trades", "win rate", "expectancy R", "net PnL", "max DD")
    for m in parts:
        table.add_row(
            m.name,
            f"{m.trades}",
            pct(m.win_rate),
            num(m.expectancy_r, 3),
            coloured(num(m.net_pnl_pct, 1, "%"), m.net_pnl_pct),
            plain(m.max_drawdown_pct, 1, "%"),
        )
    console.print(table)


def render_mechanics(result: EngineResult) -> None:
    """How the trades came about, and how much of the result rests on assumptions."""
    note(
        f"signals {result.signals_considered}, taken {result.signals_taken}, "
        f"skipped while in a trade {result.signals_skipped_busy}"
    )
    reasons = Counter(trade.exit_reason for trade in result.trades)
    note("exits " + "  ".join(f"{name} {count}" for name, count in sorted(reasons.items())))
    note(
        f"sub-bars spanning both barriers {result.ambiguous_minutes} (counted as stops), "
        f"gap fills {result.gap_fills}, leverage cap bound {result.cap_binds} times, "
        f"traded bars with no sub-bars {result.bars_without_intrabar} (used the bar's range)"
    )
    if result.incomplete_months:
        console.print("[yellow]incomplete months[/yellow] " + ", ".join(result.incomplete_months))
