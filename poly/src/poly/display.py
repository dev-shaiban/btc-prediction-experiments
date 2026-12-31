"""Terminal rendering.

Nothing in this module is load-bearing for the decision: it exists so the numbers
behind a signal (or the absence of one) can be read at a glance.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .calendar import ET
from .decision import Decision, Refusal, Signal
from .jev import JevResult
from .state import WindowContext

if TYPE_CHECKING:
    from .backtest import BacktestResult
    from .report import Report

console = Console()

_REGIME_STYLE = {
    "NORMAL": "green",
    "SESSION_BOUNDARY": "yellow",
    "EVENT": "yellow",
    "VOL_SPIKE": "red",
}


def _fmt(value: object, *, digits: int = 2, suffix: str = "") -> str:
    if value is None:
        return "[dim]n/a[/dim]"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:,.{digits}f}{suffix}"
    return f"{value}{suffix}"


def render_context(context: WindowContext, *, notes: bool = True) -> None:
    """One screen describing the window as the evaluator sees it."""
    header = Text()
    header.append(
        f"{context.window_start_utc.strftime('%H:%M:%S')}-"
        f"{context.window_end_utc.strftime('%H:%M:%S')}Z  ",
        style="bold",
    )
    header.append(f"{_et_label(context)}  ")
    header.append(f"{context.eval_mode}  ", style="cyan")
    header.append(f"+{context.seconds_elapsed:.0f}s  ")
    header.append(f"BTC {_fmt(context.last_price, digits=1)}", style="bold")
    console.print(Panel(header, border_style="blue", expand=False))

    features = Table.grid(padding=(0, 2))
    features.add_column(style="dim", justify="right")
    features.add_column()
    features.add_column(style="dim", justify="right")
    features.add_column()
    f = context.features
    features.add_row("ret 1m", _fmt(f.ret_1m_bps, suffix=" bps"), "ret 15m", _fmt(f.ret_15m_bps, suffix=" bps"))
    features.add_row("ret 5m", _fmt(f.ret_5m_bps, suffix=" bps"), "ret 60m", _fmt(f.ret_60m_bps, suffix=" bps"))
    features.add_row("atr14 5m", _fmt(f.atr14_5m_bps, suffix=" bps"), "vol/min", _fmt(f.vol_per_min_bps, suffix=" bps"))
    features.add_row("taker buy", _fmt(f.taker_buy_ratio_last, digits=3), "run len", _fmt(f.run_len))
    features.add_row("range pos", _fmt(f.range_pos20, digits=3), "big candle", _fmt(f.big_candle))
    features.add_row(
        "twap vs open",
        _fmt(f.dist_from_window_open_bps, suffix=" bps"),
        "strike twap",
        _fmt(context.twap_start, digits=1),
    )
    console.print(features)

    deriv = context.derivatives
    if deriv is not None:
        deriv_table = Table.grid(padding=(0, 2))
        deriv_table.add_column(style="dim", justify="right")
        deriv_table.add_column()
        deriv_table.add_column(style="dim", justify="right")
        deriv_table.add_column()
        deriv_table.add_row(
            "funding",
            f"{_fmt(deriv.funding_rate * 1e4 if deriv.funding_rate is not None else None, digits=3, suffix=' bps')}"
            f" (pct {_fmt(deriv.funding_pctile)})",
            "basis",
            _fmt(deriv.basis_bps, suffix=" bps"),
        )
        deriv_table.add_row(
            "open interest",
            f"{_fmt(deriv.oi_btc, digits=0)} BTC",
            "oi 5m chg",
            _fmt(deriv.oi_chg_pct_5m, suffix="%"),
        )
        deriv_table.add_row(
            "oi z20",
            _fmt(deriv.oi_z20),
            "next funding",
            _fmt(deriv.next_funding_dt.strftime("%H:%MZ") if deriv.next_funding_dt else None),
        )
        console.print(deriv_table)

    venues = context.venues
    if venues is not None:
        parts = [
            f"{name} {_fmt(quote.last, digits=1)}" for name, quote in venues.quotes.items()
        ]
        console.print(
            "[dim]venues[/dim] " + "   ".join(parts)
            + f"   [dim]dispersion[/dim] {_fmt(venues.dispersion_bps, suffix=' bps')}"
            + f"   [dim]skew[/dim] {venues.skew_ms}ms"
        )

    reg = context.regime
    style = _REGIME_STYLE.get(reg.label, "white")
    regime_line = Text()
    regime_line.append(f"regime {reg.label}", style=f"bold {style}")
    if reg.flags:
        regime_line.append(f"  flags: {', '.join(reg.flags)}")
    if reg.latched:
        regime_line.append(
            f"  latched ({reg.windows_since_shock} windows since shock"
            f"{', initial spike' if reg.initial_spike else ''})"
        )
    console.print(regime_line)

    z = reg.last_closed
    console.print(
        "[dim]last closed candle z[/dim] "
        f"ret {_fmt(z.ret_z)}  vol {_fmt(z.vol_z)}  range {_fmt(z.range_z)}  "
        f"shock {_fmt(z.shock_z)}"
    )

    cal = context.calendar_status
    console.print(
        "[dim]calendar[/dim] "
        f"session {_fmt(cal.session)}  to {_fmt(cal.minutes_to_session, suffix='m')}  "
        f"since {_fmt(cal.minutes_since_session, suffix='m')}  "
        f"event {_fmt(cal.active_event)}  "
        f"events seeded: {_fmt(cal.events_seeded)}"
    )

    market = context.market
    if market is None:
        console.print("[red]polymarket[/red] no market resolved for this window")
    else:
        console.print(
            f"[dim]polymarket[/dim] {market.slug}  source {market.source}  "
            f"UP bid/ask {_fmt(market.up.bid)}/{_fmt(market.up.ask)}  "
            f"spread {_fmt(market.up.spread, digits=3)}  "
            f"depth {_fmt(market.up.depth_usd, digits=0, suffix=' USD')}  "
            f"book age {_fmt(market.book_age_s, digits=0, suffix='s')}"
        )
        for note in market.notes:
            console.print(f"[dim]  note: {note}[/dim]")

    if notes and context.data_gaps:
        console.print("[yellow]data gaps[/yellow]")
        for gap in context.data_gaps:
            console.print(f"  [yellow]-[/yellow] {gap}")

    console.print(
        f"[dim]assembled in {context.total_ms}ms "
        f"({', '.join(f'{k} {v}ms' for k, v in context.timings_ms.items())}) "
        f"clock offset {context.server_offset_ms:+.0f}ms[/dim]"
    )


def render_state(state: dict) -> None:
    console.print(Panel(Text("state sent to Jev", style="bold"), border_style="magenta", expand=False))
    console.print_json(json.dumps(state, default=str))


def render_jev(result: JevResult) -> None:

    if not result.ok:
        console.print(f"[red]jev call failed:[/red] {result.error}")
        return
    verdict = result.verdict
    assert verdict is not None
    line = Text()
    line.append("Jev  ", style="bold")
    style = "green" if verdict.direction == "UP" else "red"
    line.append(f"{verdict.direction} {verdict.p_dir:.3f}", style=f"bold {style}")
    line.append(f"   conf {verdict.confidence:.2f}")
    line.append(f"   push {verdict.push:.3f} (quality {verdict.quality:.2f})")
    console.print(line)
    distribution = "  ".join(
        f"{name} {value:.3f}" for name, value in sorted(verdict.probabilities.items())
    )
    console.print(f"[dim]     probabilities[/dim] {distribution}")
    meta = []
    if result.model:
        meta.append(f"model {result.model}")
    if result.input_tokens is not None:
        meta.append(f"tokens in {result.input_tokens} out {result.output_tokens}")
    if result.latency_ms is not None:
        meta.append(f"{result.latency_ms}ms")
    if meta:
        console.print("[dim]     " + ", ".join(meta) + "[/dim]")


def render_decision(decision: Decision) -> None:

    if isinstance(decision, Signal):
        body = Table.grid(padding=(0, 2))
        body.add_column(style="dim", justify="right")
        body.add_column()
        body.add_row("buy", f"[bold]{decision.direction}[/bold] at or below {decision.ask:.2f}")
        body.add_row(
            "edge",
            f"{decision.edge:+.4f}   (p {decision.p_dir:.3f} - ask {decision.ask:.2f})",
        )
        if decision.bid is not None:
            body.add_row("market", f"bid {decision.bid:.2f} / ask {decision.ask:.2f}")
        body.add_row(
            "size",
            f"{decision.shares_per_100:,.1f} shares per $100  "
            f"($100 -> ${decision.payout_per_100:,.2f} if {decision.direction})",
        )
        body.add_row(
            "expected",
            f"{decision.ev_per_100:+,.2f} per $100   Kelly {decision.kelly:.2f} "
            f"(capped at 0.25)",
        )
        body.add_row("regime", decision.regime)
        console.print(
            Panel(
                body,
                title="[bold green]SIGNAL[/bold green]",
                border_style="green",
                expand=False,
            )
        )
        return

    reason = decision.reason
    console.print(
        f"[dim]no signal[/dim]  [yellow]{reason}[/yellow]"
        + (f"  {decision.detail}" if decision.detail else "")
    )
    for check in decision.checks:
        if not check.passed:
            value = "n/a" if check.value is None else f"{check.value:,.4f}"
            threshold = "n/a" if check.threshold is None else f"{check.threshold:,.4f}"
            console.print(
                f"[dim]  {check.name}: {value} vs threshold {threshold}"
                + (f" -- {check.note}" if check.note else "")
                + "[/dim]"
            )


def render_loop_line(*, context: WindowContext, result: JevResult | None, decision: Decision | None) -> None:
    """One line per window, so a long run stays readable."""

    line = Text()
    line.append(f"[{context.window_start_utc.strftime('%H:%M:%S')}Z] ", style="dim")
    line.append(
        f"{context.window_start_utc.strftime('%H:%M')}-"
        f"{context.window_end_utc.strftime('%H:%M')}  "
    )
    line.append(f"BTC {_fmt(context.last_price, digits=1)}  ")
    style = _REGIME_STYLE.get(context.regime.label, "white")
    line.append(f"{context.regime.label}", style=style)
    if context.regime.latched:
        line.append(f"(latched ws={context.regime.windows_since_shock})", style=style)

    if result is None:
        console.print(line)
        return
    if not result.ok:
        line.append(f"  {context.eval_mode}  ")
        line.append("model failed", style="bold red")
        console.print(line)
        return

    verdict = result.verdict
    assert verdict is not None
    line.append(f"  {context.eval_mode}  ")
    direction_style = "green" if verdict.direction == "UP" else "red"
    line.append(f"{verdict.direction} {verdict.p_dir:.2f}", style=direction_style)
    line.append(f" push {verdict.push:.2f}")

    if isinstance(decision, Signal):
        line.append(
            f"  ask {decision.ask:.2f}  edge {decision.edge:+.3f}", style="bold green"
        )
        line.append("  >>> SIGNAL", style="bold green")
    elif isinstance(decision, Refusal):
        line.append(f"  refused: {decision.reason}", style="dim")
    console.print(line)


def render_backtest_report(result: BacktestResult) -> None:
    from .backtest import (
        calibration_buckets,
        favourite_baseline,
        regime_groups,
        summarise,
        threshold_sweep,
    )

    console.print()
    header = Text()
    header.append("backtest  ", style="bold")
    header.append(
        f"{len(result.results)} windows over {result.days:g} days   "
        f"eval point +{result.eval_offset_s:.0f}s   "
        f"assumed half-spread {result.assume_half_spread:.3f}"
    )
    console.print(Panel(header, border_style="blue", expand=False))

    errors = result.errors
    if errors:
        console.print(
            f"[yellow]{len(errors)} windows had no model answer and are excluded[/yellow]"
        )
    if result.history_gaps:
        for gap in result.history_gaps:
            console.print(f"[yellow]history gap:[/yellow] {gap}")
    drops = {k: v for k, v in (result.prepare_drops or {}).items() if v}
    if drops:
        console.print(
            "[yellow]windows dropped from the sample:[/yellow] "
            + ", ".join(f"{count} {reason}" for reason, count in sorted(drops.items()))
        )

    interp = Table(title="does the model beat the price?", title_justify="left")
    interp.add_column("group", style="dim")
    interp.add_column("n", justify="right")
    interp.add_column("call hit rate", justify="right")
    interp.add_column("mean p", justify="right")
    interp.add_column("brier", justify="right")
    interp.add_column("signals", justify="right")
    interp.add_column("signal hit rate", justify="right")
    interp.add_column("break-even", justify="right")
    interp.add_column("ROI per $100", justify="right")
    for group in (summarise("all windows", result.results), summarise("held-out (last 20%)", result.held_out)):
        interp.add_row(
            group.name,
            f"{group.n}",
            _pct(group.hit_rate),
            _num(group.mean_p_dir, 3),
            _num(group.brier, 4),
            f"{group.signals}",
            _pct(group.signal_hit_rate),
            _pct(group.break_even_hit_rate),
            _num(group.pnl_per_100, 2),
        )
    console.print(interp)
    console.print(
        "[dim]brier 0.25 = an uninformative 0.5; break-even is the mean ask actually "
        "paid, i.e. the hit rate needed to lose nothing[/dim]"
    )

    baseline = favourite_baseline(result.results)
    console.print(
        f"[dim]baseline: buy the favourite at every window -> hit rate "
        f"{_pct(baseline.hit_rate)}, ROI per $100 {_num(baseline.pnl_per_100, 2)}[/dim]"
    )

    calib = Table(title="calibration", title_justify="left")
    calib.add_column("p_dir bucket", style="dim")
    calib.add_column("n", justify="right")
    calib.add_column("mean p", justify="right")
    calib.add_column("observed hit rate", justify="right")
    calib.add_column("gap", justify="right")
    for name, count, mean_p, hit in calibration_buckets(result.results):
        gap = None if mean_p is None or hit is None else hit - mean_p
        calib.add_row(name, f"{count}", _num(mean_p, 3), _pct(hit), _num(gap, 3))
    console.print(calib)

    passes_push = [r for r in result.results if r.push is not None and r.push >= result.quality_min]
    console.print(
        f"[dim]push gate alone (push >= {result.quality_min:.2f}) passes {len(passes_push)} of "
        f"{len([r for r in result.results if r.push is not None])} windows[/dim]"
    )

    sweep = Table(
        title="threshold sweep (reported, not mined)",
        title_justify="left",
    )
    sweep.add_column("p_min", style="dim")
    sweep.add_column("n", justify="right")
    sweep.add_column("hit rate", justify="right")
    sweep.add_column("break-even", justify="right")
    sweep.add_column("ROI per $100", justify="right")
    sweep.add_column("with push gate", justify="right")
    sweep.add_column("hit", justify="right")
    sweep.add_column("ROI", justify="right")
    ungated = threshold_sweep(result.results, push_gate=False)
    gated = threshold_sweep(
        result.results, push_gate=True, quality_min=result.quality_min
    )
    for (threshold, count, hit, break_even, pnl), (_, gcount, ghit, _, gpnl) in zip(
        ungated, gated
    ):
        sweep.add_row(
            f"{threshold:.2f}",
            f"{count}",
            _pct(hit),
            _pct(break_even),
            _num(pnl, 2),
            f"{gcount}",
            _pct(ghit),
            _num(gpnl, 2),
        )
    console.print(sweep)
    console.print(
        "[dim]the left block is in-sample and ignores the push gate; the right block is "
        "what the gate would have let through. Neither is the verdict -- read the "
        "out-of-sample table below before believing either one.[/dim]"
    )

    # The in-sample sweep above is exactly the table that produced a mirage on the first
    # full run: the whole-sample margin was positive while the held-out margin was not.
    # It is shown second and framed as the one that decides.
    held = result.held_out
    if held:
        oos = Table(
            title="out-of-sample sweep (last 20% of windows) -- this is the verdict",
            title_justify="left",
        )
        oos.add_column("p_min", style="dim")
        oos.add_column("n", justify="right")
        oos.add_column("hit rate", justify="right")
        oos.add_column("break-even", justify="right")
        oos.add_column("margin", justify="right")
        oos.add_column("ROI per $100", justify="right")
        for row in threshold_sweep(held, push_gate=False):
            threshold, count, hit, break_even, pnl = row
            margin = None if hit is None or break_even is None else hit - break_even
            style = ""
            if margin is not None:
                style = "green" if margin > 0 else "red"
            oos.add_row(
                f"{threshold:.2f}",
                f"{count}",
                _pct(hit),
                _pct(break_even),
                f"[{style}]{_num(margin, 3)}[/{style}]" if margin is not None else "n/a",
                f"[{style}]{_num(pnl, 2)}[/{style}]" if pnl is not None else "n/a",
            )
        console.print(oos)

    regimes = Table(title="per regime", title_justify="left")
    regimes.add_column("regime", style="dim")
    regimes.add_column("n", justify="right")
    regimes.add_column("hit rate", justify="right")
    regimes.add_column("signals", justify="right")
    regimes.add_column("signal hit rate", justify="right")
    regimes.add_column("ROI per $100", justify="right")
    for group in regime_groups(result.results):
        regimes.add_row(
            group.name,
            f"{group.n}",
            _pct(group.hit_rate),
            f"{group.signals}",
            _pct(group.signal_hit_rate),
            _num(group.pnl_per_100, 2),
        )
    console.print(regimes)

    if result.ablations:
        ablations = Table(
            title="block contribution on held-out windows (higher brier = worse without the block)",
            title_justify="left",
        )
        ablations.add_column("variant", style="dim")
        ablations.add_column("n", justify="right")
        ablations.add_column("brier", justify="right")
        ablations.add_column("hit rate", justify="right")
        ablations.add_column("brier delta", justify="right")
        ablations.add_column("hit delta", justify="right")
        full = summarise("with every block", result.ablation_baseline)
        ablations.add_row(
            full.name, f"{full.n}", _num(full.brier, 4), _pct(full.hit_rate), "-", "-"
        )
        for block, results in result.ablations.items():
            group = summarise(f"without {block}", results)
            brier_delta = (
                None
                if group.brier is None or full.brier is None
                else group.brier - full.brier
            )
            hit_delta = (
                None
                if group.hit_rate is None or full.hit_rate is None
                else group.hit_rate - full.hit_rate
            )
            ablations.add_row(
                group.name,
                f"{group.n}",
                _num(group.brier, 4),
                _pct(group.hit_rate),
                _num(brier_delta, 4),
                _num(hit_delta, 3),
            )
        console.print(ablations)
        console.print(
            "[dim]a block whose delta is within noise of zero has not earned its keep[/dim]"
        )

    console.print(_verdict_text(result))


def _verdict_text(result) -> Text:
    """State the finding from the held-out windows, not from the whole sample.

    This deliberately reads the market ask from the windows rather than from the
    decisions that were taken, so the verdict still says something when the gates
    blocked every window.
    """
    from .backtest import summarise, threshold_sweep

    text = Text()
    text.append("\nverdict  ", style="bold")

    held = result.held_out
    if not held:
        text.append("no held-out windows in this run.", style="yellow")
        return text

    # Judge the threshold fixed in advance.  Picking the best of several on the held-out
    # windows would just move the overfitting there.
    [(threshold, count, hit, break_even, _)] = threshold_sweep(held, thresholds=(result.p_min,))
    if hit is None or break_even is None or count < 20:
        text.append(
            "not enough held-out windows with a usable price to say anything yet.",
            style="yellow",
        )
        return text

    margin = hit - break_even
    if margin > 0.02:
        text.append(
            f"out of sample, p_min {threshold:.2f} won {hit:.1%} against "
            f"a break-even of {break_even:.1%} on {count} windows ({margin:+.1%}).",
            style="green",
        )
    else:
        text.append(
            f"no edge over the price paid: out of sample, p_min {threshold:.2f} "
            f"won {hit:.1%} against a break-even of {break_even:.1%} "
            f"on {count} windows ({margin:+.1%}).",
            style="red",
        )

    signals = summarise("held-out signals", held)
    if signals.signals == 0:
        text.append(
            " No window in the held-out period satisfied every gate, so the live loop "
            "would have stayed silent.",
            style="yellow",
        )
    text.append(
        "\ncaveats: prices are replayed mids plus an assumed spread because "
        "Polymarket does not archive order books, and the label is a Binance TWAP60 "
        "proxy for Chainlink's settlement stream. The in-sample sweep above is not "
        "evidence; it is the table that first looked profitable and did not survive "
        "the split.",
        style="dim",
    )
    return text


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _num(value: float | None, digits: int) -> str:
    return "n/a" if value is None else f"{value:+.{digits}f}"


def render_report(report: Report) -> None:

    console.print()
    header = Text()
    header.append("live record  ", style="bold")
    header.append(
        f"{len(report.settled)} evaluations, {len(report.decidable)} settled"
        + (f", {report.unresolved} awaiting settlement" if report.unresolved else "")
    )
    console.print(Panel(header, border_style="blue", expand=False))

    if not report.settled:
        console.print(
            "[dim]nothing recorded yet: run `poly run` to start collecting. Ad-hoc "
            "`poly once` runs are deliberately not journaled.[/dim]"
        )
        return

    scored = [r for r in report.decidable if r.p_up is not None]
    brier = (
        sum(
            (r.p_up - (1.0 if r.outcome == "UP" else 0.0)) ** 2
            for r in scored
        )
        / len(scored)
        if scored
        else None
    )

    summary = Table.grid(padding=(0, 2))
    summary.add_column(style="dim", justify="right")
    summary.add_column()
    summary.add_row("call hit rate", _pct(report.hit_rate))
    summary.add_row("brier", _num(brier, 4) + "  [dim](0.25 = uninformative)[/dim]")
    summary.add_row("signals", f"{len(report.signals)}")
    summary.add_row("signal hit rate", _pct(report.signal_hit_rate))
    summary.add_row("break-even hit rate", _pct(report.break_even))
    summary.add_row("margin over break-even", _num(report.breach, 4))
    summary.add_row("pnl per $100 staked", _num(report.pnl_per_100, 2))
    console.print(summary)

    regimes = {}
    for record in report.settled:
        regimes.setdefault(record.regime, []).append(record)
    if regimes:
        table = Table(title="by regime", title_justify="left")
        table.add_column("regime", style="dim")
        table.add_column("n", justify="right")
        table.add_column("hit rate", justify="right")
        table.add_column("signals", justify="right")
        for name, records in sorted(regimes.items()):
            decided = [r for r in records if r.correct is not None]
            hit = (
                sum(1 for r in decided if r.correct) / len(decided) if decided else None
            )
            table.add_row(
                name,
                f"{len(records)}",
                _pct(hit),
                f"{sum(1 for r in records if r.is_signal)}",
            )
        console.print(table)

    if report.by_reason:
        reasons = Table(title="why windows were refused", title_justify="left")
        reasons.add_column("reason", style="dim")
        reasons.add_column("n", justify="right")
        for reason, count in sorted(report.by_reason.items(), key=lambda kv: -kv[1]):
            reasons.add_row(reason, f"{count}")
        console.print(reasons)

    if report.breach is not None:
        text = Text()
        text.append("verdict  ", style="bold")
        if report.breach > 0:
            text.append(
                f"signals are clearing break-even by {report.breach:+.1%} on "
                f"{len(report.signals)} trades.",
                style="green",
            )
        else:
            text.append(
                f"signals are short of break-even by {report.breach:+.1%} on "
                f"{len(report.signals)} trades.",
                style="red",
            )
        text.append(
            "\nthe sample is small; treat this as a running measurement rather than a "
            "result.",
            style="dim",
        )
        console.print(text)
    else:
        console.print(
            "[dim]no settled signals yet, so there is no margin to report.[/dim]"
        )


def _et_label(context: WindowContext) -> str:
    start = context.window_start_utc.astimezone(ET)
    end = context.window_end_utc.astimezone(ET)
    return f"{start.strftime('%I:%M%p').lstrip('0')}-{end.strftime('%I:%M%p').lstrip('0')} ET"
