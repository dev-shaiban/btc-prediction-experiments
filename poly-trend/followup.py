"""The follow-up in the README: Jev 1.16 and Gemini Decision 2 on one corrected question.

    uv run python followup.py analyse                     score the published answers, no key needed
    uv run --with google-genai==3.12.0 python followup.py collect gemini [--limit N]
    uv run python followup.py collect jev [--limit N]     costs money

`collect` asks only for hours missing from results/followup_<model>.csv, so it can be stopped
and run again.

Rules, fixed before any result was seen:
- Both models get the same state and one three-way question.  Percentages are percentages, the
  decision time is the close of the last candle, and no calendar dates are shown.
- NEW is every bar after 2026-10-06 08:00 UTC.  OLD is the original two years.
- Jev is pinned to jev-1.16.0.
- Primary rule: trade when LONG or SHORT is the most probable answer, with the original stop,
  target, time limit, costs, volatility floor and one position at a time.
- Secondary rule: also require that probability to be at least 0.55.
- Success needs both a mean net R above zero and more confident calls earning more.
- Limit entry: a post-only order at the signal bar's close (or the next open if better), valid
  for one hour, filled only if a minute trades strictly through it.  Maker fee, no slippage.
  In the fill minute a stop counts and a target does not.

Asking Gemini about OLD was added after its NEW results, before any of its OLD answers.  Its
training cutoff is unknown, so a loss there counts against it and a profit alone would not
count for it.  It was stopped at 95%, before those answers were scored.
"""
import csv
import json
import os
import sys
import time
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from backtest_core.engine import EngineResult, _close_trade, _market_fill, _Position, _stop_fill
from backtest_core.feeds.klines import DAY_MS
from backtest_core.history import load_history, parse_end
from backtest_core.intrabar import IntrabarSource
from backtest_core.metrics import compute_metrics
from backtest_core.replay import buy_and_hold, engine_params, replay, trade_each_signal
from backtest_core.risk import INITIAL_EQUITY, fee, plan_trade
from backtest_core.strategy_rules import LONG, SHORT, Candidate
from trend.config import load_settings

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
START, SPLIT = parse_end("2024-10-06T08:00"), parse_end("2026-10-06T08:00")
END = parse_end("2026-12-30T08:00")
WARMUP = 300
GEMINI_TPM = 46_000  # the free limit is 50,000
JEV_TOKEN_CAP = 45_000_000  # about $1.90 at the October price

INSTRUCTIONS = (
    "Decide the directional bias for BTC over the next one to two days: LONG, SHORT or NEUTRAL. "
    "The decision is made at the close of the most recent 1h candle in the state. Judge only from "
    "the state. LONG is warranted when the higher-timeframe trend and recent momentum agree and "
    "positioning is not stretched against the move. SHORT is the mirror. Answer NEUTRAL when the "
    "picture is mixed, when price is mid-range with no trend, or when funding shows crowding that "
    "makes a continuation unlikely. NEUTRAL is a real answer and should be used whenever the "
    "evidence is not clear. A position has a stop at 1.5x ATR and a target at 3x ATR and is held "
    "for at most 48 hours, so it needs roughly a 38% hit rate to break even after costs."
)
CRITERIA = {
    "LONG": "Higher-timeframe trend and momentum agree to the upside.",
    "SHORT": "Higher-timeframe trend and momentum agree to the downside.",
    "NEUTRAL": "Mixed, range-bound or crowded: no clear directional edge.",
}


def load():
    # Its own cache: the original experiment's last months are saved only up to its end.
    settings = replace(load_settings(), data_cache_dir=ROOT / "data_cache" / "followup")
    settings.data_cache_dir.mkdir(parents=True, exist_ok=True)
    history = load_history(
        settings, interval="1h", bias_interval="4h", days=(END - START) // DAY_MS, end_ms=END
    )
    return settings, history


def r(value, digits):
    return None if value is None else round(value, digits)


def candle(bar, decided_ms):
    return {
        "closed_hours_ago": round((decided_ms - bar.close_time_ms) / 3_600_000),
        "o": bar.open, "h": bar.high, "l": bar.low, "c": bar.close, "v": round(bar.volume, 1),
    }


def state(history, i):
    h1, h4, f = history.bars, history.bias_bars, history.features
    end, close, atr = h1[i].close_time_ms, h1[i].close, f.atr_1h[i]
    n4 = bisect_right(h4, end, key=lambda b: b.close_time_ms)
    recent = history.funding.recent(end, 90)
    rate, last3 = recent[-1], recent[-3:]
    return {
        "instrument": "BTCUSDT perpetual futures",
        "price": {"close": close, "atr_1h": r(atr, 2), "atr_pct_of_price": r(atr / close * 100, 3)},
        "trend_context": {
            "ema21_minus_ema55_4h_pct_of_price": r(f.ema_spread_4h[i] * 100, 3),
            "bias_from_those_emas": f.bias_4h[i],
            "efficiency_ratio_20h": r(f.efficiency_1h[i], 3),
            "prior_20h_high": f.donchian_high[i],
            "prior_20h_low": f.donchian_low[i],
        },
        "recent_returns_pct": {
            f"{k}h": r((close / h1[i - k].close - 1) * 100, 3) for k in (1, 4, 12, 24, 72)
        },
        "candles_1h": [candle(b, end) for b in h1[i - 9 : i + 1]],
        "candles_4h": [candle(b, end) for b in h4[n4 - 6 : n4]],
        "funding": {
            "rate_now_bps": r(rate * 1e4, 3),
            "mean_last_3_bps": r(sum(last3) / len(last3) * 1e4, 3),
            "percentile_30d": r(sum(v <= rate for v in recent) / len(recent), 3),
            "note": "settles every 8h; a positive rate means longs pay shorts",
        },
        "data_gaps": ["open interest is not included"],
    }


FIELDS = ("bar_open_utc", "direction", "p_long", "p_short", "p_neutral", "tokens")


def stamp(ms):
    return f"{datetime.fromtimestamp(ms / 1000, UTC):%Y-%m-%dT%H:%MZ}"


def answers_path(model):
    return RESULTS / f"followup_{model}.csv"


def load_answers(model):
    """{bar open time: row}"""
    if not answers_path(model).exists():
        return {}
    with answers_path(model).open(encoding="utf-8", newline="") as file:
        return {row["bar_open_utc"]: row for row in csv.DictReader(file)}


def ask_gemini():
    from google import genai

    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options={"api_version": "v1beta", "timeout": 60_000},
    )
    question = {"direction": {"type": "choice", "instructions": INSTRUCTIONS, "criteria": CRITERIA}}

    def ask(s):
        res = client.decisions.create(
            model="gemini-decision-2", input=json.dumps(s), questions=question
        )
        return res.answers["direction"], res.usage.total_input_tokens

    return ask


def ask_jev():
    from typesafe_sdk import Choice, TypeSafeClient

    client = TypeSafeClient(api_key=os.environ["TYPESAFE_API_KEY"], timeout=30)
    question = {"direction": Choice(instructions=INSTRUCTIONS, criteria=CRITERIA)}

    def ask(s):
        res = client.system_one(state=s, questions=question, model="jev-1.16.0")
        return res.choices["direction"], res.usage.input_tokens

    return ask


def collect(model, limit):
    settings, history = load()
    secrets = [os.environ.get(k) for k in ("GEMINI_API_KEY", "TYPESAFE_API_KEY")]
    done = load_answers(model)
    split = next(i for i, b in enumerate(history.bars) if b.open_time_ms >= SPLIT)
    order = list(range(split, len(history.bars)))
    order += range(WARMUP, split)  # the new sample first, then the published two years
    todo = [i for i in order if stamp(history.bars[i].open_time_ms) not in done][:limit]
    ask = ask_gemini() if model == "gemini" else ask_jev()
    workers = 1 if model == "gemini" else 8
    spent = sum(int(row["tokens"]) for row in done.values())
    print(f"{model}: {len(done)} saved, {len(todo)} to ask", flush=True)

    def one(i):
        s = state(history, i)
        # Gemini's free daily quota can run out: wait for the reset instead of failing.
        tries = 150 if model == "gemini" else 6
        for attempt in range(tries):
            t0 = time.time()
            try:
                a, tokens = ask(s)
            except Exception as exc:
                text = f"{type(exc).__name__}: {exc}"
                for secret in filter(None, secrets):
                    text = text.replace(secret, "<key>")
                if model == "gemini":
                    fatal = getattr(exc, "code", None) in (400, 401, 402, 403, 404)
                else:
                    fatal = any(c in text for c in ("401", "402", "403", "PERMISSION"))
                if attempt == tries - 1 or fatal:
                    raise RuntimeError(text[:400]) from None
                if attempt in (3, 6):
                    print(f"{datetime.now(UTC):%H:%M} UTC waiting: {text[:300]}", flush=True)
                time.sleep(min(600 if model == "gemini" else 60, 5 * 2 ** min(attempt, 10)))
                continue
            p = {str(k).upper(): float(v) for k, v in dict(a.probabilities).items()}
            choice = str(a.choice).upper()
            if set(p) != set(CRITERIA) or choice not in p:
                raise RuntimeError(f"bad shape {choice} {p}")
            if model == "gemini":
                time.sleep(max(0.0, tokens * 60 / GEMINI_TPM - (time.time() - t0)))
            return {"bar_open_utc": stamp(history.bars[i].open_time_ms), "direction": choice,
                    **{f"p_{k.lower()}": round(v, 6) for k, v in p.items()}, "tokens": tokens}

    failed = 0
    with answers_path(model).open("a", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, FIELDS, lineterminator="\n")
        if not done:
            writer.writeheader()
        for start in range(0, len(todo), 200):  # in batches, so a dead key stops quickly
            with ThreadPoolExecutor(workers) as pool:
                for future in as_completed([pool.submit(one, i) for i in todo[start : start + 200]]):
                    try:
                        row = future.result()
                    except Exception as exc:
                        failed += 1
                        if failed <= 5:
                            print("FAILED", exc, flush=True)
                        continue
                    spent += row["tokens"]
                    writer.writerow(row)
                    out.flush()
            print(f"{model}: {min(start + 200, len(todo))}/{len(todo)}, {spent:,} tokens, "
                  f"{failed} failed", flush=True)
            if failed > 40 or (model == "jev" and spent > JEV_TOKEN_CAP):
                sys.exit("stopping: too many failures or token cap reached")
    if failed:
        sys.exit(f"{failed} failed; run again to retry them")


# --- execution ----------------------------------------------------------------


def simulate(history, settings, entries, *, limit_entry):
    """The published engine's loop with an optional limit entry.  Market mode must equal it."""
    source = IntrabarSource(settings, interval="1h", until_ms=history.end_ms)
    params, rules = engine_params(settings, history), settings.rules
    slip = params.slip
    result = EngineResult(initial_equity=INITIAL_EQUITY, total_bars=len(history.bars))
    equity, position, pending, missed = INITIAL_EQUITY, None, None, 0
    result.equity_curve.append((history.start_ms, equity))

    def close(reason, price, ms):
        nonlocal equity, position
        trade = _close_trade(position=position, exit_reason=reason, exit_price=price,
                             exit_ms=ms, params=params)
        if limit_entry:  # the engine charged the taker fee on entry
            maker = fee(position.notional, params.maker_bps)
            saved = trade.entry_fee - maker
            trade.entry_fee, trade.net_pnl = maker, trade.net_pnl + saved
            trade.r_multiple = trade.net_pnl / trade.risk_amount
        equity += trade.net_pnl
        result.trades.append(trade)
        result.equity_curve.append((ms, equity))
        position = None

    for index, bar in enumerate(history.bars):
        minutes, fill_at = None, -1
        if position is None and pending is not None:
            c, pending = pending, None
            if limit_entry:
                prior = history.bars[index - 1].close
                price = min(prior, bar.open) if c.direction == LONG else max(prior, bar.open)
                minutes = source.minutes(bar.open_time_ms) or [
                    (bar.open_time_ms, bar.open, bar.high, bar.low, bar.close)]
                fill_at = next((n for n, m in enumerate(minutes)
                                if (m[3] < price if c.direction == LONG else m[2] > price)), -1)
            else:
                price, fill_at = _market_fill(c.direction, bar.open, slip), 0
            if fill_at < 0:
                missed += 1
            else:
                plan = plan_trade(direction=c.direction, entry_price=price, atr=c.atr, rules=rules,
                                  equity=equity, risk_pct=settings.risk_pct,
                                  max_leverage=settings.max_leverage)
                entry_ms = minutes[fill_at][0] if limit_entry else bar.open_time_ms
                position = _Position(c.direction, entry_ms, plan.entry_price, plan.stop,
                                     plan.target, plan.size, plan.notional, plan.risk_amount,
                                     plan.risk_per_unit, plan.capped, c.signal_index)
        if position is not None:
            result.exposure_bars += 1
            position.bars_held += 1
            is_long = position.direction == LONG
            entered_inside = limit_entry and position.bars_held == 1
            reason = None
            if not entered_inside:
                if (bar.open <= position.stop) if is_long else (bar.open >= position.stop):
                    reason, price = "stop_gap", bar.open
                elif (bar.open >= position.target) if is_long else (bar.open <= position.target):
                    reason, price = "target_gap", bar.open
            if reason is None:
                walk = source.minutes(bar.open_time_ms) or [
                    (bar.open_time_ms, bar.open, bar.high, bar.low, bar.close)]
                for n, (_ms, open_, high, low, _c) in enumerate(walk):
                    if entered_inside and n < fill_at:
                        continue
                    first = entered_inside and n == fill_at
                    stop = low <= position.stop if is_long else high >= position.stop
                    target = (high >= position.target if is_long else low <= position.target)
                    if stop:
                        reason = "stop_ambiguous" if target else "stop"
                        price = (_market_fill(SHORT if is_long else LONG, position.stop, slip)
                                 if first else _stop_fill(position.direction, position.stop, open_, slip))
                        break
                    if target and not first:
                        reason, price = "target", position.target
                        break
            if reason is None and position.bars_held >= rules.time_stop_bars:
                reason, price = "time_stop", _market_fill(position.direction, bar.close, slip)
            if reason is not None:
                close(reason, price, bar.close_time_ms)
        if index in entries and position is None and pending is None:
            pending = entries[index]
    if position is not None:
        last = history.bars[-1]
        close("end_of_data", _market_fill(position.direction, last.close, slip), last.close_time_ms)
    result.final_equity = equity
    result.incomplete_months = source.incomplete_months
    return result, missed


def to_entries(history, settings, calls):
    """{index: direction} -> engine entries, with the published volatility floor."""
    out = {}
    for i, direction in calls.items():
        atr = history.features.atr_1h[i]
        if atr and atr / history.bars[i].close >= settings.rules.min_atr_pct:
            out[i] = Candidate(direction, i, atr, "model")
    return out


def show(name, m, extra=""):
    if not m.trades:
        print(f"  {name:34} no trades {extra}")
        return
    ci = m.expectancy_ci or (float("nan"),) * 2
    be = m.break_even_win_rate
    print(f"  {name:34} n={m.trades:4} win={m.win_rate:6.1%} need={be if be is None else round(be*100,1)}% "
          f"gross={m.avg_gross_r:+.3f}R fee={m.avg_fee_r:.3f}R net={m.expectancy_r:+.3f}R "
          f"[{ci[0]:+.2f},{ci[1]:+.2f}] total={m.net_pnl_pct:+6.1f}% dd={m.max_drawdown_pct:.1f}% {extra}")


def block_ci(values, block, draws=4000):
    """95% interval for a mean of overlapping values, resampling consecutive runs."""
    x = np.asarray(values, float)
    if len(x) < 2 * block:
        return None
    rng = np.random.default_rng(7)
    starts = rng.integers(0, len(x), (draws, int(np.ceil(len(x) / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, : len(x)] % len(x)
    return np.percentile(x[idx].mean(1), [2.5, 97.5])


def section(title, history, settings, calls, conf, low, high):
    """Every number for one model on one sample."""
    bars = history.bars
    calls = {i: d for i, d in calls.items() if low <= i < high}
    print(f"\n== {title}: {len(calls)} answers, "
          + ", ".join(f"{d} {sum(v == d for v in calls.values())}" for d in ("LONG", "SHORT", "NEUTRAL")))
    # The sample ends where the window ends, so a trade never uses bars from the next window.
    part = replace(history, bars=bars[:high]) if high < len(bars) else history
    window = dict(start_ms=bars[low].open_time_ms, end_ms=bars[high - 1].close_time_ms)
    directional = {i: d for i, d in calls.items() if d != "NEUTRAL"}
    out = {}
    for rule, floor in (("top answer", 0.0), ("top answer, p>=0.55", 0.55)):
        entries = to_entries(part, settings, {i: d for i, d in directional.items() if conf[i] >= floor})
        for mode in ("market", "limit"):
            res, missed = simulate(part, settings, entries, limit_entry=mode == "limit")
            if mode == "market":
                check = replay(part, settings, entries)
                assert [t.net_pnl for t in check.trades] == [t.net_pnl for t in res.trades]
            m = compute_metrics(rule, res, **window)
            tried = missed + len(res.trades)
            show(f"{rule} / {mode}", m,
                 f"unfilled {missed}/{tried}" if mode == "limit" else "")
            if res.incomplete_months:
                print("   incomplete minute data:", res.incomplete_months)
            out[rule, mode] = m
    scored = trade_each_signal(part, settings, to_entries(part, settings, directional))
    if len(scored) >= 50:
        ids = sorted(scored)
        net = [scored[i].r_multiple for i in ids]
        ci = block_ci(net, 48)
        print(f"  every directional call: n={len(ids)} win={np.mean([scored[i].is_win for i in ids]):.1%} "
              f"net={np.mean(net):+.3f}R" + (f" [{ci[0]:+.2f},{ci[1]:+.2f}]" if ci is not None else ""))
        ranked = sorted(ids, key=lambda i: conf[i])
        for k, chunk in enumerate(np.array_split(ranked, 5)):
            print(f"    fifth {k+1}: p {conf[chunk[0]]:.2f}-{conf[chunk[-1]]:.2f} n={len(chunk)} "
                  f"win={np.mean([scored[i].is_win for i in chunk]):.1%} "
                  f"net={np.mean([scored[i].r_multiple for i in chunk]):+.3f}R")
    return out


def analyse():
    settings, history = load()
    bars = history.bars
    split = next(i for i, b in enumerate(bars) if b.open_time_ms >= SPLIT)
    index_of = {stamp(b.open_time_ms): i for i, b in enumerate(bars)}
    calls, conf = {}, {}
    for model in ("gemini", "jev"):
        rows = {index_of[key]: row for key, row in load_answers(model).items()}
        calls[model] = {i: row["direction"] for i, row in rows.items()}
        conf[model] = {i: float(row[f"p_{row['direction'].lower()}"]) for i, row in rows.items()}
    last = max(i for i in calls["gemini"] if i < split) + 1  # where Gemini was stopped

    for name, low, high in (("TWO YEARS, SHARED HOURS", WARMUP, last), ("NEW", split, len(bars))):
        print(f"\n######## {name}: {stamp(bars[low].open_time_ms)} to {stamp(bars[high - 1].open_time_ms)}")
        same = [calls["gemini"][i] == calls["jev"][i] for i in range(low, high)]
        print(f"same answer in {np.mean(same):.1%} of {high - low} hours")
        for model in calls:
            section(model, history, settings, calls[model], conf[model], low, high)
        baselines(history, settings, low, high)

    print("\n######## ALL OF OLD, JEV ONLY")
    section("jev 1.16, corrected prompt", history, settings, calls["jev"], conf["jev"], WARMUP, split)
    with (RESULTS / "decisions.csv").open(encoding="utf-8", newline="") as file:
        rows = {index_of[row["bar_open_utc"]]: row for row in csv.DictReader(file)}
    section("original prompt and version (p is its conviction answer, rounded)", history, settings,
            {i: row["direction"] for i, row in rows.items()},
            {i: float(row["conviction"]) for i, row in rows.items()}, WARMUP, split)


def baselines(history, settings, low, high):
    bars = history.bars
    window = dict(start_ms=bars[low].open_time_ms, end_ms=bars[high - 1].close_time_ms)
    whole = replace(history, bars=bars[:high])
    held = buy_and_hold(replace(history, bars=bars[low:high]), settings)
    print(f"\n== no AI\n  buy and hold {held.net_pnl_pct:+.1f}%")
    rule = {i: c for i, c in history.candidates.items() if low <= i < high}
    show("rule only", compute_metrics("rule", replay(whole, settings, rule), **window))
    for d in (LONG, SHORT):
        always = to_entries(whole, settings, {i: d for i in range(low, high)})
        show(f"always {d}", compute_metrics("always", replay(whole, settings, always), **window))


if __name__ == "__main__":
    if sys.argv[1:2] == ["analyse"]:
        analyse()
    elif sys.argv[1:2] == ["collect"] and sys.argv[2:3] in (["gemini"], ["jev"]):
        collect(sys.argv[2], int(sys.argv[4]) if sys.argv[3:4] == ["--limit"] else None)
    else:
        sys.exit(__doc__)
