"""Historical replay with no lookahead, and the metrics that decide whether this works.

Every window is rebuilt through the *same* code path the live loop uses: a synthetic
WindowContext is assembled from historical data, then ``state.to_jev_state`` and
``decision.decide`` run untouched.  That parity is the point -- a backtest that
reimplements the decision rule measures a different strategy than the one that trades.

What is replayed and what cannot be:

* Spot candles, perp funding, open interest, and cross-venue candles are all available
  historically and are replayed for real.
* **Market prices are replayed as a mid plus an assumed spread.**  Polymarket does
  not archive order books, so the ask cannot be recovered after the fact.  Every PnL
  figure is therefore an estimate, and the tie-in point is reported next to it: at the
  window open the market sits at roughly 0.50, so the break-even hit rate is
  approximately the price paid.
* The label is built from Binance 1-second candles with the same 60-second TWAP the
  market settles on, which is a proxy for Chainlink's stream and remains the largest
  unmodelled source of error near the strike.

No lookahead: a window's state is built only from candles that had closed by the
evaluation time, and the label comes from the candles that settle the window.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from typesafe_sdk import TypeSafeClient

from . import calendar as calendar_mod
from . import polymarket
from . import regime as regime_mod
from .config import PROJECT_ROOT, Settings
from .decision import Decision, Refusal, Signal, decide
from .features import compute as compute_features
from .feeds_deriv import Derivatives
from .feeds_spot import Candle, klines
from .feeds_venue import VenueQuote, VenueSet
from .http import gather_isolated, get_json
from .jev import JevResult, JevVerdict, ask
from .labels import Label, fetch_label
from .parsing import json_list
from .polymarket import PolymarketMarket, Side
from .state import WindowContext, to_jev_state
from .stats import percentile_rank, zscore

WINDOW_MS = 300_000
CACHE_DIR = PROJECT_ROOT / "backtest_cache"


@dataclass(frozen=True)
class MarketReplay:
    """The market side of one window: its UP price at the evaluation time."""

    mid_at_eval: float | None = None
    resolution_rule: str | None = None
    token_id: str | None = None
    error: str | None = None


def _cache_path(name: str) -> Path:
    return CACHE_DIR / f"{name}.json"


def _read_cache(name: str):
    path = _cache_path(name)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _write_cache(name: str, payload) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _cache_path(name).write_text(json.dumps(payload), encoding="utf-8")


def fetch_market_replays(
    epochs: Sequence[int],
    *,
    eval_offset_s: float,
    timeout: float | None = None,
    workers: int = 8,
    use_cache: bool = True,
) -> dict[int, MarketReplay]:
    """Resolve each window's market and replay its price path, cached to disk.

    The cache matters because this stage is free but slow, and the model calls that
    follow are neither: a re-run after a code change should not re-fetch 1600 URLs.
    """
    # Keyed by evaluation offset: the price at +2s and at +150s are different
    # measurements, and sharing one file makes alternate runs evict each other.
    cache_name = f"market_prices_{int(eval_offset_s)}"
    cached = _read_cache(cache_name) if use_cache else None
    replays = {int(epoch): MarketReplay(**payload) for epoch, payload in (cached or {}).items()}

    missing = [epoch for epoch in epochs if epoch not in replays]
    if missing:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                epoch: pool.submit(_fetch_one_replay, epoch, eval_offset_s, timeout)
                for epoch in missing
            }
            for epoch, future in futures.items():
                try:
                    replays[epoch] = future.result()
                except Exception as exc:
                    replays[epoch] = MarketReplay(error=f"{type(exc).__name__}: {exc}")

    if use_cache:
        # Failed lookups are deliberately not written: caching an empty result would make
        # a transient 429 look like "this window has no market" forever.
        _write_cache(
            cache_name,
            {
                str(epoch): asdict(replay)
                for epoch, replay in replays.items()
                if replay.mid_at_eval is not None
            },
        )
    return replays


def _fetch_one_replay(epoch: int, eval_offset_s: float, timeout: float | None) -> MarketReplay:
    slug = polymarket.market_slug(epoch)
    events = get_json(f"{polymarket.GAMMA}/events", params={"slug": slug}, timeout=timeout)
    markets = (events[0].get("markets") or []) if events else []
    if not markets:
        return MarketReplay()
    raw = markets[0]
    outcomes = [str(o).strip().lower() for o in json_list(raw.get("outcomes"))]
    tokens = [str(t) for t in json_list(raw.get("clobTokenIds"))]
    up_token = dict(zip(outcomes, tokens)).get("up")
    rule = str(raw["description"]) if raw.get("description") else None
    if not up_token:
        return MarketReplay(resolution_rule=rule)
    price = polymarket.price_at(up_token, when_ts=epoch + int(eval_offset_s), timeout=timeout)
    return MarketReplay(mid_at_eval=price, resolution_rule=rule, token_id=up_token)


# --- Replayable blocks --------------------------------------------------------


@dataclass
class History:
    candles_5m: list[Candle]
    candles_1m: list[Candle]
    funding: list[tuple[int, float]]
    oi: list[tuple[int, float, float]]
    venues_5m: dict[str, list[Candle]]
    gaps: list[str] = field(default_factory=list)


def fetch_history(
    symbol: str, start_ms: int, end_ms: int, *, timeout: float | None = None
) -> History:
    """Page the historical series once for the whole range, in parallel."""
    gaps: list[str] = []

    def page_klines(interval: str, step_ms: int, limit: int = 1000) -> list[Candle]:
        out: list[Candle] = []
        cursor = start_ms
        while cursor < end_ms:
            batch = klines(
                symbol,
                interval,
                limit=limit,
                start_time_ms=cursor,
                end_time_ms=min(cursor + step_ms * limit, end_ms),
                timeout=timeout,
            )
            if not batch:
                break
            out.extend(batch)
            cursor = batch[-1].open_time_ms + step_ms
        return out

    def funding_history() -> list[tuple[int, float]]:
        rows = get_json(
            "https://fapi.binance.com/fapi/v1/fundingRate",
            params={"symbol": symbol, "startTime": start_ms, "endTime": end_ms, "limit": 1000},
            timeout=timeout,
        )
        return [(int(r["fundingTime"]), float(r["fundingRate"])) for r in rows]

    def oi_history() -> list[tuple[int, float, float]]:
        rows = get_json(
            "https://fapi.binance.com/futures/data/openInterestHist",
            params={
                "symbol": symbol,
                "period": "5m",
                "startTime": start_ms,
                "endTime": end_ms,
                "limit": 500,
            },
            timeout=timeout,
        )
        return [
            (int(r["timestamp"]), float(r["sumOpenInterest"]), float(r["sumOpenInterestValue"]))
            for r in rows
        ]

    def coinbase_5m() -> list[Candle]:
        out: list[Candle] = []
        cursor = start_ms // 1000
        end_s = end_ms // 1000
        while cursor < end_s and len(out) < 5000:
            rows = get_json(
                "https://api.exchange.coinbase.com/products/BTC-USD/candles",
                params={
                    "granularity": 300,
                    "start": datetime.fromtimestamp(cursor, tz=timezone.utc).isoformat(),
                    "end": datetime.fromtimestamp(min(cursor + 300 * 300, end_s), tz=timezone.utc).isoformat(),
                },
                timeout=timeout,
            )
            if not rows:
                break
            # Coinbase returns [ts, low, high, open, close, volume], newest first.
            for ts, low, high, open_, close, volume in rows:
                out.append(
                    Candle(
                        open_time_ms=int(ts) * 1000,
                        open=float(open_),
                        high=float(high),
                        low=float(low),
                        close=float(close),
                        volume=float(volume),
                        close_time_ms=int(ts) * 1000 + 299_999,
                        quote_volume=float(volume) * float(close),
                        n_trades=0,
                        taker_buy_base=0.0,
                        taker_buy_quote=0.0,
                    )
                )
            cursor += 300 * 300
        return sorted(out, key=lambda c: c.open_time_ms)

    def kraken_5m() -> list[Candle]:
        data = get_json(
            "https://api.kraken.com/0/public/OHLC",
            params={"pair": "XBTUSD", "interval": 5, "since": start_ms // 1000},
            timeout=timeout,
        )
        result = data.get("result") or {}
        rows = next((v for k, v in result.items() if k != "last"), [])
        out = []
        for row in rows:
            ts, open_, high, low, close, _vwap, volume, _count = row[:8]
            out.append(
                Candle(
                    open_time_ms=int(ts) * 1000,
                    open=float(open_),
                    high=float(high),
                    low=float(low),
                    close=float(close),
                    volume=float(volume),
                    close_time_ms=int(ts) * 1000 + 299_999,
                    quote_volume=float(volume) * float(close),
                    n_trades=0,
                    taker_buy_base=0.0,
                    taker_buy_quote=0.0,
                )
            )
        return out

    outcomes = gather_isolated(
        {
            "candles_5m": lambda: page_klines("5m", WINDOW_MS),
            "candles_1m": lambda: page_klines("1m", 60_000),
            "funding": funding_history,
            "oi": oi_history,
            "coinbase": coinbase_5m,
            "kraken": kraken_5m,
        }
    )
    for name, outcome in outcomes.items():
        if not outcome.ok:
            gaps.append(f"{name} history failed: {outcome.error}")

    return History(
        candles_5m=outcomes["candles_5m"].value or [],
        candles_1m=outcomes["candles_1m"].value or [],
        funding=outcomes["funding"].value or [],
        oi=outcomes["oi"].value or [],
        venues_5m={
            "coinbase": outcomes["coinbase"].value or [],
            "kraken": outcomes["kraken"].value or [],
        },
        gaps=gaps,
    )


def _derivatives_at(history: History, when_ms: int) -> Derivatives | None:
    rates = [rate for ts, rate in history.funding if ts <= when_ms]
    funding_rate = rates[-1] if rates else None
    known = [row for row in history.oi if row[0] <= when_ms]
    if not known and funding_rate is None:
        return None
    oi_btc = known[-1][1] if known else None
    oi_usd = known[-1][2] if known else None
    oi_chg = None
    if len(known) >= 2 and known[-2][1]:
        oi_chg = (known[-1][1] / known[-2][1] - 1.0) * 100.0
    oi_z = None
    if len(known) >= 6:
        oi_z = zscore(known[-1][1], [row[1] for row in known[:-1]])
    return Derivatives(
        mark_price=None,
        index_price=None,
        basis_bps=None,
        funding_rate=funding_rate,
        funding_pctile=percentile_rank(funding_rate, rates) if rates else None,
        funding_samples=len(rates),
        next_funding_ms=None,
        oi_btc=oi_btc,
        oi_usd=oi_usd,
        oi_chg_pct_5m=oi_chg,
        oi_z20=oi_z,
    )


def _venues_at(
    history: History, when_ms: int, binance_close: float
) -> VenueSet | None:
    """Cross-venue spot from the last 5-minute candle that closed before `when_ms`.

    Matching on *close* time is the no-lookahead boundary: the candle that opens at the
    window start closes at the window end, so its close is the answer being predicted.
    """
    quotes: dict[str, VenueQuote] = {}
    bucket = (when_ms // WINDOW_MS) * WINDOW_MS
    quotes["binance"] = VenueQuote(
        venue="binance",
        last=binance_close,
        bid=None,
        ask=None,
        fetch_start_ms=bucket,
        fetch_end_ms=bucket,
    )
    for name, candles in history.venues_5m.items():
        match = next((c for c in reversed(candles) if c.close_time_ms < when_ms), None)
        if match is None:
            continue
        quotes[name] = VenueQuote(
            venue=name,
            last=match.close,
            bid=None,
            ask=None,
            fetch_start_ms=match.close_time_ms,
            fetch_end_ms=match.close_time_ms,
        )
    if len(quotes) < 2:
        return None
    values = [q.last for q in quotes.values()]
    dispersion = (max(values) / min(values) - 1.0) * 1e4 if min(values) else None
    return VenueSet(
        quotes=quotes,
        fetched_at_ms=bucket,
        skew_ms=0,
        dispersion_bps=dispersion,
    )


# --- Window preparation -------------------------------------------------------


@dataclass(frozen=True)
class PreparedWindow:
    epoch: int
    start_ms: int
    end_ms: int
    context: WindowContext
    label: Label
    slug: str


def prepare_windows(
    *,
    history: History,
    replays: dict[int, MarketReplay],
    labels: dict[int, Label],
    settings: Settings,
    start_ms: int,
    end_ms: int,
    eval_offset_s: float,
    assume_half_spread: float,
    assume_depth_usd: float,
    epochs: Sequence[int] | None = None,
    drop_blocks: frozenset[str] = frozenset(),
    limit: int | None = None,
) -> tuple[list[PreparedWindow], dict[str, int]]:
    """Rebuild each window's live decision context from history alone.

    `epochs` pins the sample.  Iterating whatever happens to be labelled instead would
    silently analyse a different set of windows than the one the replays were fetched
    for -- which is exactly the bug that produced an empty market block on the first
    attempt at the +150s evaluation point.

    Returns the windows and a count of what was dropped and why, so the report can say
    what the sample lost.
    """
    candles_5m = history.candles_5m
    candles_1m = history.candles_1m
    events, events_seeded = calendar_mod.load_events(settings.events_path)

    windows: list[PreparedWindow] = []
    # Window epochs are keyed in seconds by the replay and label maps, so the loop
    # counts in seconds even though the candle comparisons are in milliseconds.
    window_s = WINDOW_MS // 1000
    if epochs is None:
        epochs = range(
            (start_ms // WINDOW_MS) * window_s,
            ((end_ms // WINDOW_MS) * window_s) + window_s,
            window_s,
        )
    drops = {"no_label": 0, "no_market": 0, "short_history": 0}

    for epoch in epochs:
        if limit is not None and len(windows) >= limit:
            break
        epoch_ms = epoch * 1000
        label = labels.get(epoch)
        if label is None or not label.known:
            drops["no_label"] += 1
            continue

        # Strictly closed by the evaluation time: this is the no-lookahead boundary.  At a
        # recheck that includes the minutes already printed inside the window.
        eval_ms = epoch_ms + int(eval_offset_s * 1000)
        past_5m = [c for c in candles_5m if c.close_time_ms < eval_ms]
        past_1m = [c for c in candles_1m if c.close_time_ms < eval_ms]
        if len(past_5m) < 25 or len(past_1m) < 61:
            drops["short_history"] += 1
            continue
        replay = replays.get(epoch)
        if replay is None or replay.mid_at_eval is None:
            drops["no_market"] += 1
            continue

        context = _build_context(
            epoch=epoch,
            eval_offset_s=eval_offset_s,
            past_5m=past_5m,
            past_1m=past_1m,
            replay=replay,
            derivatives=_derivatives_at(history, eval_ms),
            venues=_venues_at(history, eval_ms, past_5m[-1].close),
            settings=settings,
            events=events,
            events_seeded=events_seeded,
            assume_half_spread=assume_half_spread,
            assume_depth_usd=assume_depth_usd,
            resolution_rule=replay.resolution_rule,
            drop_blocks=drop_blocks,
            gaps_in=list(history.gaps),
        )
        windows.append(
            PreparedWindow(
                epoch=epoch,
                start_ms=epoch_ms,
                end_ms=epoch_ms + WINDOW_MS,
                context=context,
                label=label,
                slug=polymarket.market_slug(epoch),
            )
        )

    return windows, drops


def fetch_labels(
    epochs: Sequence[int],
    symbol: str,
    *,
    timeout: float | None = None,
    workers: int = 8,
    use_cache: bool = True,
) -> dict[int, Label]:
    """One request per window: the 1-second candles its TWAP60 label needs."""
    cached = _read_cache("labels") if use_cache else None
    labels: dict[int, Label] = {}
    if cached:
        for epoch_text, payload in cached.items():
            if payload.get("known"):
                labels[int(epoch_text)] = Label(
                    outcome=payload["outcome"],
                    twap_start=payload["twap_start"],
                    twap_end=payload["twap_end"],
                    distance_bps=payload["distance_bps"],
                    source="binance_1s",
                )

    missing = [epoch for epoch in epochs if epoch not in labels]
    if missing:

        def one(epoch: int) -> Label:
            start_ms = epoch * 1000
            return fetch_label(symbol, start_ms, start_ms + WINDOW_MS, timeout=timeout)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for epoch, label in zip(missing, pool.map(one, missing)):
                labels[epoch] = label

    if use_cache:
        _write_cache(
            "labels",
            {
                str(epoch): {"known": label.known, **asdict(label)}
                for epoch, label in labels.items()
            },
        )
    return labels


# --- Running and scoring ------------------------------------------------------


@dataclass
class WindowResult:
    epoch: int
    start_ms: int
    regime: str
    regime_flags: tuple[str, ...]
    latched: bool
    initial_spike: bool
    p_up: float | None
    p_dir: float | None
    direction: str | None
    push: float | None
    quality: float | None
    mid: float | None
    up_ask: float | None
    down_ask: float | None
    ask: float | None
    edge: float | None
    outcome: str
    label_distance_bps: float | None
    decision: str
    reason: str | None
    staked_per_100: float
    pnl_per_100: float
    jev_error: str | None = None
    input_tokens: int | None = None
    latency_ms: int | None = None

    @property
    def correct(self) -> bool | None:
        if self.direction is None:
            return None
        return self.direction == self.outcome

    @property
    def is_signal(self) -> bool:
        return self.decision == "signal"

    def entry_ask(self, direction: str) -> float | None:
        """The ask you would pay for `direction` at this evaluation point.

        Recorded for every window rather than only for the ones that passed the gates,
        so the threshold sweep can ask what a different rule would have produced.
        """
        return self.up_ask if direction == "UP" else self.down_ask


def run_backtest(
    settings: Settings,
    *,
    days: float = 3.0,
    eval_offset_s: float = 2.0,
    limit: int | None = None,
    assume_half_spread: float = 0.005,
    assume_depth_usd: float = 1000.0,
    ablations: bool = True,
    ablation_windows: int | None = None,
    workers: int = 4,
    use_cache: bool = True,
    progress=None,
) -> BacktestResult:
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    end_ms = (now_ms // WINDOW_MS) * WINDOW_MS - WINDOW_MS  # last fully closed window
    start_ms = end_ms - int(days * 86_400_000)
    start_ms = (start_ms // WINDOW_MS) * WINDOW_MS

    if progress:
        progress(f"fetching spot, funding, open interest and venue history for {days:g} days")
    history = fetch_history(settings.symbol, start_ms, end_ms, timeout=settings.http_timeout_s)

    epochs = list(range(start_ms // 1000, end_ms // 1000 + 1, WINDOW_MS // 1000))
    if limit is not None:
        epochs = epochs[-limit:]

    if progress:
        progress(f"replaying {len(epochs)} polymarket windows from price history")
    replays = fetch_market_replays(
        epochs, eval_offset_s=eval_offset_s, timeout=settings.http_timeout_s, use_cache=use_cache
    )

    failed = [r.error for r in replays.values() if r.error]
    if failed and progress:
        progress(f"{len(failed)} polymarket price lookups failed, first: {failed[0]}")

    if progress:
        progress(f"computing {len(epochs)} settlement labels from 1s candles")
    labels = fetch_labels(
        epochs, settings.symbol, timeout=settings.http_timeout_s, use_cache=use_cache
    )

    windows, prepare_drops = prepare_windows(
        history=history,
        replays=replays,
        labels=labels,
        settings=settings,
        start_ms=start_ms,
        end_ms=end_ms,
        epochs=epochs,
        eval_offset_s=eval_offset_s,
        assume_half_spread=assume_half_spread,
        assume_depth_usd=assume_depth_usd,
        limit=limit,
    )
    if not windows:
        raise RuntimeError(f"no windows could be prepared; dropped: {prepare_drops}")

    if progress:
        progress(f"asking Jev about {len(windows)} windows ({workers} at a time)")
    base_results = _evaluate(windows, settings, workers=workers, progress=progress)

    held_out_from = windows[int(len(windows) * 0.8)].start_ms
    result = BacktestResult(
        windows=windows,
        results=base_results,
        days=days,
        eval_offset_s=eval_offset_s,
        assume_half_spread=assume_half_spread,
        p_min=settings.p_min,
        quality_min=settings.quality_min,
        history_gaps=tuple(history.gaps),
        prepare_drops=prepare_drops,
        ablations={},
    )

    if ablations:
        size = ablation_windows or max(40, len(windows) // 8)
        held = [w for w in windows if w.start_ms >= held_out_from][-size:]
        for block in ("derivatives", "venues", "regime"):
            if progress:
                progress(f"ablating the {block} block on {len(held)} held-out windows")
            ablated, _ = prepare_windows(
                history=history,
                replays=replays,
                labels=labels,
                settings=settings,
                start_ms=held[0].start_ms if held else start_ms,
                end_ms=held[-1].end_ms if held else end_ms,
                epochs=[w.epoch for w in held],
                eval_offset_s=eval_offset_s,
                assume_half_spread=assume_half_spread,
                assume_depth_usd=assume_depth_usd,
                drop_blocks=frozenset({block}),
            )
            result.ablations[block] = _evaluate(
                ablated, settings, workers=workers, progress=None
            )
        # Reuse the held-out slice of the main pass instead of paying for it again.
        held_starts = {w.start_ms for w in held}
        result.ablation_baseline = [
            r for r in base_results if r.start_ms in held_starts
        ]

    result.held_out = [r for r in base_results if r.start_ms >= held_out_from]
    return result


def _evaluate(
    windows: Iterable[PreparedWindow],
    settings: Settings,
    *,
    workers: int,
    progress=None,
) -> list[WindowResult]:
    windows = list(windows)
    if not windows:
        return []
    client = TypeSafeClient()

    def one(window: PreparedWindow) -> WindowResult:
        state = to_jev_state(window.context, settings)
        result = ask(state, settings=settings, client=client)
        return _score(window, result, settings)

    if workers <= 1:
        results = [one(window) for window in windows]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(one, windows))
    return results


def _score(window: PreparedWindow, result: JevResult, settings: Settings) -> WindowResult:
    context = window.context
    market = context.market
    verdict: JevVerdict | None = result.verdict
    decision: Decision | None = (
        decide(context=context, verdict=verdict, settings=settings) if verdict else None
    )

    p_up = verdict.probabilities.get("UP") if verdict else None
    ask = None
    mid = market.up.mid if market else None
    up_ask = market.up.ask if market else None
    down_ask = market.down.ask if market else None
    edge = None
    if isinstance(decision, Signal):
        ask = decision.ask
        edge = decision.edge
        staked = 100.0
        pnl = staked * (1.0 / decision.ask - 1.0) if decision.direction == window.label.outcome else -staked
    else:
        staked = 0.0
        pnl = 0.0

    return WindowResult(
        epoch=window.epoch,
        start_ms=window.start_ms,
        regime=context.regime.label,
        regime_flags=tuple(context.regime.flags),
        latched=context.regime.latched,
        initial_spike=context.regime.initial_spike,
        p_up=p_up,
        p_dir=verdict.p_dir if verdict else None,
        direction=verdict.direction if verdict else None,
        push=verdict.push if verdict else None,
        quality=verdict.quality if verdict else None,
        mid=mid,
        up_ask=up_ask,
        down_ask=down_ask,
        ask=ask,
        edge=edge,
        outcome=window.label.outcome or "UNKNOWN",
        label_distance_bps=window.label.distance_bps,
        decision="signal" if isinstance(decision, Signal) else ("error" if decision is None else "refusal"),
        reason=decision.reason if isinstance(decision, Refusal) else None,
        staked_per_100=staked,
        pnl_per_100=pnl,
        jev_error=result.error,
        input_tokens=result.input_tokens,
        latency_ms=result.latency_ms,
    )


# --- Metrics ------------------------------------------------------------------


def brier(results: Sequence[WindowResult]) -> float | None:
    """Brier score for P(UP) against the realized outcome; 0.25 is an uninformative 0.5."""
    scored = [
        (r.p_up, 1.0 if r.outcome == "UP" else 0.0)
        for r in results
        if r.p_up is not None and r.outcome in {"UP", "DOWN"}
    ]
    if not scored:
        return None
    return sum((p - outcome) ** 2 for p, outcome in scored) / len(scored)


@dataclass
class Group:
    name: str
    n: int
    hit_rate: float | None
    brier: float | None
    mean_p_dir: float | None
    signals: int
    signal_hit_rate: float | None
    break_even_hit_rate: float | None
    pnl_per_100: float | None


def summarise(name: str, results: Sequence[WindowResult]) -> Group:
    results = list(results)
    decided = [r for r in results if r.correct is not None]
    signals = [r for r in decided if r.is_signal]
    hits = [r for r in decided if r.correct]
    signal_hits = [r for r in signals if r.correct]
    asks = [r.ask for r in signals if r.ask]
    pnls = [r.pnl_per_100 for r in signals]
    return Group(
        name=name,
        n=len(results),
        hit_rate=len(hits) / len(decided) if decided else None,
        brier=brier(results),
        mean_p_dir=(
            sum(r.p_dir for r in decided if r.p_dir is not None) / len(decided)
            if decided
            else None
        ),
        signals=len(signals),
        signal_hit_rate=len(signal_hits) / len(signals) if signals else None,
        break_even_hit_rate=sum(asks) / len(asks) if asks else None,
        pnl_per_100=sum(pnls) / len(pnls) if pnls else None,
    )


def calibration_buckets(
    results: Sequence[WindowResult],
    edges: Sequence[float] = (0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9, 1.01),
) -> list[tuple[str, int, float | None, float | None]]:
    out = []
    for low, high in zip(edges, edges[1:]):
        group = [
            r
            for r in results
            if r.p_dir is not None and low <= r.p_dir < high and r.correct is not None
        ]
        if not group:
            out.append((f"{low:.2f}-{high:.2f}", 0, None, None))
            continue
        hit = sum(1 for r in group if r.correct) / len(group)
        mean_p = sum(r.p_dir for r in group if r.p_dir is not None) / len(group)
        out.append((f"{low:.2f}-{high:.2f}", len(group), mean_p, hit))
    return out


def threshold_sweep(
    results: Sequence[WindowResult],
    *,
    thresholds: Sequence[float] = (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85),
    push_gate: bool = False,
    quality_min: float = 0.0,
) -> list[tuple[float, int, float | None, float | None, float | None]]:
    """What each probability threshold would have produced, gate or no gate.

    Reported, never mined: the shipped threshold is pre-registered and this table
    exists so the choice can be seen rather than optimized.  It deliberately reads the
    market ask from the window rather than from the decision, so it still says
    something when the gates block every window -- which is exactly when a reader most
    needs to know whether the probabilities would have carried any edge.
    """
    out = []
    for threshold in thresholds:
        group = []
        for r in results:
            if r.p_dir is None or r.correct is None:
                continue
            if push_gate and (r.push is None or r.push < quality_min):
                continue
            direction = r.direction or ("UP" if (r.p_up or 0) >= 0.5 else "DOWN")
            if r.p_dir < threshold:
                continue
            price = r.entry_ask(direction)
            if price is None:
                continue
            group.append((r, direction, price))

        if not group:
            out.append((threshold, 0, None, None, None))
            continue
        hits = sum(1 for r, direction, _ in group if r.outcome == direction)
        asks = [price for _, _, price in group]
        pnls = [
            100.0 * (1.0 / price - 1.0) if r.outcome == direction else -100.0
            for r, direction, price in group
        ]
        out.append(
            (
                threshold,
                len(group),
                hits / len(group),
                sum(asks) / len(asks),
                sum(pnls) / len(pnls),
            )
        )
    return out


def favourite_baseline(results: Sequence[WindowResult]) -> Group:
    """Buy whichever side the market favours, at its price.  The bar to beat.

    Pricing matters here: a DOWN favourite costs roughly `1 - up_mid`, so charging it the
    up mid makes the baseline look like free money and sets an impossible bar.  The
    favourite's own ask is used instead.
    """
    picks = []
    for r in results:
        if r.mid is None or r.outcome not in {"UP", "DOWN"}:
            continue
        favourite = "UP" if r.mid >= 0.5 else "DOWN"
        price = r.entry_ask(favourite)
        if price is None:
            continue
        correct = favourite == r.outcome
        picks.append(
            WindowResult(
                **{
                    **asdict(r),
                    "direction": favourite,
                    "ask": price,
                    "decision": "signal",
                    "pnl_per_100": 100.0 * (1.0 / price - 1.0) if correct else -100.0,
                }
            )
        )
    return summarise("always buy the favourite", picks)


@dataclass
class BacktestResult:
    windows: list[PreparedWindow]
    results: list[WindowResult]
    days: float
    eval_offset_s: float
    assume_half_spread: float
    p_min: float
    quality_min: float
    history_gaps: tuple[str, ...]
    prepare_drops: dict[str, int] = field(default_factory=dict)
    ablations: dict[str, list[WindowResult]] = field(default_factory=dict)
    ablation_baseline: list[WindowResult] = field(default_factory=list)
    held_out: list[WindowResult] = field(default_factory=list)

    @property
    def errors(self) -> list[WindowResult]:
        return [r for r in self.results if r.decision == "error"]


def regime_groups(results: Sequence[WindowResult]) -> list[Group]:
    """Per-regime breakdown, keeping the initial spike separate from its cooldown.

    The two are worth separating because "skip the spike, trade the cooldown" and the
    reverse are both plausible policies, and only the data can say which holds.
    """
    groups: list[Group] = []
    normal = [r for r in results if not r.regime_flags]
    groups.append(summarise("NORMAL", normal))
    for name, predicate in (
        ("VOL_SPIKE (initial)", lambda r: r.initial_spike),
        ("VOL_SPIKE (cooldown)", lambda r: r.latched and not r.initial_spike),
        ("SESSION_BOUNDARY", lambda r: "SESSION_BOUNDARY" in r.regime_flags),
        ("EVENT", lambda r: "EVENT" in r.regime_flags),
    ):
        group = [r for r in results if predicate(r)]
        if group:
            groups.append(summarise(name, group))
    return groups



def _build_context(
    *,
    epoch: int,
    eval_offset_s: float,
    past_5m: list[Candle],
    past_1m: list[Candle],
    replay: MarketReplay,
    derivatives: Derivatives | None,
    venues: VenueSet | None,
    settings: Settings,
    events,
    events_seeded: bool,
    assume_half_spread: float,
    assume_depth_usd: float,
    resolution_rule: str | None,
    drop_blocks: frozenset[str],
    gaps_in: list[str],
) -> WindowContext:
    start = datetime.fromtimestamp(epoch, tz=timezone.utc)
    end = datetime.fromtimestamp(epoch + WINDOW_MS // 1000, tz=timezone.utc)
    now = datetime.fromtimestamp((epoch * 1000 + eval_offset_s * 1000) / 1000, tz=timezone.utc)

    calendar_status = calendar_mod.status(
        now,
        events=events,
        events_seeded=events_seeded,
        next_funding_ms=None,
        lead_min=settings.session_lead_min,
        linger_min=settings.session_linger_min,
        window_minutes=5.0,
    )
    regime = regime_mod.classify(
        candles_5m=past_5m,
        calendar_status=calendar_status,
        settings=settings,
    )
    if "regime" in drop_blocks:
        # Neutralise the regime the model sees.  This also removes any regime policy from
        # the decision, so compare ablations on Brier score rather than on signals.
        regime = regime_mod.Regime(
            label="NORMAL",
            flags=(),
            latched=False,
            initial_spike=False,
            windows_since_shock=None,
            last_closed=regime.last_closed,
            detail={},
        )

    window_open_price = past_5m[-1].close
    # At the open nothing inside the window has happened yet, so the distance from the
    # strike is zero by construction; at a recheck the first minutes have printed.  The
    # replay has no 1-second path, so the last closed minute stands in for the live TWAP60.
    inside = [c for c in past_1m if c.open_time_ms >= epoch * 1000]
    last_price = inside[-1].close if inside else window_open_price
    twap_now = last_price

    features = compute_features(
        candles_1m=past_1m,
        candles_5m=past_5m,
        window_open_price=window_open_price,
        last_price=twap_now,
    )

    gaps = list(gaps_in)
    if replay.mid_at_eval is None:
        gaps.append("no polymarket price history for this window")
    if not events_seeded:
        gaps.append("events.yaml has no events seeded; EVENT regime is inert")

    market: PolymarketMarket | None = None
    if replay.mid_at_eval is not None:
        up_mid = replay.mid_at_eval
        down_mid = max(0.0, min(1.0, 1.0 - up_mid))
        market = PolymarketMarket(
            slug=polymarket.market_slug(epoch),
            question=f"Bitcoin Up or Down - window {epoch}",
            resolution_rule=resolution_rule,
            start_utc=start,
            end_utc=end,
            accepting_orders=True,
            up_token_id=replay.token_id,
            down_token_id=None,
            up=Side(
                bid=max(0.0, up_mid - assume_half_spread),
                ask=min(1.0, up_mid + assume_half_spread),
                mid=up_mid,
                depth_usd=assume_depth_usd,
            ),
            down=Side(
                bid=max(0.0, down_mid - assume_half_spread),
                ask=min(1.0, down_mid + assume_half_spread),
                mid=down_mid,
                depth_usd=assume_depth_usd,
            ),
            book_ts_ms=int(now.timestamp() * 1000),
            as_of_ms=int(now.timestamp() * 1000),
            source="replay",
            notes=("spread and depth are assumptions, not archived values",),
        )

    return WindowContext(
        symbol=settings.symbol,
        now_utc=now,
        now_ms=int(now.timestamp() * 1000),
        server_offset_ms=0.0,
        window_start_utc=start,
        window_end_utc=end,
        window_start_ms=epoch * 1000,
        seconds_elapsed=eval_offset_s,
        eval_mode="open" if eval_offset_s < settings.deadzone_min_elapsed_s else "recheck",
        candles_5m=past_5m,
        candles_1m=past_1m,
        partial_5m=None,
        last_price=last_price,
        twap_start=window_open_price,
        twap_now=twap_now,
        features=features,
        derivatives=None if "derivatives" in drop_blocks else derivatives,
        venues=None if "venues" in drop_blocks else venues,
        calendar_status=calendar_status,
        regime=regime,
        market=market,
        data_gaps=tuple(gaps),
        timings_ms={},
        total_ms=0,
    )
