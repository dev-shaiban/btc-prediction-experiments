"""Window context assembly.

Everything is fetched concurrently and every failure becomes a recorded gap, so a
dead feed raises the guard level instead of stopping an evaluation.  Nothing here
can see the future: candles are strictly closed, and the window's own price action
is limited to what has already happened.

The strike proxy is a TWAP60 built from 1-second candles over the same 60-second
construction the resolution rule uses, rather than a single candle close.  For a
5-minute window the settlement compares two 60-second averages, so near the strike
the outcome is genuinely smoothed noise -- that is what the dead-zone guard exists
to detect, and why it only applies once the window has actually started moving.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone

from . import calendar as calendar_mod
from . import feeds_spot, polymarket
from . import regime as regime_mod
from .clock import Clock
from .config import Settings
from .features import Features
from .features import compute as compute_features
from .feeds_deriv import Derivatives, fetch_derivatives
from .feeds_spot import Candle
from .feeds_venue import VenueSet, fetch_venues
from .http import gather_isolated
from .polymarket import PolymarketMarket
from .regime import Regime

TWAP_SECONDS = 60
# Enough 1s candles to cover the start TWAP, a full 5-minute window, and slack.
SECONDS_CANDLES = 380
RESOLUTION_RULE_CHARS = 700


class StateError(RuntimeError):
    """The window cannot be evaluated at all (no usable price)."""


@dataclass(frozen=True)
class WindowContext:
    symbol: str
    now_utc: datetime
    now_ms: int
    server_offset_ms: float
    window_start_utc: datetime
    window_end_utc: datetime
    window_start_ms: int
    seconds_elapsed: float
    eval_mode: str
    candles_5m: list[Candle]
    candles_1m: list[Candle]
    partial_5m: Candle | None
    last_price: float | None
    twap_start: float | None
    twap_now: float | None
    features: Features
    derivatives: Derivatives | None
    venues: VenueSet | None
    calendar_status: calendar_mod.CalendarStatus
    regime: Regime
    market: PolymarketMarket | None
    data_gaps: tuple[str, ...]
    timings_ms: dict[str, int]
    total_ms: int


def _timed(timings: dict[str, int], name: str, fn):
    def run():
        started = time.perf_counter()
        try:
            return fn()
        finally:
            timings[name] = int((time.perf_counter() - started) * 1000)

    return run


def _twap(candles: list[Candle], start_ms: int, end_ms: int) -> float | None:
    closes = [c.close for c in candles if start_ms <= c.open_time_ms < end_ms]
    if not closes:
        return None
    return sum(closes) / len(closes)


def load_context(
    settings: Settings,
    *,
    now_utc: datetime | None = None,
    clock: Clock | None = None,
) -> WindowContext:
    """Assemble the full context for the window containing `now_utc`."""
    started = time.perf_counter()
    timings: dict[str, int] = {}
    now = now_utc or datetime.now(timezone.utc)

    clock = clock or Clock(timeout=settings.http_timeout_s)
    offset = clock.offset_ms()
    offset_gap = clock.last_error if clock.last_error else None
    now_ms = int(now.timestamp() * 1000) + int(offset)
    server_now = datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc)

    epoch = polymarket.window_start_epoch(server_now)
    window_start, window_end = polymarket.window_bounds(epoch)
    window_start_ms = epoch * 1000
    seconds_elapsed = max(0.0, (now_ms - window_start_ms) / 1000)
    eval_mode = (
        "open" if seconds_elapsed < settings.deadzone_min_elapsed_s else "recheck"
    )
    slug = polymarket.market_slug(epoch)

    events, events_seeded = calendar_mod.load_events(settings.events_path)

    symbol = settings.symbol
    outcomes = gather_isolated(
        {
            "candles_5m": _timed(
                timings,
                "candles_5m",
                lambda: feeds_spot.klines(symbol, "5m", limit=121, timeout=settings.http_timeout_s),
            ),
            "candles_1m": _timed(
                timings,
                "candles_1m",
                lambda: feeds_spot.klines(symbol, "1m", limit=121, timeout=settings.http_timeout_s),
            ),
            "candles_1s": _timed(
                timings,
                "candles_1s",
                lambda: feeds_spot.klines(
                    symbol, "1s", limit=SECONDS_CANDLES, timeout=settings.http_timeout_s
                ),
            ),
            "derivatives": _timed(
                timings,
                "derivatives",
                lambda: fetch_derivatives(symbol, timeout=settings.http_timeout_s),
            ),
            "venues": _timed(
                timings,
                "venues",
                lambda: fetch_venues(symbol, timeout=settings.http_timeout_s),
            ),
            "market": _timed(
                timings,
                "market",
                lambda: polymarket.fetch_market(slug, timeout=settings.http_timeout_s),
            ),
        }
    )

    gaps: list[str] = []
    if offset_gap:
        gaps.append(offset_gap)
    for name, outcome in outcomes.items():
        if not outcome.ok:
            gaps.append(f"feed {name} failed: {outcome.error}")

    raw_5m: list[Candle] = outcomes["candles_5m"].value or []
    raw_1m: list[Candle] = outcomes["candles_1m"].value or []
    raw_1s: list[Candle] = outcomes["candles_1s"].value or []

    closed_5m = [c for c in raw_5m if c.close_time_ms < now_ms]
    closed_1m = [c for c in raw_1m if c.close_time_ms < now_ms]
    closed_1s = [c for c in raw_1s if c.close_time_ms < now_ms]
    partial_5m = raw_5m[-1] if raw_5m and raw_5m[-1].close_time_ms >= now_ms else None

    if not closed_5m:
        raise StateError(
            "no closed 5m candles available"
            + (f" ({'; '.join(gaps)})" if gaps else "")
        )

    twap_start = _twap(closed_1s, window_start_ms - TWAP_SECONDS * 1000, window_start_ms)
    twap_now = _twap(closed_1s, now_ms - TWAP_SECONDS * 1000, now_ms)
    window_open_price = twap_start if twap_start is not None else closed_5m[-1].close
    if twap_start is None:
        gaps.append("no 1s candles before window start; strike proxy is the last 5m close")

    last_price = (
        closed_1s[-1].close
        if closed_1s
        else closed_1m[-1].close
        if closed_1m
        else closed_5m[-1].close
    )
    twap_reference = twap_now if twap_now is not None else last_price
    if twap_now is None:
        gaps.append("no live 1s candles; distance from open uses the last trade")

    derivatives: Derivatives | None = outcomes["derivatives"].value
    venues: VenueSet | None = outcomes["venues"].value
    market: PolymarketMarket | None = outcomes["market"].value

    if venues is not None and venues.skew_ms > settings.max_venue_skew_ms:
        gaps.append(
            f"venue reads span {venues.skew_ms}ms > {settings.max_venue_skew_ms}ms; "
            "cross-venue basis unreliable"
        )
    if market is None:
        gaps.append("no polymarket prices for this window; edge cannot be computed")
    else:
        if market.up.ask is None or market.down.ask is None:
            gaps.append("polymarket book has no offers on one or both sides")
        if market.source != "book":
            gaps.append(
                f"polymarket prices from '{market.source}'; not what you would pay"
            )
        if market.book_age_s is not None and market.book_age_s > settings.floor_freshness_s:
            gaps.append(f"polymarket book is {market.book_age_s:.0f}s old")
        if market.accepting_orders is False:
            gaps.append("polymarket market not accepting orders")
    if not events_seeded:
        gaps.append("events.yaml has no events seeded; EVENT regime is inert")

    calendar_status = calendar_mod.status(
        server_now,
        events=events,
        events_seeded=events_seeded,
        next_funding_ms=derivatives.next_funding_ms if derivatives else None,
        lead_min=settings.session_lead_min,
        linger_min=settings.session_linger_min,
        window_minutes=5.0,
    )

    reg = regime_mod.classify(
        candles_5m=closed_5m, calendar_status=calendar_status, settings=settings
    )

    features = compute_features(
        candles_1m=closed_1m,
        candles_5m=closed_5m,
        window_open_price=window_open_price,
        last_price=twap_reference,
    )

    return WindowContext(
        symbol=symbol,
        now_utc=server_now,
        now_ms=now_ms,
        server_offset_ms=offset,
        window_start_utc=window_start,
        window_end_utc=window_end,
        window_start_ms=window_start_ms,
        seconds_elapsed=seconds_elapsed,
        eval_mode=eval_mode,
        candles_5m=closed_5m,
        candles_1m=closed_1m,
        partial_5m=partial_5m,
        last_price=last_price,
        twap_start=twap_start,
        twap_now=twap_now,
        features=features,
        derivatives=derivatives,
        venues=venues,
        calendar_status=calendar_status,
        regime=reg,
        market=market,
        data_gaps=tuple(gaps),
        timings_ms=timings,
        total_ms=int((time.perf_counter() - started) * 1000),
    )


def to_jev_state(context: WindowContext, settings: Settings) -> dict:
    """Build the state document handed to the model.

    Deterministic and code-computed throughout: the model is asked to judge, not to
    calculate.  `data_gaps` is deliberately part of the state so the model can see
    what it is *not* being shown instead of reasoning as though the picture were
    complete.
    """
    market = context.market
    venues = context.venues
    deriv = context.derivatives
    reg = context.regime
    cal = context.calendar_status
    price = context.last_price

    state: dict = {
        "market": {
            "symbol": context.symbol,
            "window_start_utc": context.window_start_utc.strftime("%Y-%m-%d %H:%M:%S"),
            "window_end_utc": context.window_end_utc.strftime("%Y-%m-%d %H:%M:%S"),
            "window_label_et": _et_label(context),
            "seconds_elapsed_in_window": round(context.seconds_elapsed, 1),
            "eval_point": context.eval_mode,
            "resolution_rule": (
                market.resolution_rule[:RESOLUTION_RULE_CHARS] if market and market.resolution_rule else None
            ),
        },
        "price": {
            "last": price,
            "twap60_at_window_open": context.twap_start,
            "twap60_now": context.twap_now,
            "strike_proxy_note": (
                "resolution compares a 60s TWAP at window end against the price at "
                "window start; these two TWAP60 values are that comparison, measured "
                "on Binance 1s candles"
            ),
            "open": context.partial_5m.open if context.partial_5m else None,
            "high": context.partial_5m.high if context.partial_5m else None,
            "low": context.partial_5m.low if context.partial_5m else None,
            "partial_candle_volume": context.partial_5m.volume if context.partial_5m else None,
        },
        "candle_times_note": "candle times are HH:MM UTC",
        "recent_5m_candles": [_compact_5m(c) for c in context.candles_5m[-12:]],
        "recent_1m_candles": [_compact_1m(c) for c in context.candles_1m[-30:]],
        "derived": _derived_block(context, settings),
        "polymarket": _polymarket_block(market),
        "data_gaps": list(context.data_gaps),
    }

    if deriv is not None:
        state["derivatives"] = {
            "funding_rate": deriv.funding_rate,
            "funding_pctile_30d": deriv.funding_pctile,
            "funding_samples": deriv.funding_samples,
            "minutes_to_funding": _minutes_until(context.now_utc, deriv.next_funding_dt),
            "basis_mark_index_bps": deriv.basis_bps,
            "oi_btc": deriv.oi_btc,
            "oi_5m_chg_pct": deriv.oi_chg_pct_5m,
            "oi_z20": deriv.oi_z20,
            "note": (
                "perpetual positioning: open interest dwarfs spot volume at this "
                "horizon, and cascades are how a 5-minute move becomes directional"
            ),
        }
    if venues is not None:
        quotes = {
            name: {
                "last": round(q.last, 2),
                "bid": q.bid,
                "ask": q.ask,
            }
            for name, q in venues.quotes.items()
        }
        state["venues"] = {
            "quotes": quotes,
            "binance_reference_basis_bps": {
                name: (
                    round(basis, 3)
                    if (basis := venues.basis_bps(name)) is not None
                    else None
                )
                for name in venues.quotes
                if name != "binance"
            },
            "dispersion_bps": (
                round(venues.dispersion_bps, 3) if venues.dispersion_bps is not None else None
            ),
            "read_skew_ms": venues.skew_ms,
            "note": (
                "resolution is a multi-venue Chainlink TWAP; dispersion shows whether "
                "venues agree on the price Binance is showing"
            ),
        }
    state["regime"] = {
        "label": reg.label,
        "flags": list(reg.flags),
        "vol_shock_latched": reg.latched,
        "initial_spike": reg.initial_spike,
        "windows_since_shock": reg.windows_since_shock,
        "last_closed_candle_zscores": {
            "abs_return": _round(reg.last_closed.ret_z),
            "volume": _round(reg.last_closed.vol_z),
            "high_low_range": _round(reg.last_closed.range_z),
            "shock": _round(reg.last_closed.shock_z),
        },
        "note": (
            "VOL_SPIKE stays latched for a cooldown after a shock rather than "
            "clearing immediately"
        ),
        **reg.detail,
    }
    state["calendar"] = {
        "session": cal.session,
        "minutes_to_session": cal.minutes_to_session,
        "minutes_since_session": cal.minutes_since_session,
        "session_boundary": cal.session_boundary,
        "active_event": cal.active_event,
        "minutes_since_event": cal.minutes_since_event,
        "events_today": list(cal.events_today),
        "events_seeded": cal.events_seeded,
    }
    return state


def _derived_block(context: WindowContext, settings: Settings) -> dict:
    f = context.features
    return {
        "ret_1m_bps": _round(f.ret_1m_bps),
        "ret_5m_bps": _round(f.ret_5m_bps),
        "ret_15m_bps": _round(f.ret_15m_bps),
        "ret_60m_bps": _round(f.ret_60m_bps),
        "atr14_5m_bps": _round(f.atr14_5m_bps),
        "vol_per_min_bps": _round(f.vol_per_min_bps),
        "taker_buy_ratio_last_5m": _round(f.taker_buy_ratio_last, 3),
        "run_len_5m": f.run_len,
        "range_pos20": _round(f.range_pos20, 3),
        "big_candle_last_5m": f.big_candle,
        "twap60_distance_from_open_bps": _round(f.dist_from_window_open_bps),
        "thresholds_in_use": {
            "p_min": settings.p_min,
            "quality_min": settings.quality_min,
            "edge_min": settings.edge_min,
            "spread_max": settings.spread_max,
            "deadzone_bps": settings.deadzone_bps,
        },
    }


def _polymarket_block(market: PolymarketMarket | None) -> dict:
    if market is None:
        return {"available": False}
    return {
        "available": True,
        "slug": market.slug,
        "question": market.question,
        "source": market.source,
        "up_mid": market.up.mid,
        "up_bid": market.up.bid,
        "up_ask": market.up.ask,
        "up_spread": market.up.spread,
        "down_mid": market.down.mid,
        "down_ask": market.down.ask,
        "depth_up_usd_near_touch": market.up.depth_usd,
        "depth_down_usd_near_touch": market.down.depth_usd,
        "book_age_s": _round(market.book_age_s),
        "note": (
            "these are the crowd's implied probabilities; the edge that matters is "
            "your probability minus the ask you would pay, not minus the mid"
        ),
    }


def _compact_5m(candle: Candle) -> dict:
    return {
        "t": candle.open_dt.strftime("%H:%M"),
        "o": candle.open,
        "h": candle.high,
        "l": candle.low,
        "c": candle.close,
        "v": round(candle.volume, 3),
        "tbr": _round(candle.taker_buy_ratio, 3),
        "n": candle.n_trades,
    }


def _compact_1m(candle: Candle) -> dict:
    return {
        "t": candle.open_dt.strftime("%H:%M"),
        "c": candle.close,
        "v": round(candle.volume, 3),
    }


def _et_label(context: WindowContext) -> str:
    start = context.window_start_utc.astimezone(calendar_mod.ET)
    end = context.window_end_utc.astimezone(calendar_mod.ET)
    return f"{start.strftime('%I:%M%p').lstrip('0')}-{end.strftime('%I:%M%p').lstrip('0')} ET"


def _minutes_until(now_utc: datetime, target: datetime | None) -> float | None:
    if target is None:
        return None
    return round((target - now_utc).total_seconds() / 60, 1)


def _round(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(value, digits)
