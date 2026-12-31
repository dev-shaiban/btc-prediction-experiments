"""Polymarket window resolution and live pricing.  Public endpoints, no auth.

The market for a 5-minute window is slugged ``btc-updown-5m-<window_start_epoch>``,
verified against a live listing: 1791315000 = 2026-10-06T19:30:00Z = 3:30PM ET,
i.e. the 3:30-3:35 window.  The epoch is the window *start*, aligned to a
5-minute boundary.

The resolution rule is read from the market description at runtime.  It is **not**
a Binance candle close: the market resolves Up when the Chainlink BTC/USD
60-second TWAP at the end of the titled range is greater than or equal to the
price at the beginning of that range.  Binance is a close proxy because it is a
major TWAP constituent, but near-strike windows can still resolve differently,
which is what the dead-zone guard is for.

This module only reads prices.  It never holds a key, a wallet, or an order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from .http import FetchError, gather_isolated, get_json
from .parsing import json_list, maybe_float

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
DATA = "https://data-api.polymarket.com"

WINDOW_SECONDS = 300
# Resting size is only counted within this band of the touch when reporting depth.
DEPTH_BAND = 0.03


def window_start_epoch(now_utc: datetime, window_seconds: int = WINDOW_SECONDS) -> int:
    return int(now_utc.timestamp()) // window_seconds * window_seconds


def window_bounds(
    epoch: int, window_seconds: int = WINDOW_SECONDS
) -> tuple[datetime, datetime]:
    start = datetime.fromtimestamp(epoch, tz=timezone.utc)
    return start, datetime.fromtimestamp(epoch + window_seconds, tz=timezone.utc)


def market_slug(epoch: int, window_seconds: int = WINDOW_SECONDS) -> str:
    label = "5m" if window_seconds == WINDOW_SECONDS else f"{window_seconds // 60}m"
    return f"btc-updown-{label}-{epoch}"


@dataclass(frozen=True)
class Side:
    """One outcome token's touch, plus resting size near it."""

    bid: float | None = None
    ask: float | None = None
    mid: float | None = None
    depth_usd: float | None = None

    @property
    def spread(self) -> float | None:
        if self.ask is None or self.bid is None:
            return None
        return self.ask - self.bid


@dataclass(frozen=True)
class PolymarketMarket:
    slug: str
    question: str
    resolution_rule: str | None
    start_utc: datetime | None
    end_utc: datetime | None
    accepting_orders: bool | None
    up_token_id: str | None
    down_token_id: str | None
    up: Side
    down: Side
    book_ts_ms: int | None
    source: str
    notes: tuple[str, ...] = field(default_factory=tuple)
    # Clock to age the book against.  None means the wall clock (live); a replay must set
    # it, otherwise every historical book looks days old and fails the freshness floor.
    as_of_ms: int | None = None

    def side_for(self, direction: str) -> Side:
        return self.up if direction.upper() == "UP" else self.down

    @property
    def book_age_s(self) -> float | None:
        if self.book_ts_ms is None:
            return None
        now_ms = self.as_of_ms
        if now_ms is None:
            now_ms = datetime.now(timezone.utc).timestamp() * 1000
        return max(0.0, (now_ms - self.book_ts_ms) / 1000)


def _parse_dt(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _levels(levels: list[dict] | None) -> list[tuple[float, float]]:
    parsed: list[tuple[float, float]] = []
    for level in levels or []:
        price = maybe_float(level.get("price"))
        size = maybe_float(level.get("size"))
        if price is not None and size is not None and price > 0 and size > 0:
            parsed.append((price, size))
    return parsed


def _best_ask(levels: list[dict] | None) -> tuple[float | None, float]:
    """Lowest offer and the resting notional within DEPTH_BAND of it."""
    parsed = _levels(levels)
    if not parsed:
        return None, 0.0
    best = min(price for price, _ in parsed)
    depth = sum(price * size for price, size in parsed if price <= best + DEPTH_BAND)
    return best, depth


def _best_bid(levels: list[dict] | None) -> float | None:
    parsed = _levels(levels)
    if not parsed:
        return None
    return max(price for price, _ in parsed)


def _side_from_book(book: dict | None) -> Side:
    if not book:
        return Side()
    ask, depth = _best_ask(book.get("asks"))
    bid = _best_bid(book.get("bids"))
    mid = (bid + ask) / 2 if bid is not None and ask is not None else None
    return Side(bid=bid, ask=ask, mid=mid, depth_usd=depth)


def _book_timestamp_ms(book: dict | None) -> int | None:
    if not book:
        return None
    raw = book.get("timestamp")
    text = str(raw) if raw is not None else ""
    return int(text) if text.isdigit() else None


def fetch_market(slug: str, *, timeout: float | None = None) -> PolymarketMarket:
    """Resolve the window's market and read its live book.

    Raises FetchError when the market is not listed yet.  For a window that just
    opened that is normal rather than exceptional -- markets are created shortly
    before their window -- so the caller degrades to a no-market-price mode
    instead of failing the evaluation.
    """
    events = get_json(f"{GAMMA}/events", params={"slug": slug}, timeout=timeout)
    if not events:
        raise FetchError(f"no market listed yet for slug {slug}")

    markets = events[0].get("markets") or []
    if not markets:
        raise FetchError(f"event {slug} has no markets")
    raw = markets[0]

    outcomes = [str(o).strip().lower() for o in json_list(raw.get("outcomes"))]
    tokens = [str(t) for t in json_list(raw.get("clobTokenIds"))]
    token_by_outcome = {
        outcome: tokens[index] for index, outcome in enumerate(outcomes) if index < len(tokens)
    }
    up_token = token_by_outcome.get("up")
    down_token = token_by_outcome.get("down")

    notes: list[str] = []
    up, down = Side(), Side()
    book_ts: int | None = None
    source = "none"

    if up_token and down_token:
        books = gather_isolated(
            {
                "up": lambda: get_json(
                    f"{CLOB}/book", params={"token_id": up_token}, timeout=timeout
                ),
                "down": lambda: get_json(
                    f"{CLOB}/book", params={"token_id": down_token}, timeout=timeout
                ),
            }
        )
        up_book = books["up"].value if books["up"].ok else None
        down_book = books["down"].value if books["down"].ok else None
        for name, outcome in (("up", books["up"]), ("down", books["down"])):
            if not outcome.ok:
                notes.append(f"book fetch failed for {name}: {outcome.error}")
        up = _side_from_book(up_book)
        down = _side_from_book(down_book)
        book_ts = _book_timestamp_ms(up_book) or _book_timestamp_ms(down_book)
        if any(v is not None for v in (up.ask, up.bid, down.ask, down.bid)):
            source = "book"
    else:
        notes.append("market has no CLOB token ids yet")

    if up.mid is None or down.mid is None:
        midpoint_sides = _midpoints(up_token, down_token, timeout)
        if midpoint_sides is not None:
            mids_up, mids_down = midpoint_sides
            if up.mid is None and mids_up is not None:
                up = Side(bid=up.bid, ask=up.ask, mid=mids_up, depth_usd=up.depth_usd)
            if down.mid is None and mids_down is not None:
                down = Side(
                    bid=down.bid, ask=down.ask, mid=mids_down, depth_usd=down.depth_usd
                )
            if source == "none":
                source = "midpoint"

    if up.mid is None or down.mid is None:
        # Gamma's snapshot is the last resort: it cannot tell us what we would pay.
        prices = json_list(raw.get("outcomePrices"))
        for index, outcome in enumerate(outcomes):
            if index >= len(prices):
                break
            price = maybe_float(prices[index])
            if outcome == "up" and up.mid is None:
                up = Side(bid=up.bid, ask=up.ask, mid=price, depth_usd=up.depth_usd)
            elif outcome == "down" and down.mid is None:
                down = Side(bid=down.bid, ask=down.ask, mid=price, depth_usd=down.depth_usd)
        if source == "none":
            source = "gamma"
        notes.append("no book: prices are indicative, not tradable")

    if not raw.get("acceptingOrders", True):
        notes.append("market is not accepting orders")

    return PolymarketMarket(
        slug=slug,
        question=str(raw.get("question", "")),
        resolution_rule=(str(raw["description"]) if raw.get("description") else None),
        start_utc=_parse_dt(raw.get("startDate")),
        end_utc=_parse_dt(raw.get("endDate")),
        accepting_orders=raw.get("acceptingOrders"),
        up_token_id=up_token,
        down_token_id=down_token,
        up=up,
        down=down,
        book_ts_ms=book_ts,
        source=source,
        notes=tuple(notes),
    )


def _midpoints(
    up_token: str | None, down_token: str | None, timeout: float | None
) -> tuple[float | None, float | None] | None:
    if not (up_token and down_token):
        return None
    outcomes = gather_isolated(
        {
            "up": lambda: get_json(
                f"{CLOB}/midpoint", params={"token_id": up_token}, timeout=timeout
            ),
            "down": lambda: get_json(
                f"{CLOB}/midpoint", params={"token_id": down_token}, timeout=timeout
            ),
        }
    )
    up = maybe_float((outcomes["up"].value or {}).get("mid")) if outcomes["up"].ok else None
    down = (
        maybe_float((outcomes["down"].value or {}).get("mid")) if outcomes["down"].ok else None
    )
    if up is None and down is None:
        return None
    return up, down


def price_at(token_id: str, *, when_ts: int, timeout: float | None = None) -> float | None:
    """The token's last observed price at or before `when_ts` (unix seconds).

    A point-in-time lookup rather than a bar series, for two no-lookahead reasons: a
    60-second bucket does not say which second it reflects, and the series of a resolved
    market ends with a settlement point of 0 or 1, which is the outcome itself.
    """
    payload = get_json(
        f"{DATA}/v2/prices-history",
        params={"token_id": token_id, "as_of": when_ts},
        timeout=timeout,
    )
    points = payload.get("data") or []
    if not points or int(points[-1]["timestamp"]) > when_ts:
        return None
    return maybe_float(points[-1].get("price"))
