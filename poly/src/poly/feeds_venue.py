"""Cross-venue reference prices.  Public endpoints, no API key.

Why this block exists: the Polymarket market resolves off a multi-venue
Chainlink BTC/USD TWAP, while Binance alone would be a single-venue proxy.
Comparing venues inside one second is the point -- a stale read against a fresh
one manufactures a basis that does not exist (observed during design testing:
Binance 85,712 vs Coinbase 85,709, but Kraken 85,804 read minutes later, which is
time skew, not basis).  Each quote therefore records its own local fetch window,
and the block reports the total skew so a garbage basis is visible instead of
silently feeding the model.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .http import FetchError, gather_isolated, get_json
from .parsing import maybe_float

COINBASE_TICKER = "https://api.exchange.coinbase.com/products/BTC-USD/ticker"
KRAKEN_TICKER = "https://api.kraken.com/0/public/Ticker"


@dataclass(frozen=True)
class VenueQuote:
    venue: str
    last: float
    bid: float | None
    ask: float | None
    fetch_start_ms: int
    fetch_end_ms: int
    exchange_ts_ms: int | None = None


@dataclass(frozen=True)
class VenueSet:
    quotes: dict[str, VenueQuote]
    fetched_at_ms: int
    skew_ms: int
    dispersion_bps: float | None

    def basis_bps(self, venue: str, reference: str = "binance") -> float | None:
        """`venue` mid relative to `reference` mid, in basis points."""
        a = self.quotes.get(venue)
        b = self.quotes.get(reference)
        if a is None or b is None:
            return None
        a_mid = a.ask and a.bid and (a.ask + a.bid) / 2 or a.last
        b_mid = b.ask and b.bid and (b.ask + b.bid) / 2 or b.last
        if not b_mid:
            return None
        return (a_mid / b_mid - 1.0) * 1e4


def _coinbase(timeout: float | None) -> VenueQuote:
    start = _now_ms()
    data = get_json(COINBASE_TICKER, timeout=timeout)
    end = _now_ms()
    return VenueQuote(
        venue="coinbase",
        last=float(data["price"]),
        bid=maybe_float(data.get("bid")),
        ask=maybe_float(data.get("ask")),
        fetch_start_ms=start,
        fetch_end_ms=end,
        exchange_ts_ms=_parse_iso_ms(data.get("time")),
    )


def _kraken(timeout: float | None) -> VenueQuote:
    start = _now_ms()
    data = get_json(KRAKEN_TICKER, params={"pair": "XBTUSD"}, timeout=timeout)
    end = _now_ms()
    if data.get("error"):
        raise FetchError(f"kraken returned errors: {data['error']}")
    result: dict[str, Any] = data.get("result") or {}
    if not result:
        raise FetchError("kraken returned no result")
    book = next(iter(result.values()))
    return VenueQuote(
        venue="kraken",
        last=float(book["c"][0]),
        bid=maybe_float(book.get("b", [None])[0]),
        ask=maybe_float(book.get("a", [None])[0]),
        fetch_start_ms=start,
        fetch_end_ms=end,
        # Kraken's ticker carries no reliable quote timestamp.
    )


def _binance_spot(symbol: str, timeout: float | None) -> VenueQuote:
    start = _now_ms()
    # /ticker/bookTicker gives bid/ask with no timestamp; the local fetch window is
    # the honest clock here, same as for Kraken.
    data = get_json(
        "https://api.binance.com/api/v3/ticker/bookTicker",
        params={"symbol": symbol},
        timeout=timeout,
    )
    end = _now_ms()
    bid = maybe_float(data.get("bidPrice"))
    ask = maybe_float(data.get("askPrice"))
    mid = (bid + ask) / 2 if bid and ask else None
    if mid is None:
        raise FetchError("binance bookTicker returned no prices")
    return VenueQuote(
        venue="binance",
        last=mid,
        bid=bid,
        ask=ask,
        fetch_start_ms=start,
        fetch_end_ms=end,
    )


def fetch_venues(symbol: str = "BTCUSDT", *, timeout: float | None = None) -> VenueSet:
    """Fetch all venues concurrently and report how tightly they align in time."""
    outcomes = gather_isolated(
        {
            "binance": lambda: _binance_spot(symbol, timeout),
            "coinbase": lambda: _coinbase(timeout),
            "kraken": lambda: _kraken(timeout),
        }
    )
    quotes = {name: out.value for name, out in outcomes.items() if out.ok and out.value}
    if not quotes:
        details = "; ".join(f"{name}: {out.error}" for name, out in outcomes.items())
        raise FetchError(f"all venues failed: {details}")

    ends = [q.fetch_end_ms for q in quotes.values()]
    # The meaningful quantity is the span of *quote* times, not of request times:
    # all requests start together, so max(end) - min(start) would just measure the
    # slowest venue's round-trip and overstate the misalignment.
    skew = max(ends) - min(ends)

    mids = [(q.last, q.venue) for q in quotes.values()]
    dispersion = None
    if len(mids) >= 2:
        values = [m for m, _ in mids]
        lo, hi = min(values), max(values)
        if lo:
            dispersion = (hi / lo - 1.0) * 1e4

    return VenueSet(
        quotes=quotes,
        fetched_at_ms=max(ends),
        skew_ms=skew,
        dispersion_bps=dispersion,
    )


def _now_ms() -> int:
    return int(time.time() * 1000)


def _parse_iso_ms(value: object) -> int | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        text = value.replace("Z", "+00:00")
        return int(datetime.fromisoformat(text).timestamp() * 1000)
    except ValueError:
        return None
