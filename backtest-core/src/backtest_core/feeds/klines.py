"""Binance klines for spot and USDT-M perp.  Public endpoints, no API key."""

from __future__ import annotations

import gzip
import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import astuple, dataclass
from datetime import UTC, datetime

from ..config import BacktestSettings, Instrument
from ..http import FetchError, get_json, parallel_map

DAY_MS = 86_400_000
INTERVAL_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
    "1w": 604_800_000,
}
PAGE_LIMIT = 1000


@dataclass(frozen=True)
class Candle:
    open_time_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time_ms: int

    @property
    def open_dt(self) -> datetime:
        return datetime.fromtimestamp(self.open_time_ms / 1000, tz=UTC)


def parse_candle(row: Sequence) -> Candle:
    return Candle(
        open_time_ms=int(row[0]),
        open=float(row[1]),
        high=float(row[2]),
        low=float(row[3]),
        close=float(row[4]),
        volume=float(row[5]),
        close_time_ms=int(row[6]),
    )


def fetch_klines(
    instrument: Instrument,
    symbol: str,
    interval: str,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
    limit: int = PAGE_LIMIT,
    timeout: float | None = None,
) -> list[Candle]:
    """One request.  Binance caps `limit` at 1000 for ranged queries."""
    params: dict[str, object] = {
        "symbol": symbol,
        "interval": interval,
        "limit": min(limit, PAGE_LIMIT),
    }
    if start_ms is not None:
        params["startTime"] = start_ms
    if end_ms is not None:
        params["endTime"] = end_ms
    rows = get_json(instrument.klines_url, params=params, timeout=timeout)
    return [parse_candle(row) for row in rows]


def _page_starts(start_ms: int, end_ms: int, interval_ms: int) -> list[int]:
    """Deterministic page boundaries, so pages can be fetched concurrently."""
    span = interval_ms * PAGE_LIMIT
    first = (start_ms // interval_ms) * interval_ms
    count = max(1, math.ceil((end_ms - first) / span))
    return [first + index * span for index in range(count)]


def _fetch_page(
    settings: BacktestSettings, interval: str, page_start: int, end_ms: int, attempts: int = 4
) -> list[Candle] | None:
    """One page, retried with growing delays.  None when every attempt failed."""
    page_end = min(page_start + INTERVAL_MS[interval] * PAGE_LIMIT, end_ms) - 1
    for attempt in range(attempts):
        try:
            return fetch_klines(
                settings.instrument,
                settings.symbol,
                interval,
                start_ms=page_start,
                end_ms=page_end,
                timeout=settings.http_timeout_s,
            )
        except FetchError:
            # The usual cause is a burst rate limit, which an immediate retry trips again.
            time.sleep(0.4 * 2**attempt)
    return None


@dataclass(frozen=True)
class PagedBars:
    """A paged download, with failures counted so a partial series is never silent."""

    candles: list[Candle]
    pages_requested: int
    pages_failed: int


def fetch_paged(settings: BacktestSettings, interval: str, start_ms: int, end_ms: int) -> PagedBars:
    """Fetch [start_ms, end_ms) in concurrent pages, de-duplicated and sorted."""
    starts = _page_starts(start_ms, end_ms, INTERVAL_MS[interval])
    pages = parallel_map(
        lambda page_start: _fetch_page(settings, interval, page_start, end_ms),
        starts,
        workers=settings.workers,
    )
    merged = {candle.open_time_ms: candle for page in pages if page for candle in page}
    return PagedBars(
        candles=[merged[key] for key in sorted(merged)],
        pages_requested=len(starts),
        pages_failed=sum(1 for page in pages if page is None),
    )


def range_stamp(start_ms: int, end_ms: int) -> str:
    first, last = (datetime.fromtimestamp(ms / 1000, tz=UTC) for ms in (start_ms, end_ms))
    return f"{first:%Y%m%dT%H}-{last:%Y%m%dT%H}"


def load_bars(
    settings: BacktestSettings,
    interval: str,
    start_ms: int,
    end_ms: int,
    *,
    progress: Callable[[str], None] = lambda _message: None,
) -> list[Candle]:
    """Bars that opened at or after `start_ms` and had closed by `end_ms`.

    The cache file is named after the exact range, so asking for a different period can never
    return an old one.  Bars still forming are dropped before saving, because a half-finished
    bar read back later looks like a finished one.
    """
    name = f"klines_{settings.instrument.name}_{settings.symbol}_{interval}"
    path = settings.data_cache_dir / f"{name}_{range_stamp(start_ms, end_ms)}.json.gz"
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            candles = [parse_candle(row) for row in json.load(handle)]
        progress(f"{interval}: {len(candles)} bars from cache")
        return candles

    progress(f"{interval}: downloading")
    page = fetch_paged(settings, interval, start_ms, end_ms)
    if page.pages_failed:
        raise RuntimeError(
            f"{page.pages_failed} of {page.pages_requested} {interval} pages failed to "
            "download; run again rather than testing on a series with holes"
        )
    candles = [
        candle
        for candle in page.candles
        if candle.open_time_ms >= start_ms and candle.close_time_ms < end_ms
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump([astuple(candle) for candle in candles], handle)
    progress(f"{interval}: {len(candles)} bars downloaded")
    return candles
