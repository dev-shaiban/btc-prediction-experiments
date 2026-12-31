"""Open interest, which Binance keeps for only about 30 days.

That limit is why open interest is not part of the backtest: a feature that exists for the
last month of a two-year sample cannot be tested over the sample.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import UTC, datetime

from backtest_core.config import BacktestSettings
from backtest_core.feeds.klines import DAY_MS
from backtest_core.http import FetchError, get_json

HOUR_MS = 3_600_000
# The endpoint returns at most 500 rows, which is about 20 days of hourly points.
PAGE_LIMIT = 500


@dataclass(frozen=True)
class OpenInterest:
    """Hourly (timestamp, BTC) points in chronological order."""

    points: list[tuple[int, float]]

    def change_pct(self, ts_ms: int, lookback: int) -> float | None:
        """Change over the last `lookback` points known at `ts_ms`."""
        known = bisect_right(self.points, ts_ms, key=lambda point: point[0])
        if known <= lookback or not self.points[known - 1 - lookback][1]:
            return None
        return (self.points[known - 1][1] / self.points[known - 1 - lookback][1] - 1.0) * 100


def fetch_open_interest(settings: BacktestSettings, *, days: float) -> OpenInterest:
    """The last `days` of hourly open interest.  Raises FetchError past the retention limit."""
    if not settings.instrument.pays_funding:
        raise ValueError("spot has no open interest")
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    points: dict[int, float] = {}
    cursor = now_ms - int(days * DAY_MS)
    while cursor < now_ms:
        end = min(cursor + (PAGE_LIMIT - 1) * HOUR_MS, now_ms)
        rows = get_json(
            f"{settings.instrument.base_url}/futures/data/openInterestHist",
            params={
                "symbol": settings.symbol,
                "period": "1h",
                "startTime": cursor,
                "endTime": end,
                "limit": PAGE_LIMIT,
            },
            timeout=settings.http_timeout_s,
        )
        points.update({int(row["timestamp"]): float(row["sumOpenInterest"]) for row in rows})
        cursor = end + 1
    return OpenInterest(sorted(points.items()))


def retention_days(settings: BacktestSettings, *, longest: int = 35) -> int | None:
    """How many days back the exchange still answers, found by asking."""
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    for days in range(longest, 0, -1):
        start = now_ms - days * DAY_MS
        try:
            rows = get_json(
                f"{settings.instrument.base_url}/futures/data/openInterestHist",
                params={
                    "symbol": settings.symbol,
                    "period": "1h",
                    "startTime": start,
                    "endTime": start + 6 * HOUR_MS,
                    "limit": 10,
                },
                timeout=settings.http_timeout_s,
                retries=0,
            )
        except FetchError:
            continue
        if rows:
            return days
    return None
