"""Realised funding history, and what a held position pays.

Funding is a transfer between longs and shorts, settled every 8 hours.  Over hours to days
of holding it is material, so it is charged rather than ignored.
"""

from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from ..config import BacktestSettings
from ..http import get_json, parallel_map
from .klines import range_stamp

FUNDING_MS = 8 * 3_600_000
PAGE_LIMIT = 1000


@dataclass(frozen=True)
class FundingPoint:
    ts_ms: int
    rate: float


class FundingSchedule:
    """Settled funding rates in chronological order."""

    def __init__(self, points: list[FundingPoint]) -> None:
        self.points = sorted(points, key=lambda point: point.ts_ms)
        self._times = [point.ts_ms for point in self.points]

    def __len__(self) -> int:
        return len(self.points)

    def between(self, start_ms: int, end_ms: int) -> list[FundingPoint]:
        """Settlements in [start_ms, end_ms): what a position held over that span pays."""
        low = bisect_left(self._times, start_ms)
        return self.points[low : bisect_left(self._times, end_ms)]

    def recent(self, ts_ms: int, count: int) -> list[float]:
        """The last `count` rates settled at or before `ts_ms`, oldest first."""
        known = bisect_right(self._times, ts_ms)
        return [point.rate for point in self.points[max(0, known - count) : known]]

    def rate_at(self, ts_ms: int) -> float | None:
        """The most recent rate settled at or before `ts_ms`."""
        latest = self.recent(ts_ms, 1)
        return latest[0] if latest else None


def load_funding(
    settings: BacktestSettings, start_ms: int, end_ms: int, *, workers: int = 4
) -> FundingSchedule:
    """Funding settled in [start_ms, end_ms].  Empty for spot, which pays none."""
    if not settings.instrument.pays_funding:
        return FundingSchedule([])

    name = f"funding_{settings.instrument.name}_{settings.symbol}"
    path = settings.data_cache_dir / f"{name}_{range_stamp(start_ms, end_ms)}.json"
    if path.exists():
        rows = json.loads(path.read_text(encoding="utf-8"))
        return FundingSchedule([FundingPoint(int(ts), float(rate)) for ts, rate in rows])

    def page(page_start: int) -> list[dict]:
        return get_json(
            f"{settings.instrument.base_url}/fapi/v1/fundingRate",
            params={
                "symbol": settings.symbol,
                "startTime": page_start,
                "endTime": end_ms,
                "limit": PAGE_LIMIT,
            },
            timeout=settings.http_timeout_s,
        )

    starts = list(range(start_ms, end_ms, FUNDING_MS * PAGE_LIMIT))
    rates = {
        int(row["fundingTime"]): float(row["fundingRate"])
        for batch in parallel_map(page, starts, workers=workers)
        for row in batch
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(rates.items())), encoding="utf-8")
    return FundingSchedule([FundingPoint(ts, rate) for ts, rate in rates.items()])
