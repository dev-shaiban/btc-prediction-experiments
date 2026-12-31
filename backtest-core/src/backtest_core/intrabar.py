"""The smaller bars inside each traded bar, used to decide which barrier was hit first.

Two years of 1-minute data is over a million rows, so it is downloaded, cached and held one
month at a time.
"""

from __future__ import annotations

import gzip
import json
from datetime import UTC, datetime
from pathlib import Path

from .config import BacktestSettings
from .feeds.klines import INTERVAL_MS, fetch_paged

Minute = tuple[int, float, float, float, float]

# The sub-bar size for each trading timeframe.
INTRABAR_FOR = {"1h": "1m", "1d": "1h"}
# A trade that spans a month boundary needs both months.
MONTHS_IN_MEMORY = 2
COMPLETE_SHARE = 0.99


def month_bounds_ms(moment_ms: int) -> tuple[int, int]:
    moment = datetime.fromtimestamp(moment_ms / 1000, tz=UTC)
    start = datetime(moment.year, moment.month, 1, tzinfo=UTC)
    end = datetime(moment.year + moment.month // 12, moment.month % 12 + 1, 1, tzinfo=UTC)
    return int(start.timestamp() * 1000), int(end.timestamp() * 1000)


class IntrabarSource:
    """Serves the sub-bars of one trading bar at a time.

    `until_ms` is the end of the sample.  A cached month that has holes, or that stops short
    of `until_ms`, is downloaded again.  Otherwise one failed download, or a month first
    fetched half-way through, would quietly degrade every later run.
    """

    def __init__(self, settings: BacktestSettings, *, interval: str, until_ms: int) -> None:
        self._settings = settings
        self._interval = INTRABAR_FOR[interval]
        self._step_ms = INTERVAL_MS[self._interval]
        self._bucket_ms = INTERVAL_MS[interval]
        self._until_ms = until_ms
        self._months: dict[int, dict[int, list[Minute]]] = {}
        self.incomplete_months: list[str] = []

    def minutes(self, bar_open_ms: int) -> list[Minute] | None:
        """The sub-bars inside the bar that opened at `bar_open_ms`, or None if missing."""
        month, month_end = month_bounds_ms(bar_open_ms)
        if month not in self._months:
            while len(self._months) >= MONTHS_IN_MEMORY:
                self._months.pop(next(iter(self._months)))
            self._months[month] = self._load(month, month_end)
        return self._months[month].get(bar_open_ms)

    def _cache_file(self, month: int) -> Path:
        stamp = datetime.fromtimestamp(month / 1000, tz=UTC).strftime("%Y-%m")
        name = f"intrabar_{self._settings.instrument.name}_{self._settings.symbol}"
        return self._settings.data_cache_dir / f"{name}_{self._interval}_{stamp}.json.gz"

    def _load(self, month: int, month_end: int) -> dict[int, list[Minute]]:
        path = self._cache_file(month)
        needed_until = min(month_end, self._until_ms + 1)
        expected = (needed_until - month) // self._step_ms

        def complete(rows: list) -> bool:
            present = sum(1 for row in rows if row[0] < needed_until)
            return present >= expected * COMPLETE_SHARE

        rows = _read_rows(path)
        if rows is None or not complete(rows):
            page = fetch_paged(self._settings, self._interval, month, month_end)
            rows = [[c.open_time_ms, c.open, c.high, c.low, c.close] for c in page.candles]
            if complete(rows) and not page.pages_failed:
                path.parent.mkdir(parents=True, exist_ok=True)
                with gzip.open(path, "wt", encoding="utf-8") as handle:
                    json.dump(rows, handle)
            else:
                self.incomplete_months.append(f"{path.name} ({len(rows)}/{expected} bars)")

        buckets: dict[int, list[Minute]] = {}
        for row in rows:
            bucket = row[0] // self._bucket_ms * self._bucket_ms
            buckets.setdefault(bucket, []).append(tuple(row))
        return buckets


def _read_rows(path: Path) -> list | None:
    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, EOFError, json.JSONDecodeError):
        return None
    return payload["rows"] if isinstance(payload, dict) else payload
