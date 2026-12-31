"""Exchange clock offset, measured once and refreshed every 15 minutes.

A local clock two seconds off is enough to place an hourly bar on the wrong side of its close.
"""

from __future__ import annotations

import time

from backtest_core.display import note
from backtest_core.http import FetchError, get_json


class Clock:
    """Current exchange time, from the local clock plus a cached offset."""

    def __init__(
        self, *, base_url: str, time_path: str, ttl_s: float = 900.0, timeout: float | None = None
    ) -> None:
        self._url = f"{base_url}{time_path}"
        self._ttl_s = ttl_s
        self._timeout = timeout
        self._offset_ms = 0.0
        self._measured_at: float | None = None

    def _refresh(self) -> None:
        before = time.time() * 1000
        try:
            server_ms = float(get_json(self._url, timeout=self._timeout)["serverTime"])
        except FetchError as exc:
            # Keep the last good offset rather than snapping back to a wrong local clock.
            note(f"exchange time unavailable, using offset {self._offset_ms:.0f}ms: {exc}")
        else:
            self._offset_ms = server_ms - (before + time.time() * 1000) / 2
        self._measured_at = time.monotonic()

    def now_ms(self) -> int:
        if self._measured_at is None or time.monotonic() - self._measured_at > self._ttl_s:
            self._refresh()
        return int(time.time() * 1000 + self._offset_ms)
