"""Exchange clock synchronization.

The offset is measured once and cached.  Re-measuring it on every evaluation would
cost about a second per window -- the whole latency budget -- for a quantity that
drifts by milliseconds per day, so the loop measures it at startup and refreshes
rarely.
"""

from __future__ import annotations

import time

from . import feeds_spot


class Clock:
    """Cached `exchange minus local` offset in milliseconds."""

    def __init__(self, *, ttl_s: float = 900.0, timeout: float | None = None) -> None:
        self._ttl_s = ttl_s
        self._timeout = timeout
        self._offset_ms: float | None = None
        self._measured_at: float | None = None
        self.last_error: str | None = None

    def refresh(self) -> float:
        try:
            self._offset_ms = feeds_spot.server_time_offset_ms(timeout=self._timeout)
            self.last_error = None
        except Exception as exc:
            if self._offset_ms is None:
                self._offset_ms = 0.0
                self.last_error = (
                    f"binance server time unavailable ({type(exc).__name__}); "
                    "using local clock"
                )
            else:
                # Keep the last good offset rather than snapping to a wrong clock.
                self.last_error = f"clock refresh failed ({type(exc).__name__}); kept previous offset"
        self._measured_at = time.monotonic()
        return self._offset_ms

    def offset_ms(self) -> float:
        stale = (
            self._measured_at is None
            or (time.monotonic() - self._measured_at) > self._ttl_s
        )
        if stale:
            return self.refresh()
        return self._offset_ms or 0.0

    def now_ms(self) -> int:
        return int(time.time() * 1000) + int(self.offset_ms())
