"""Shared HTTP access: one pooled client, tight timeouts, bounded retries."""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

import httpx

T = TypeVar("T")

USER_AGENT = "btc-prediction-experiments/0.1"

_client: httpx.Client | None = None


class FetchError(RuntimeError):
    """A fetch failed after exhausting its retries."""


def client() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=httpx.Timeout(5.0, connect=2.0),
            follow_redirects=True,
        )
    return _client


def get_json(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    timeout: float | None = None,
    retries: int = 2,
    backoff: float = 0.3,
) -> Any:
    """GET and decode JSON, retrying transient failures with exponential backoff."""
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            response = client().get(url, params=params, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except Exception as exc:  # retried below, then surfaced as FetchError
            last = exc
            if attempt < retries:
                time.sleep(backoff * (2**attempt))
    raise FetchError(f"GET {url} failed after {retries + 1} attempts: {last!r}")


def parallel_map(function: Callable[[T], Any], items: list[T], *, workers: int = 8) -> list:
    """Order-preserving concurrent map, used for bulk history downloads."""
    if not items:
        return []
    if workers <= 1:
        return [function(item) for item in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, items))
