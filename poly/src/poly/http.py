"""Shared HTTP access: one pooled client, tight timeouts, bounded retries.

Fetches are issued concurrently and failures are isolated.  `gather_isolated`
turns a dead feed into a recorded gap rather than an exception, which is what
lets the evaluator run fail-safe: a missing feed raises the guard level, it never
stops an evaluation and never silently passes a signal through.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import httpx

T = TypeVar("T")

USER_AGENT = "poly-signal/0.1 (+personal research)"

_client: httpx.Client | None = None


class FetchError(RuntimeError):
    """A fetch failed after exhausting its retries."""


def client() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=httpx.Timeout(3.0, connect=1.5),
            follow_redirects=True,
        )
    return _client


def get_json(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    timeout: float | None = None,
    retries: int = 2,
    backoff: float = 0.25,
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


@dataclass(frozen=True)
class Outcome(Generic[T]):
    value: T | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def gather_isolated(
    tasks: dict[str, Callable[[], T]], *, max_workers: int = 8
) -> dict[str, Outcome[T]]:
    """Run tasks concurrently; a raising task yields a failed Outcome, not an exception."""
    results: dict[str, Outcome[T]] = {}
    if not tasks:
        return results
    with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
        futures = {name: pool.submit(task) for name, task in tasks.items()}
        for name, future in futures.items():
            try:
                results[name] = Outcome(value=future.result())
            except Exception as exc:
                results[name] = Outcome(error=f"{type(exc).__name__}: {exc}")
    return results
