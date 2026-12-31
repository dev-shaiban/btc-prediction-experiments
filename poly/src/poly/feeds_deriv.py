"""Binance USD-M futures: funding, mark/index basis, open interest.

Why this block exists: open interest (roughly $8B for BTCUSDT) dwarfs a single
5-minute spot bar (roughly $2M), so the marginal driver of a 5-minute move is
leverage rather than spot flow.  Funding extremes and an open-interest ramp are
the fuel for liquidation cascades, which are the main mechanism by which a
5-minute move becomes directional instead of choppy.

Public endpoints, no API key.  Any individual series may fail independently; the
caller records the missing piece as a gap rather than failing the evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from .http import FetchError, gather_isolated, get_json
from .parsing import maybe_float
from .stats import percentile_rank, zscore

FAPI = "https://fapi.binance.com"


@dataclass(frozen=True)
class Derivatives:
    mark_price: float | None
    index_price: float | None
    basis_bps: float | None
    funding_rate: float | None
    funding_pctile: float | None
    funding_samples: int
    next_funding_ms: int | None
    oi_btc: float | None
    oi_usd: float | None
    oi_chg_pct_5m: float | None
    oi_z20: float | None

    @property
    def next_funding_dt(self) -> datetime | None:
        if self.next_funding_ms is None:
            return None
        return datetime.fromtimestamp(self.next_funding_ms / 1000, tz=timezone.utc)


def _premium_index(symbol: str, timeout: float | None) -> dict:
    return get_json(
        f"{FAPI}/fapi/v1/premiumIndex", params={"symbol": symbol}, timeout=timeout
    )


def _funding_history(symbol: str, timeout: float | None, limit: int = 90) -> list[dict]:
    return get_json(
        f"{FAPI}/fapi/v1/fundingRate",
        params={"symbol": symbol, "limit": limit},
        timeout=timeout,
    )


def _open_interest(symbol: str, timeout: float | None, period: str = "5m", limit: int = 30) -> list[dict]:
    return get_json(
        f"{FAPI}/futures/data/openInterestHist",
        params={"symbol": symbol, "period": period, "limit": limit},
        timeout=timeout,
    )


def fetch_derivatives(symbol: str, *, timeout: float | None = None) -> Derivatives:
    """Fetch the three futures series concurrently and assemble the block."""
    outcomes = gather_isolated(
        {
            "premium": lambda: _premium_index(symbol, timeout),
            "funding": lambda: _funding_history(symbol, timeout),
            "oi": lambda: _open_interest(symbol, timeout),
        }
    )

    errors = [f"{name}: {out.error}" for name, out in outcomes.items() if not out.ok]
    premium = outcomes["premium"].value or {}
    funding = outcomes["funding"].value or []
    oi_series = outcomes["oi"].value or []

    mark = maybe_float(premium.get("markPrice"))
    index = maybe_float(premium.get("indexPrice"))
    funding_rate = maybe_float(premium.get("lastFundingRate"))
    next_funding_ms = premium.get("nextFundingTime")

    history = [maybe_float(row.get("fundingRate")) for row in funding]
    history_clean = [x for x in history if x is not None]

    oi_values = [maybe_float(row.get("sumOpenInterest")) for row in oi_series]
    oi_clean = [x for x in oi_values if x is not None]
    oi_usd_values = [maybe_float(row.get("sumOpenInterestValue")) for row in oi_series]
    oi_usd_clean = [x for x in oi_usd_values if x is not None]

    oi_btc = oi_clean[-1] if oi_clean else None
    oi_usd = oi_usd_clean[-1] if oi_usd_clean else None

    # Change and z-score use the series up to but excluding the latest point, so
    # "unusual" is judged against the baseline rather than against itself.
    oi_chg = None
    if len(oi_clean) >= 2 and oi_clean[-2]:
        oi_chg = (oi_clean[-1] / oi_clean[-2] - 1.0) * 100.0
    oi_z = zscore(oi_clean[-1], oi_clean[:-1]) if len(oi_clean) >= 6 else None

    basis = None
    if mark is not None and index:
        basis = (mark / index - 1.0) * 1e4

    if errors and not any(
        [mark is not None, funding_rate is not None, oi_btc is not None]
    ):
        raise FetchError("all derivatives series failed: " + "; ".join(errors))

    return Derivatives(
        mark_price=mark,
        index_price=index,
        basis_bps=basis,
        funding_rate=funding_rate,
        funding_pctile=(
            percentile_rank(funding_rate, history_clean) if funding_rate is not None else None
        ),
        funding_samples=len(history_clean),
        next_funding_ms=int(next_funding_ms) if next_funding_ms else None,
        oi_btc=oi_btc,
        oi_usd=oi_usd,
        oi_chg_pct_5m=oi_chg,
        oi_z20=oi_z,
    )
