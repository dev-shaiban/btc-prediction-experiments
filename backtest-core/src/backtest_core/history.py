"""One sample of market history: bars, funding, indicators and the rule's setups."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from .config import BacktestSettings
from .features import FeatureSeries, build_feature_series
from .feeds.funding import FundingSchedule, load_funding
from .feeds.klines import DAY_MS, INTERVAL_MS, Candle, load_bars
from .strategy_rules import Candidate, generate_candidates


@dataclass(frozen=True)
class History:
    interval: str
    bars: list[Candle]
    bias_bars: list[Candle]
    funding: FundingSchedule
    features: FeatureSeries
    candidates: dict[int, Candidate]

    @property
    def start_ms(self) -> int:
        return self.bars[0].open_time_ms

    @property
    def end_ms(self) -> int:
        return self.bars[-1].close_time_ms


def parse_end(text: str) -> int:
    """`2026-10-06T08:00` (UTC unless it says otherwise) as milliseconds."""
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return int(moment.timestamp() * 1000)


def load_history(
    settings: BacktestSettings,
    *,
    interval: str,
    bias_interval: str,
    days: int,
    end_ms: int | None = None,
    bias_warmup_bars: int = 0,
    progress: Callable[[str], None] = lambda _message: None,
) -> History:
    """Load `days` of bars that had closed by `end_ms` (default: now), and derive the rest.

    The same `end_ms` always gives the same sample, which is what makes a published result
    reproducible.
    """
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    step = INTERVAL_MS[interval]
    end = min(end_ms or now_ms, now_ms) // step * step
    bars = load_bars(settings, interval, end - days * DAY_MS, end, progress=progress)
    if not bars:
        raise RuntimeError(f"no {interval} bars available for {settings.symbol}")

    # The slower timeframe needs its own warm-up before its long average means anything.
    bias_start = bars[0].open_time_ms - bias_warmup_bars * INTERVAL_MS[bias_interval]
    bias_bars = load_bars(settings, bias_interval, bias_start, end, progress=progress)
    funding = load_funding(settings, bars[0].open_time_ms, bars[-1].close_time_ms)
    progress(f"funding: {len(funding)} settlements")

    features = build_feature_series(bars, bias_bars, rules=settings.rules)
    candidates = generate_candidates(bars=bars, features=features, rules=settings.rules)
    progress(f"donchian rule: {len(candidates)} setups over {len(bars)} bars")
    return History(
        interval=interval,
        bars=bars,
        bias_bars=bias_bars,
        funding=funding,
        features=features,
        candidates=candidates,
    )
