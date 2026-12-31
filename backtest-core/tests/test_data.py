"""Caching: a wrong or partial file here silently changes every later result."""

from __future__ import annotations

import gzip
import json
from dataclasses import replace

import pytest
from backtest_core.feeds import funding, klines
from backtest_core.intrabar import IntrabarSource, month_bounds_ms
from factories import BASE_TS, HOUR_MS, make_settings


@pytest.fixture
def exchange(monkeypatch):
    """A fake Binance that serves any bar in range, except while `down` is set."""

    class Exchange:
        requests = 0
        down = False

        def get(self, url, *, params, timeout=None):
            self.requests += 1
            if self.down:
                raise klines.FetchError("rate limited")
            if "fundingRate" in url:
                times = range(params["startTime"], params["endTime"] + 1, 8 * HOUR_MS)
                return [{"fundingTime": ts, "fundingRate": "0.0001"} for ts in times]
            step = klines.INTERVAL_MS[params["interval"]]
            first = -(-params["startTime"] // step) * step
            times = range(first, params["endTime"] + 1, step)[: params["limit"]]
            return [[ts, "1", "2", "0.5", "1.5", "9", ts + step - 1] for ts in times]

    fake = Exchange()
    monkeypatch.setattr(klines, "get_json", fake.get)
    monkeypatch.setattr(funding, "get_json", fake.get)
    monkeypatch.setattr(klines.time, "sleep", lambda _seconds: None)
    return fake


@pytest.fixture
def settings(tmp_path):
    return replace(make_settings(), data_cache_dir=tmp_path)


def test_a_bar_still_forming_is_never_cached(exchange, settings):
    end = BASE_TS + 10 * HOUR_MS + HOUR_MS // 2
    for _ in range(2):
        bars = klines.load_bars(settings, "1h", BASE_TS, end)
        assert len(bars) == 10
        assert bars[-1].close_time_ms < end
    assert exchange.requests == 1, "the second read comes from the cache"


def test_another_range_does_not_reuse_the_cached_one(exchange, settings):
    ten = klines.load_bars(settings, "1h", BASE_TS, BASE_TS + 10 * HOUR_MS)
    five = klines.load_bars(settings, "1h", BASE_TS + 5 * HOUR_MS, BASE_TS + 10 * HOUR_MS)
    assert (len(ten), len(five)) == (10, 5)
    assert len(funding.load_funding(settings, BASE_TS, BASE_TS + 24 * HOUR_MS)) == 4
    assert len(funding.load_funding(settings, BASE_TS, BASE_TS + 8 * HOUR_MS)) == 2


def test_long_ranges_are_paged_without_gaps_or_duplicates(exchange, settings):
    bars = klines.load_bars(settings, "1h", BASE_TS, BASE_TS + 2_500 * HOUR_MS)
    assert exchange.requests == 3
    assert [bar.open_time_ms for bar in bars] == [BASE_TS + i * HOUR_MS for i in range(2_500)]


def test_a_failed_download_raises_and_is_not_cached(exchange, settings, tmp_path):
    exchange.down = True
    with pytest.raises(RuntimeError, match="failed to download"):
        klines.load_bars(settings, "1h", BASE_TS, BASE_TS + 10 * HOUR_MS)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("cached_rows", [[], [[month_bounds_ms(BASE_TS)[0], 1, 2, 0.5, 1.5]]])
def test_an_empty_or_short_cached_month_is_downloaded_again(
    exchange, settings, tmp_path, cached_rows
):
    path = tmp_path / "intrabar_perp_BTCUSDT_1m_2026-10.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(cached_rows, handle)

    source = IntrabarSource(settings, interval="1h", until_ms=BASE_TS + HOUR_MS - 1)
    assert len(source.minutes(BASE_TS)) == 60
    assert exchange.requests > 0
    assert source.incomplete_months == []

    exchange.requests = 0
    again = IntrabarSource(settings, interval="1h", until_ms=BASE_TS + HOUR_MS - 1)
    assert len(again.minutes(BASE_TS)) == 60
    assert exchange.requests == 0, "the repaired month was cached"


def test_a_month_that_cannot_be_downloaded_is_reported_and_not_cached(exchange, settings, tmp_path):
    exchange.down = True
    source = IntrabarSource(settings, interval="1h", until_ms=BASE_TS + HOUR_MS - 1)
    assert source.minutes(BASE_TS) is None
    assert len(source.incomplete_months) == 1
    assert not list(tmp_path.iterdir())


def test_month_bounds_cross_the_year():
    december = 1_797_000_000_000  # 2026-12-11
    start, end = month_bounds_ms(december)
    assert (start, end) == (1_796_083_200_000, 1_798_761_600_000)
