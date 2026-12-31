"""The forecast cache: durability, isolation between settings, and torn-write tolerance.

The full hourly run is over two hours of GPU time, and losing it to a crash is the mistake
that was actually made in the sibling project.  These tests pin the properties that prevent
that: append-only writes, resumable reads, a separate file per signal fingerprint, and
tolerance of a half-written final line.
"""

from __future__ import annotations

from pathlib import Path

from kronos_trend.forecast_cache import ForecastCache
from kronos_trend.kronos_model import Forecast


def make_forecast(bar_ms: int, *, anchor: float = 100.0) -> Forecast:
    return Forecast(
        bar_ms=bar_ms,
        anchor_close=anchor,
        predicted_close=[anchor + 1.0] * 24,
        predicted_open=[anchor] * 24,
        predicted_high=[anchor + 2.0] * 24,
        predicted_low=[anchor - 1.0] * 24,
        seed=7,
        latency_ms=12,
        realised_close=[anchor + 0.5] * 24,
    )


def test_roundtrip_preserves_the_forecast(tmp_path: Path):
    cache = ForecastCache(tmp_path, interval="1d", signature="abc")
    original = make_forecast(1000)
    cache.append([original])

    loaded = cache.load()
    assert list(loaded) == [1000]
    restored = loaded[1000]
    assert restored.anchor_close == original.anchor_close
    assert restored.predicted_close == original.predicted_close
    assert restored.realised_close == original.realised_close
    assert restored.seed == original.seed


def test_append_is_incremental_and_resumable(tmp_path: Path):
    cache = ForecastCache(tmp_path, interval="1d", signature="abc")
    cache.append([make_forecast(1), make_forecast(2)])
    assert len(cache.load()) == 2

    # A "restart" sees what was written and only adds the rest.
    resumed = ForecastCache(tmp_path, interval="1d", signature="abc")
    resumed.append([make_forecast(3)])
    assert sorted(resumed.load()) == [1, 2, 3]


def test_a_torn_final_line_does_not_discard_the_rest(tmp_path: Path):
    cache = ForecastCache(tmp_path, interval="1d", signature="abc")
    cache.append([make_forecast(1), make_forecast(2)])
    with cache.path.open("a", encoding="utf-8") as handle:
        handle.write('{"bar_ms": 3, "anchor_clo')  # interrupted mid-write

    loaded = cache.load()
    assert sorted(loaded) == [1, 2], "the complete records must survive a partial write"


def test_different_signatures_never_share_a_file(tmp_path: Path):
    one = ForecastCache(tmp_path, interval="1d", signature="filter_a")
    two = ForecastCache(tmp_path, interval="1d", signature="filter_b")
    one.append([make_forecast(1)])
    two.append([make_forecast(2)])

    assert one.path != two.path
    assert sorted(one.load()) == [1]
    assert sorted(two.load()) == [2]


def test_interval_is_part_of_the_filename(tmp_path: Path):
    daily = ForecastCache(tmp_path, interval="1d", signature="sig")
    hourly = ForecastCache(tmp_path, interval="1h", signature="sig")
    assert daily.path != hourly.path


def test_empty_cache_loads_as_empty(tmp_path: Path):
    cache = ForecastCache(tmp_path / "nested", interval="1d", signature="sig")
    assert cache.load() == {}
    assert (tmp_path / "nested").exists(), "the directory is created on construction"
