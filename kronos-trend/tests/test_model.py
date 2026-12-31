"""The model wrapper and its inputs, with torch and Kronos replaced by stubs."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pandas as pd
import pytest
from backtest_core.features import FeatureSeries
from backtest_core.feeds.funding import FundingSchedule
from backtest_core.feeds.klines import Candle
from backtest_core.history import History
from kronos_trend.config import KronosSignal
from kronos_trend.kronos_model import KronosForecaster
from kronos_trend.pipeline import model_input

HOUR_MS = 3_600_000


def _forecaster(fits: int) -> KronosForecaster:
    """A forecaster whose GPU holds at most `fits` windows, predicting each window's close."""

    def predict_batch(*, df_list, **_options):
        if len(df_list) > fits:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return [
            pd.DataFrame(
                {name: [frame["close"].iloc[-1]] * 2 for name in ("open", "high", "low", "close")}
            )
            for frame in df_list
        ]

    forecaster = KronosForecaster.__new__(KronosForecaster)
    forecaster._torch = SimpleNamespace(
        manual_seed=lambda _seed: None,
        inference_mode=nullcontext,
        cuda=SimpleNamespace(empty_cache=lambda: None),
    )
    forecaster.predictor = SimpleNamespace(predict_batch=predict_batch)
    forecaster.oom_events = 0
    return forecaster


def _run(forecaster: KronosForecaster, count: int):
    items = [
        {
            "frame": pd.DataFrame({"close": [float(i)]}),
            "x_timestamp": None,
            "y_timestamp": None,
            "bar_ms": i,
        }
        for i in range(count)
    ]
    return forecaster.forecast_batch(items, pred_len=2, seed=7, temperature=1.0, top_p=0.9)


def test_a_batch_too_big_for_the_gpu_is_split_without_losing_a_bar():
    forecaster = _forecaster(fits=3)
    results = _run(forecaster, 10)
    assert [result.bar_ms for result in results] == list(range(10))
    assert [result.predicted_close[0] for result in results] == list(range(10))
    assert forecaster.oom_events > 0


def test_a_single_window_that_does_not_fit_raises_instead_of_looping():
    with pytest.raises(RuntimeError, match="out of memory"):
        _run(_forecaster(fits=0), 4)


def test_the_model_sees_past_bars_and_future_times_only():
    bars = [
        Candle(i * HOUR_MS, 1.0, 2.0, 0.5, float(i), 3.0, (i + 1) * HOUR_MS - 1) for i in range(20)
    ]
    empty = FeatureSeries([], [], [], [], [], [])
    history = History("1h", bars, [], FundingSchedule([]), empty, {})
    settings = SimpleNamespace(signal=KronosSignal(lookback=5, pred_len=3))
    given = model_input(history, 10, settings)
    assert given["frame"]["close"].tolist() == [6.0, 7.0, 8.0, 9.0, 10.0]
    assert given["bar_ms"] == 10 * HOUR_MS
    ahead = [int(stamp.timestamp() * 1000) for stamp in given["y_timestamp"]]
    assert ahead == [11 * HOUR_MS, 12 * HOUR_MS, 13 * HOUR_MS]
