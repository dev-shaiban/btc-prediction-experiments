"""From price history to forecasts to entry signals.

Nothing from the future may reach a decision.  A forecast for a bar uses the `lookback` bars
ending with that bar.  Its signal is filled at the next bar's open.  The prices that followed
are stored with the forecast for scoring only.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import timedelta

import pandas as pd
from backtest_core.feeds.klines import INTERVAL_MS, Candle
from backtest_core.history import History
from backtest_core.strategy_rules import Candidate

from .config import Settings
from .forecast_cache import ForecastCache, model_fingerprint
from .kronos_model import PRICE_COLUMNS, Forecast, KronosForecaster, ensure_model_files
from .signals import NEUTRAL, Signal, classify


def _frame(bars: Sequence[Candle]) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "timestamps": [bar.open_dt for bar in bars],
            "open": [bar.open for bar in bars],
            "high": [bar.high for bar in bars],
            "low": [bar.low for bar in bars],
            "close": [bar.close for bar in bars],
            "volume": [bar.volume for bar in bars],
        }
    )
    frame["amount"] = frame["volume"] * frame[["open", "high", "low", "close"]].mean(axis=1)
    return frame


def model_input(history: History, index: int, settings: Settings) -> dict:
    """Everything the model is given for one bar: past bars, and the future timestamps."""
    signal = settings.signal
    frame = _frame(history.bars[index - signal.lookback + 1 : index + 1])
    step = timedelta(milliseconds=INTERVAL_MS[history.interval])
    last = history.bars[index]
    return {
        "frame": frame[list(PRICE_COLUMNS)],
        "x_timestamp": frame["timestamps"],
        "y_timestamp": pd.Series(
            [last.open_dt + step * ahead for ahead in range(1, signal.pred_len + 1)]
        ),
        "bar_ms": last.open_time_ms,
    }


def run_forecasts(
    settings: Settings,
    history: History,
    *,
    seed: int | None = None,
    max_bars: int | None = None,
    force: bool = False,
    progress: Callable[[str], None],
) -> list[Forecast]:
    """Forecast every bar that has a full lookback, reusing cached forecasts."""
    signal = settings.signal
    seed = signal.seed if seed is None else seed
    ensure_model_files(settings, progress=progress)
    signature = f"{history.interval}_{model_fingerprint(settings.model_dir)}"
    signature += f"_{signal.fingerprint()}"
    if seed != signal.seed:
        signature += f"_seed{seed}"
    cache = ForecastCache(
        settings.forecast_cache_dir, interval=history.interval, signature=signature
    )
    known = {} if force else cache.load()

    indices = list(range(signal.lookback - 1, len(history.bars)))
    if max_bars:
        indices = indices[-max_bars:]
    todo = [index for index in indices if history.bars[index].open_time_ms not in known]
    progress(f"forecasts: {len(indices) - len(todo)} from cache, {len(todo)} to run")

    if todo:
        forecaster = KronosForecaster(settings)
        for start in range(0, len(todo), settings.batch_size):
            chunk = todo[start : start + settings.batch_size]
            results = forecaster.forecast_batch(
                [model_input(history, index, settings) for index in chunk],
                pred_len=signal.pred_len,
                seed=seed,
                temperature=signal.temperature,
                top_p=signal.top_p,
            )
            for result, index in zip(results, chunk, strict=True):
                following = history.bars[index + 1 : index + 1 + signal.pred_len]
                result.realised_close = [bar.close for bar in following]
            cache.append(results)
            known.update({result.bar_ms: result for result in results})
            progress(f"forecasts: {start + len(chunk)}/{len(todo)}")
        if forecaster.oom_events:
            progress(f"the GPU ran out of memory {forecaster.oom_events} times; batches were split")
    return [known[history.bars[index].open_time_ms] for index in indices]


def signals_for(
    history: History, forecasts: Sequence[Forecast], settings: Settings
) -> list[Signal]:
    index_of = {bar.open_time_ms: index for index, bar in enumerate(history.bars)}
    return [
        classify(
            index=index_of[forecast.bar_ms],
            forecast=forecast,
            atr_value=history.features.atr_1h[index_of[forecast.bar_ms]],
            k_atr=settings.signal.k_atr,
        )
        for forecast in forecasts
    ]


def entries_from_signals(signals: Sequence[Signal]) -> dict[int, Candidate]:
    """Directional signals as engine entries, sized by the shared risk layer."""
    return {
        signal.index: Candidate(
            direction=signal.label,
            signal_index=signal.index,
            atr=signal.atr_value,
            reason="kronos_mean_forecast",
        )
        for signal in signals
        if signal.label != NEUTRAL
    }


def agreement_entries(
    kronos: dict[int, Candidate], donchian: dict[int, Candidate]
) -> dict[int, Candidate]:
    """Only the bars where the model and the rule point the same way."""
    return {
        index: candidate
        for index, candidate in kronos.items()
        if index in donchian and donchian[index].direction == candidate.direction
    }
