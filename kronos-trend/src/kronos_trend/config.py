"""Settings for the Kronos experiment, read from the environment or `.env`."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from backtest_core.config import (
    BacktestSettings,
    env_float,
    env_int,
    env_path,
    env_str,
    shared_settings,
)
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class KronosSignal:
    """The pre-registered mapping from a forecast to a trade direction.

        r_pred    = mean(predicted closes over the horizon) / current close - 1
        threshold = k_atr * ATR / current close
        LONG if r_pred >= threshold, SHORT if r_pred <= -threshold, else no trade

    The mean rather than the last step, because a single sampled endpoint is the noisiest
    number the model produces.  `fingerprint()` names the forecast cache, so changing any
    field starts a new one.
    """

    lookback: int = 400
    pred_len: int = 24
    k_atr: float = 0.5
    time_stop_bars: int = 24
    seed: int = 7
    temperature: float = 1.0
    top_p: float = 0.9
    max_context: int = 512

    def fingerprint(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True, kw_only=True)
class Settings(BacktestSettings):
    signal: KronosSignal
    forecast_cache_dir: Path
    model_dir: Path
    tokenizer_dir: Path
    batch_size: int
    device: str


def load_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    signal = KronosSignal(
        lookback=env_int("KRONOS_LOOKBACK", 400),
        pred_len=env_int("KRONOS_PRED_LEN", 24),
        k_atr=env_float("KRONOS_K_ATR", 0.5),
        time_stop_bars=env_int("KRONOS_TIME_STOP_BARS", 24),
        seed=env_int("KRONOS_SEED", 7),
        temperature=env_float("KRONOS_TEMPERATURE", 1.0),
        top_p=env_float("KRONOS_TOP_P", 0.9),
        max_context=env_int("KRONOS_MAX_CONTEXT", 512),
    )
    return Settings(
        **shared_settings(PROJECT_ROOT, time_stop_bars=signal.time_stop_bars),
        signal=signal,
        forecast_cache_dir=env_path("FORECAST_CACHE_DIR", "data_cache/forecasts", PROJECT_ROOT),
        model_dir=env_path("KRONOS_MODEL_DIR", "models/Kronos-base", PROJECT_ROOT),
        tokenizer_dir=env_path(
            "KRONOS_TOKENIZER_DIR", "models/Kronos-Tokenizer-base", PROJECT_ROOT
        ),
        batch_size=env_int("KRONOS_BATCH_SIZE", 32),
        device=env_str("KRONOS_DEVICE", "cuda:0"),
    )
