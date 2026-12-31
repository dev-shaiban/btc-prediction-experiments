"""Settings for the hourly experiment, read from the environment or `.env`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from backtest_core.config import (
    BacktestSettings,
    env_float,
    env_int,
    env_path,
    shared_settings,
)
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, kw_only=True)
class Settings(BacktestSettings):
    backtest_days: int
    jev_timeout_s: float
    jev_regime_min: float
    jev_thesis_min: float
    jev_conviction_min: float
    journal_path: Path


def load_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings(
        **shared_settings(PROJECT_ROOT, time_stop_bars=env_int("RULE_TIME_STOP_BARS", 48)),
        backtest_days=env_int("BACKTEST_DAYS", 730),
        jev_timeout_s=env_float("JEV_TIMEOUT_S", 25.0),
        jev_regime_min=env_float("JEV_REGIME_MIN", 0.55),
        jev_thesis_min=env_float("JEV_THESIS_MIN", 0.50),
        jev_conviction_min=env_float("JEV_CONVICTION_MIN", 0.55),
        journal_path=env_path("JOURNAL_PATH", "signals.jsonl", PROJECT_ROOT),
    )
