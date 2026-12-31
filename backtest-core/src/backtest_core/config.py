"""Settings every experiment shares: instrument, costs, risk, and the rule parameters."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path


def env_str(name: str, default: str) -> str:
    return os.environ.get(name, "").strip() or default


def _env_number(name: str, default, cast, kind: str):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be {kind}, got {raw!r}") from exc


def env_float(name: str, default: float) -> float:
    return _env_number(name, default, float, "a number")


def env_int(name: str, default: int) -> int:
    return _env_number(name, default, int, "an integer")


def env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return raw in {"1", "true", "yes", "on"} if raw else default


def env_path(name: str, default: str, root: Path) -> Path:
    """A path from the environment, relative to `root` unless absolute."""
    path = Path(env_str(name, default))
    return path if path.is_absolute() else root / path


@dataclass(frozen=True)
class Instrument:
    name: str
    base_url: str
    klines_path: str
    time_path: str
    taker_bps: float
    maker_bps: float
    pays_funding: bool

    @property
    def klines_url(self) -> str:
        return f"{self.base_url}{self.klines_path}"


PERP = Instrument(
    name="perp",
    base_url="https://fapi.binance.com",
    klines_path="/fapi/v1/klines",
    time_path="/fapi/v1/time",
    taker_bps=4.0,
    maker_bps=2.0,
    pays_funding=True,
)
SPOT = Instrument(
    name="spot",
    base_url="https://api.binance.com",
    klines_path="/api/v3/klines",
    time_path="/api/v3/time",
    taker_bps=10.0,
    maker_bps=10.0,
    pays_funding=False,
)
INSTRUMENTS = {"perp": PERP, "spot": SPOT}


@dataclass(frozen=True)
class Rules:
    """The pre-registered rule set.  Change nothing here without re-running everything.

    The `_1h` and `_4h` names come from the hourly experiment.  On other timeframes they
    mean the trading timeframe and the slower bias timeframe.
    """

    ema_fast_4h: int = 21
    ema_slow_4h: int = 55
    donchian_1h: int = 20
    atr_period: int = 14
    sl_atr: float = 1.5
    tp_atr: float = 3.0
    time_stop_bars: int = 48
    min_atr_pct: float = 0.0015

    @property
    def reward_risk(self) -> float:
        return self.tp_atr / self.sl_atr

    def as_dict(self) -> dict:
        return {**asdict(self), "reward_risk": round(self.reward_risk, 4)}

    def fingerprint(self) -> str:
        """A hash printed next to every result, so a later edit is visible."""
        blob = json.dumps(self.as_dict(), sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True, kw_only=True)
class BacktestSettings:
    instrument: Instrument
    symbol: str
    rules: Rules
    risk_pct: float
    max_leverage: float
    market_slippage_bps: float
    taker_bps: float
    maker_bps: float
    tp_as_maker: bool
    workers: int
    http_timeout_s: float
    data_cache_dir: Path


def shared_settings(root: Path, *, time_stop_bars: int) -> dict:
    """The `BacktestSettings` fields, read from the environment."""
    name = env_str("INSTRUMENT", "perp").lower()
    if name not in INSTRUMENTS:
        raise ValueError(f"INSTRUMENT must be 'perp' or 'spot', got {name!r}")
    instrument = INSTRUMENTS[name]
    rules = Rules(
        ema_fast_4h=env_int("RULE_EMA_FAST_4H", 21),
        ema_slow_4h=env_int("RULE_EMA_SLOW_4H", 55),
        donchian_1h=env_int("RULE_DONCHIAN_1H", 20),
        atr_period=env_int("RULE_ATR_PERIOD", 14),
        sl_atr=env_float("RULE_SL_ATR", 1.5),
        tp_atr=env_float("RULE_TP_ATR", 3.0),
        time_stop_bars=time_stop_bars,
        min_atr_pct=env_float("RULE_MIN_ATR_PCT", 0.0015),
    )
    if rules.ema_fast_4h >= rules.ema_slow_4h:
        raise ValueError("RULE_EMA_FAST_4H must be shorter than RULE_EMA_SLOW_4H")
    return {
        "instrument": instrument,
        "symbol": env_str("SYMBOL", "BTCUSDT"),
        "rules": rules,
        "risk_pct": env_float("RISK_PCT_PER_TRADE", 0.01),
        "max_leverage": env_float("MAX_LEVERAGE", 3.0),
        "market_slippage_bps": env_float("MARKET_SLIPPAGE_BPS", 2.0),
        "taker_bps": env_float("FEE_TAKER_BPS", instrument.taker_bps),
        "maker_bps": env_float("FEE_MAKER_BPS", instrument.maker_bps),
        "tp_as_maker": env_bool("TP_AS_MAKER", True),
        "workers": env_int("MAX_CONCURRENT_WORKERS", 8),
        "http_timeout_s": env_float("HTTP_TIMEOUT_S", 5.0),
        "data_cache_dir": env_path("DATA_CACHE_DIR", "data_cache", root),
    }
