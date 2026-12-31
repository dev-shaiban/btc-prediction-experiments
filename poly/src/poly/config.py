"""Configuration: everything tunable, sourced from the environment.

Values come from `.env` in the project root, then the real environment, which
wins.  The TypeSafe SDK reads TYPESAFE_API_KEY itself; nothing here logs or
echoes a key.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REGIME_LABELS = ("NORMAL", "SESSION_BOUNDARY", "EVENT", "VOL_SPIKE")
POLICIES = ("none", "soft_raise", "hard_skip")

# Measured on 840 backtest windows: the push question is answered "essentially no,
# always" -- median 0.12, 75th percentile 0.15, maximum 0.34, and it never once
# exceeded 0.55.  A gate set at 0.55 is therefore a kill switch rather than a filter,
# which is why the default sits at the top of the observed distribution: it fires only
# on the model's most extreme claims.  This is provisional -- five windows of 840
# cleared 0.30, so the threshold cannot be validated on this sample.
DEFAULT_QUALITY_MIN = 0.30

# Measured: NORMAL windows were called correctly 53.6% of the time against 45.5% for
# SESSION_BOUNDARY windows, so boundaries are the one regime with evidence of being
# harder.  It is a soft raise rather than a hard skip because n = 55 is small, and
# skipping a window class removes the cases where the crowd might misprice most.
DEFAULT_REGIME_POLICY = {
    "NORMAL": "none",
    "SESSION_BOUNDARY": "soft_raise",
    "EVENT": "none",
    "VOL_SPIKE": "none",
}
DEFAULT_REGIME_MULTIPLIER = {
    "NORMAL": 1.0,
    "SESSION_BOUNDARY": 1.5,
    "EVENT": 1.0,
    "VOL_SPIKE": 1.0,
}


def _str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None or value.strip() == "" else value.strip()


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    symbol: str
    # signal thresholds
    p_min: float
    quality_min: float
    edge_min: float
    spread_max: float
    deadzone_bps: float
    deadzone_min_elapsed_s: int
    # hard execution floors, never relaxed by regime policy
    floor_spread_max: float
    floor_depth_min_usd: float
    floor_freshness_s: float
    # regime
    cooldown_windows: int
    latch_on_z: float
    latch_clear_z: float
    latch_clear_enabled: bool
    shock_floor_bps: float
    session_lead_min: int
    session_linger_min: int
    regime_policy: dict[str, str]
    regime_multiplier: dict[str, float]
    # runtime
    http_timeout_s: float
    jev_timeout_s: float
    max_venue_skew_ms: int
    journal_path: Path
    journal_full_state: bool
    events_path: Path


def load_settings(env_file: Path | None = None) -> Settings:
    """Read settings.  Call once per process; the loop reuses the result."""
    load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)

    regime_policy = {
        label: _str(f"REGIME_POLICY_{label}", DEFAULT_REGIME_POLICY[label])
        for label in REGIME_LABELS
    }
    for label, policy in regime_policy.items():
        if policy not in POLICIES:
            raise ValueError(
                f"REGIME_POLICY_{label} must be one of {POLICIES}, got {policy!r}"
            )

    journal = Path(_str("JOURNAL_PATH", "signals.jsonl"))
    events = Path(_str("EVENTS_PATH", "events.yaml"))

    return Settings(
        symbol=_str("SYMBOL", "BTCUSDT"),
        p_min=_float("SIGNAL_P_MIN", 0.65),
        quality_min=_float("SIGNAL_QUALITY_MIN", DEFAULT_QUALITY_MIN),
        edge_min=_float("SIGNAL_EDGE_MIN", 0.04),
        spread_max=_float("SIGNAL_SPREAD_MAX", 0.03),
        deadzone_bps=_float("SIGNAL_DEADZONE_BPS", 1.0),
        deadzone_min_elapsed_s=_int("SIGNAL_DEADZONE_MIN_ELAPSED_S", 60),
        floor_spread_max=_float("FLOOR_SPREAD_MAX", 0.05),
        floor_depth_min_usd=_float("FLOOR_DEPTH_MIN_USD", 200.0),
        floor_freshness_s=_float("FLOOR_FRESHNESS_S", 60.0),
        cooldown_windows=_int("REGIME_COOLDOWN_WINDOWS", 2),
        latch_on_z=_float("REGIME_LATCH_ON_Z", 2.5),
        latch_clear_z=_float("REGIME_LATCH_CLEAR_Z", 1.2),
        latch_clear_enabled=_bool("REGIME_LATCH_CLEAR_ENABLED", False),
        shock_floor_bps=_float("REGIME_SHOCK_FLOOR_BPS", 5.0),
        session_lead_min=_int("REGIME_SESSION_LEAD_MIN", 10),
        session_linger_min=_int("REGIME_SESSION_LINGER_MIN", 15),
        regime_policy=regime_policy,
        regime_multiplier={
            label: _float(f"REGIME_MULT_{label}", DEFAULT_REGIME_MULTIPLIER[label])
            for label in REGIME_LABELS
        },
        http_timeout_s=_float("HTTP_TIMEOUT_S", 3.0),
        jev_timeout_s=_float("JEV_TIMEOUT_S", 20.0),
        max_venue_skew_ms=_int("MAX_VENUE_SKEW_MS", 1500),
        journal_path=journal if journal.is_absolute() else PROJECT_ROOT / journal,
        journal_full_state=_bool("JOURNAL_FULL_STATE", True),
        events_path=events if events.is_absolute() else PROJECT_ROOT / events,
    )
