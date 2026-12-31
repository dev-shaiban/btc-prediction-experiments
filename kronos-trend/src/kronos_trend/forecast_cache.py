"""Forecasts on disk, so that re-analysis never re-runs the model.

A full hourly run is over two hours of GPU time.  Results are appended batch by batch, so an
interrupted run resumes.  The file name carries fingerprints of the weights and of the signal
parameters, so forecasts made under other settings are never reused.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .kronos_model import Forecast


def model_fingerprint(model_dir: Path) -> str:
    with (model_dir / "model.safetensors").open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()[:12]


class ForecastCache:
    """Append-only JSONL keyed by the open time of the bar the forecast was made on."""

    def __init__(self, directory: Path, *, interval: str, signature: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"forecasts_{interval}_{signature}.jsonl"

    def load(self) -> dict[int, Forecast]:
        if not self.path.exists():
            return {}
        out: dict[int, Forecast] = {}
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                    forecast = Forecast.from_dict(payload)
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    # A torn final line from an interrupted write must not poison the rest.
                    continue
                out[forecast.bar_ms] = forecast
        return out

    def append(self, forecasts: list[Forecast]) -> None:
        if not forecasts:
            return
        with self.path.open("a", encoding="utf-8") as handle:
            for forecast in forecasts:
                handle.write(json.dumps(forecast.to_dict()) + "\n")
