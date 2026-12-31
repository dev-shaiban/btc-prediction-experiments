"""Loading and running Kronos, with two fixes that make it usable in a backtest.

**Dropout.**  The library never switches the model to eval mode, and Kronos-base ships with
20% dropout, so every forecast would be disturbed by noise unrelated to the market.

**Seeding.**  Forecasts are sampled, and the library has no seed argument, so the global torch
seed is set before every batch.  A forecast is therefore repeatable for the same seed and the
same batch.  It also means every batch uses the same random draws, so sampling noise is
shared between forecasts instead of averaging out.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

from .config import PROJECT_ROOT, Settings

VENDOR_DIR = PROJECT_ROOT / "vendor" / "Kronos"
# The commit of https://github.com/shiyu-coder/Kronos the published results used.
VENDOR_COMMIT = "67b630e67f6a18c9e9be918d9b4337c960db1e9a"
MODEL_REPO = "NeoQuasar/Kronos-base"
TOKENIZER_REPO = "NeoQuasar/Kronos-Tokenizer-base"
WEIGHTS = "model.safetensors"
PRICE_COLUMNS = ("open", "high", "low", "close", "volume", "amount")


def ensure_model_files(settings: Settings, *, progress: Callable[[str], None]) -> None:
    """Download the weights (about 410 MB) and tokenizer (16 MB) if they are not there yet."""
    for repo, directory in (
        (MODEL_REPO, settings.model_dir),
        (TOKENIZER_REPO, settings.tokenizer_dir),
    ):
        if not (directory / WEIGHTS).exists():
            from huggingface_hub import snapshot_download

            progress(f"downloading {repo} to {directory}")
            snapshot_download(repo_id=repo, local_dir=str(directory))


def _import_kronos():
    if not (VENDOR_DIR / "model" / "kronos.py").exists():
        raise RuntimeError(
            f"the Kronos source is missing from {VENDOR_DIR}. Clone "
            f"https://github.com/shiyu-coder/Kronos there and check out {VENDOR_COMMIT}"
        )
    if str(VENDOR_DIR) not in sys.path:
        sys.path.insert(0, str(VENDOR_DIR))
    from model import Kronos, KronosPredictor, KronosTokenizer

    return Kronos, KronosPredictor, KronosTokenizer


@dataclass
class Forecast:
    """One forecast, stored so the audit and the strategy read the same object."""

    bar_ms: int
    anchor_close: float
    predicted_close: list[float]
    predicted_open: list[float]
    predicted_high: list[float]
    predicted_low: list[float]
    seed: int
    latency_ms: int = 0
    # Filled in later from actual data, never by the model.
    realised_close: list[float] = field(default_factory=list)

    @property
    def mean_predicted_return(self) -> float:
        """Mean predicted close over the horizon, relative to the anchor.

        The mean rather than the final step: a single sampled endpoint is the noisiest
        quantity the model produces, and the pre-registered signal uses this mean.
        """
        if not self.predicted_close or not self.anchor_close:
            return 0.0
        return float(np.mean(self.predicted_close) / self.anchor_close - 1.0)

    @property
    def realised_return(self) -> float | None:
        if not self.realised_close or not self.anchor_close:
            return None
        return float(np.mean(self.realised_close) / self.anchor_close - 1.0)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict) -> Forecast:
        return cls(
            bar_ms=int(payload["bar_ms"]),
            anchor_close=float(payload["anchor_close"]),
            predicted_close=[float(v) for v in payload["predicted_close"]],
            predicted_open=[float(v) for v in payload.get("predicted_open", [])],
            predicted_high=[float(v) for v in payload.get("predicted_high", [])],
            predicted_low=[float(v) for v in payload.get("predicted_low", [])],
            seed=int(payload.get("seed", 0)),
            latency_ms=int(payload.get("latency_ms", 0)),
            realised_close=[float(v) for v in payload.get("realised_close", [])],
        )


class KronosForecaster:
    """The Kronos predictor in eval mode, seeded, and splitting batches that do not fit."""

    def __init__(self, settings: Settings) -> None:
        import torch

        kronos, predictor, tokenizer_class = _import_kronos()
        self._torch = torch
        tokenizer = tokenizer_class.from_pretrained(str(settings.tokenizer_dir)).eval()
        model = kronos.from_pretrained(str(settings.model_dir)).eval()
        self.predictor = predictor(
            model, tokenizer, device=settings.device, max_context=settings.signal.max_context
        )
        self.oom_events = 0

    def forecast_batch(
        self,
        items: Sequence[dict],
        *,
        pred_len: int,
        seed: int,
        temperature: float,
        top_p: float,
    ) -> list[Forecast]:
        """One forecast per item, in order.

        If the batch does not fit in GPU memory it is split in half and both halves are run.
        """
        torch = self._torch
        options = {
            "pred_len": pred_len,
            "seed": seed,
            "temperature": temperature,
            "top_p": top_p,
        }
        started = time.perf_counter()
        torch.manual_seed(seed)
        try:
            with torch.inference_mode():
                outputs = self.predictor.predict_batch(
                    df_list=[item["frame"] for item in items],
                    x_timestamp_list=[item["x_timestamp"] for item in items],
                    y_timestamp_list=[item["y_timestamp"] for item in items],
                    pred_len=pred_len,
                    T=temperature,
                    top_p=top_p,
                    sample_count=1,
                    verbose=False,
                )
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or len(items) == 1:
                raise
            outputs = None
        if outputs is None:
            # Outside the except block, so the failed attempt's tensors can be freed.
            self.oom_events += 1
            torch.cuda.empty_cache()
            middle = len(items) // 2
            return self.forecast_batch(items[:middle], **options) + self.forecast_batch(
                items[middle:], **options
            )

        latency_ms = int((time.perf_counter() - started) * 1000 / len(items))
        return [
            Forecast(
                bar_ms=item["bar_ms"],
                anchor_close=float(item["frame"]["close"].iloc[-1]),
                predicted_close=[float(value) for value in out["close"]],
                predicted_open=[float(value) for value in out["open"]],
                predicted_high=[float(value) for value in out["high"]],
                predicted_low=[float(value) for value in out["low"]],
                seed=seed,
                latency_ms=latency_ms,
            )
            for out, item in zip(outputs, items, strict=True)
        ]
