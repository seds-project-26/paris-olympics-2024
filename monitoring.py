# Owner: M1 | Provides: log_inference(...) and log_feedback(...) to W&B without raising.
import atexit
import os
import threading
import time
import uuid
from numbers import Number
from typing import Any

import wandb

from config import WANDB_ENTITY, WANDB_PROJECT

_FLUSH_EVERY = 20
_TABLE_COLUMNS = [
    "inference_id",
    "model",
    "inputs",
    "prediction",
    "confidence",
    "latency_ms",
    "timestamp",
    "feedback",
]

_lock = threading.Lock()
_run: Any = None
_buffer: list[dict[str, Any]] = []
_pred_counts: dict[tuple[str, str], int] = {}


def _is_enabled() -> bool:
    if not os.environ.get("WANDB_API_KEY"):
        return False
    if os.environ.get("WANDB_MODE", "").lower() == "disabled":
        return False
    return True


def _get_run():
    global _run
    if _run is None and _is_enabled():
        init_kwargs: dict[str, Any] = {
            "job_type": "inference",
            "group": "production",
        }
        if WANDB_ENTITY:
            init_kwargs["entity"] = WANDB_ENTITY
        if WANDB_PROJECT:
            init_kwargs["project"] = WANDB_PROJECT
        _run = wandb.init(**init_kwargs)
    return _run


def _flush_locked() -> None:
    if not _buffer:
        return
    run = _get_run()
    if run is None:
        _buffer.clear()
        return

    rows = [
        [
            row["inference_id"],
            row["model"],
            str(row["inputs"]),
            str(row["prediction"]),
            row["confidence"],
            row["latency_ms"],
            row["timestamp"],
            row["feedback"],
        ]
        for row in _buffer
    ]
    log_payload: dict[str, Any] = {
        "inference_log": wandb.Table(columns=_TABLE_COLUMNS, data=rows)
    }

    # Log numeric input features as Histograms for drift inspection in the W&B UI.
    numeric_features: dict[str, list[float]] = {}
    for row in _buffer:
        for feat, val in row["inputs"].items():
            if isinstance(val, Number) and not isinstance(val, bool):
                key = f"{row['model']}/input/{feat}"
                numeric_features.setdefault(key, []).append(float(val))
    for key, values in numeric_features.items():
        log_payload[key] = wandb.Histogram(values)

    run.log(log_payload)
    _buffer.clear()


def _on_exit() -> None:
    try:
        with _lock:
            _flush_locked()
            if _run is not None:
                _run.finish()
    except Exception:
        pass


atexit.register(_on_exit)


def log_inference(
    model: str,
    inputs: dict[str, Any],
    prediction: Any,
    confidence: float | None,
    latency_ms: float,
) -> str:
    """Log one inference call to W&B lazily and return its uuid4 hex inference_id."""
    inference_id = uuid.uuid4().hex
    if not _is_enabled():
        return inference_id

    try:
        with _lock:
            run = _get_run()
            if run is None:
                return inference_id

            pred_key = (model, str(prediction))
            _pred_counts[pred_key] = _pred_counts.get(pred_key, 0) + 1

            scalars: dict[str, Any] = {
                f"{model}/latency_ms": float(latency_ms),
                f"{model}/pred_count/{prediction}": _pred_counts[pred_key],
            }
            if confidence is not None:
                scalars[f"{model}/confidence"] = float(confidence)
            run.log(scalars)

            _buffer.append(
                {
                    "inference_id": inference_id,
                    "model": model,
                    "inputs": dict(inputs),
                    "prediction": prediction,
                    "confidence": confidence,
                    "latency_ms": float(latency_ms),
                    "timestamp": time.time(),
                    "feedback": None,
                }
            )
            if len(_buffer) >= _FLUSH_EVERY:
                _flush_locked()
    except Exception:
        pass

    return inference_id


def log_feedback(model: str, inference_id: str, thumbs_up: bool) -> None:
    """Record user thumbs-up/down feedback for an inference_id without raising."""
    if not _is_enabled():
        return

    try:
        with _lock:
            for row in _buffer:
                if row["inference_id"] == inference_id:
                    row["feedback"] = "up" if thumbs_up else "down"
                    break
            run = _get_run()
            if run is not None:
                run.log({f"{model}/feedback_up": 1.0 if thumbs_up else 0.0})
    except Exception:
        pass
