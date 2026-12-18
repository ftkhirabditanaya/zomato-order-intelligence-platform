"""Structured prediction logging and lightweight monitoring for Part E Task 4.

Definitions (used by API/tests/demo):
- Prediction request: one invocation of a prediction-producing endpoint
  (/predict/eta, /predict/cancel-risk, /support/ask). This includes requests
  rejected by FastAPI/Pydantic validation (HTTP 422) before the endpoint handler
  executes, which are counted and logged as safe error records.
- Successful prediction: endpoint produced an actual API response (including a
  guarded refusal/support-unavailable refusal) and a JSON log entry was written.
- Prediction error: request failed validation or the handler raised an exception
  before producing a prediction response; the error counter is incremented and a
  safe JSONL error record is written (prediction/confidence null, no request body).
"""
from __future__ import annotations

import json
import math
import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG_PATH = PROJECT_ROOT / "logs" / "predictions.jsonl"
CANCEL_GAUGE_WINDOW = 100


def utc_now_iso() -> str:
    """ISO 8601 UTC timestamp with millisecond precision."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def percentile(values: list[float], p: float) -> float | None:
    """Linear-interpolation percentile (0-100).

    Returns None for empty input. For a single value returns that value.
    This is deterministic and documented for the verification log.
    """
    if not values:
        return None
    if len(values) == 1:
        return float(values[0])
    if p <= 0:
        return float(min(values))
    if p >= 100:
        return float(max(values))
    ordered = sorted(float(v) for v in values)
    rank = (p / 100.0) * (len(ordered) - 1)
    lower = int(math.floor(rank))
    upper = int(math.ceil(rank))
    if lower == upper:
        return float(ordered[lower])
    weight = rank - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


@dataclass
class PredictionLogEntry:
    timestamp: str
    model_version: str | None
    endpoint: str
    prediction: Any
    confidence: float | None
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "model_version": self.model_version,
            "endpoint": self.endpoint,
            "prediction": self.prediction,
            "confidence": self.confidence,
            "latency_ms": self.latency_ms,
        }


class PredictionMonitor:
    def __init__(self, *, log_path: Path | str = DEFAULT_LOG_PATH, cancel_window: int = CANCEL_GAUGE_WINDOW) -> None:
        self.log_path = Path(log_path)
        self.cancel_window = int(cancel_window)
        self._lock = threading.RLock()
        self._total_prediction_requests = 0
        self._total_prediction_errors = 0
        self._successful_predictions = 0
        self._cancel_flags: deque[int] = deque(maxlen=self.cancel_window)
        self._latencies_ms: list[float] = []

    def reset(self, *, clear_log_file: bool = False) -> None:
        with self._lock:
            self._total_prediction_requests = 0
            self._total_prediction_errors = 0
            self._successful_predictions = 0
            self._cancel_flags.clear()
            self._latencies_ms.clear()
            if clear_log_file and self.log_path.exists():
                self.log_path.unlink()

    @property
    def total_prediction_requests(self) -> int:
        with self._lock:
            return int(self._total_prediction_requests)

    @property
    def total_prediction_errors(self) -> int:
        with self._lock:
            return int(self._total_prediction_errors)

    @property
    def successful_predictions(self) -> int:
        with self._lock:
            return int(self._successful_predictions)

    def record_request_start(self) -> None:
        with self._lock:
            self._total_prediction_requests += 1

    def record_error(self) -> None:
        with self._lock:
            self._total_prediction_errors += 1

    def record_failure(
        self,
        *,
        endpoint: str,
        model_version: str | None = None,
        latency_ms: float,
        prediction: Any = None,
        confidence: float | None = None,
    ) -> dict[str, Any]:
        """Record a failed prediction request as one safe JSONL error record.

        Increments error counter and writes one JSON line. Does not increment
        successful prediction counter and does not affect cancel-flag gauge.
        """
        if latency_ms < 0 or not math.isfinite(float(latency_ms)):
            raise ValueError("latency_ms must be a finite non-negative number")
        entry = PredictionLogEntry(
            timestamp=utc_now_iso(),
            model_version=None if model_version is None else str(model_version),
            endpoint=str(endpoint),
            prediction=prediction,
            confidence=confidence,
            latency_ms=float(latency_ms),
        )
        payload = entry.to_dict()
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()
            self._total_prediction_errors += 1
            self._latencies_ms.append(float(latency_ms))
        return payload

    def record_validation_failure(
        self,
        *,
        endpoint: str,
        latency_ms: float,
        model_version: str | None = None,
    ) -> dict[str, Any]:
        """Count a pre-handler validation failure (HTTP 422) and log one safe record."""
        with self._lock:
            self._total_prediction_requests += 1
        return self.record_failure(
            endpoint=endpoint,
            model_version=model_version,
            latency_ms=latency_ms,
            prediction=None,
            confidence=None,
        )

    def cancel_flagged_share_last_100(self) -> float:
        with self._lock:
            if not self._cancel_flags:
                return 0.0
            return float(sum(self._cancel_flags) / len(self._cancel_flags))

    def latency_summary(self) -> dict[str, float | int | None]:
        with self._lock:
            values = list(self._latencies_ms)
        return {
            "count": len(values),
            "p50_ms": percentile(values, 50),
            "p95_ms": percentile(values, 95),
            "p99_ms": percentile(values, 99),
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            latencies = list(self._latencies_ms)
            cancel_flags = list(self._cancel_flags)
        return {
            "total_prediction_requests": int(self._total_prediction_requests),
            "total_prediction_errors": int(self._total_prediction_errors),
            "successful_predictions": int(self._successful_predictions),
            "cancel_flagged_last_100_count": len(cancel_flags),
            "cancel_flagged_last_100_share": (float(sum(cancel_flags) / len(cancel_flags)) if cancel_flags else 0.0),
            "latency": {
                "count": len(latencies),
                "p50_ms": percentile(latencies, 50),
                "p95_ms": percentile(latencies, 95),
                "p99_ms": percentile(latencies, 99),
            },
        }

    def record_success(
        self,
        *,
        endpoint: str,
        model_version: str | None,
        prediction: Any,
        confidence: float | None,
        latency_ms: float,
        cancel_flag: int | None = None,
    ) -> dict[str, Any]:
        """Append one JSON line and update in-memory metrics atomically."""
        if latency_ms < 0 or not math.isfinite(float(latency_ms)):
            raise ValueError("latency_ms must be a finite non-negative number")
        if confidence is not None:
            conf = float(confidence)
            if not math.isfinite(conf):
                raise ValueError("confidence must be finite when provided")
            confidence = conf
        entry = PredictionLogEntry(
            timestamp=utc_now_iso(),
            model_version=None if model_version is None else str(model_version),
            endpoint=str(endpoint),
            prediction=prediction,
            confidence=confidence,
            latency_ms=float(latency_ms),
        )
        payload = entry.to_dict()
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()
            self._successful_predictions += 1
            self._latencies_ms.append(float(latency_ms))
            if cancel_flag is not None:
                self._cancel_flags.append(int(cancel_flag))
        return payload


_default_monitor = PredictionMonitor()


def get_monitor() -> PredictionMonitor:
    return _default_monitor


def reset_monitor(*, log_path: Path | str | None = None, clear_log_file: bool = False) -> PredictionMonitor:
    monitor = get_monitor()
    if log_path is not None:
        # Replace log path safely under lock via reset+assignment.
        with monitor._lock:
            monitor.log_path = Path(log_path)
    monitor.reset(clear_log_file=clear_log_file)
    return monitor
