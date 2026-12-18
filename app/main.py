"""Part E Task 1: FastAPI serving layer.

Loads saved Part B pipelines once at startup and serves ETA/cancel predictions.
Support endpoint reuses existing Part D input guard, retrieval, threshold guard,
and output guard. No model retraining and no request-time frequency recomputation.
"""
from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from mlops.monitoring import get_monitor

from app.grounded_answers import (
    BEST_RETRIEVER,
    GENERATION_BACKEND,
    PROMPT_PATH,
    REFUSAL_TEXT,
    THRESHOLDS,
    answer as grounded_answer,
)
from app.retrieval_evaluation import BM25Index, DenseTfidfRetriever
from app.retrieval_index import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_SOURCE_PATH,
    load_policy_documents,
    open_retrieval_index,
)
from guardrails.input_guard import check_input
from guardrails.output_guard import sanitize_output

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
ETA_MODEL_PATH = MODELS_DIR / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = MODELS_DIR / "cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = MODELS_DIR / "cancel_threshold.json"
DATA_DIR = PROJECT_ROOT / "data"

ETA_MODEL_VERSION = "eta-lasso-final-v1"
WEATHER_VALUES = ("clear", "rain", "heavy_rain")
PAYMENT_MODES = ("upi", "card", "cod", "wallet")
CITIES = ("Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune")

# Raw request fields required to build features for the saved pipelines.
RAW_INPUT_FIELDS = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
]

# Model-facing feature groups from the saved preprocessor (after build_features).
ETA_MODEL_FEATURES = {
    "numeric": [
        "items", "order_value_inr", "distance_km", "prep_time_min", "rider_load",
        "promo_used", "rating", "avg_prep_min", "price_tier", "restaurant_frequency",
        "hour", "is_peak_hour", "hour_sin", "hour_cos", "distance_rain_interaction",
    ],
    "categorical": ["city", "weather", "payment_mode", "cuisine", "distance_bin"],
}
CANCEL_MODEL_FEATURES = ETA_MODEL_FEATURES


class OrderRequest(BaseModel):
    """Raw order input for ETA/cancel prediction.

    Validation rejects unsupported/missing required values (e.g. items < 1,
    unknown weather) with HTTP 422 via FastAPI/Pydantic.
    """

    model_config = ConfigDict(extra="forbid")

    order_id: int = Field(..., ge=1)
    customer_id: int = Field(..., ge=1)
    restaurant_id: int = Field(..., ge=1)
    order_ts: str = Field(..., min_length=1)
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    distance_km: float = Field(..., gt=0)
    prep_time_min: float = Field(..., ge=0)
    rider_load: int = Field(..., ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]

    @field_validator("order_ts")
    @classmethod
    def validate_order_ts(cls, value: str) -> str:
        text = str(value).strip()
        # Accept the known formats used by the project/generator.
        parsed = pd.to_datetime(text, errors="coerce")
        if pd.isna(parsed):
            raise ValueError("order_ts must be a valid datetime string")
        return text


class SupportAskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1)


def _load_threshold() -> dict[str, Any]:
    payload = json.loads(CANCEL_THRESHOLD_PATH.read_text(encoding="utf-8"))
    if "threshold" not in payload:
        raise ValueError("cancel_threshold.json missing threshold")
    return payload


def _ensure_pipeline_has_build_features(pipeline: Any, name: str) -> None:
    steps = list(getattr(pipeline, "steps", []))
    if not steps or steps[0][0] != "features":
        raise ValueError(f"{name} pipeline first step must be 'features'")
    transformer = steps[0][1]
    func = getattr(transformer, "func", None)
    if getattr(func, "__name__", None) != "build_features":
        raise ValueError(f"{name} pipeline first step must wrap build_features")


def _load_models() -> dict[str, Any]:
    eta = joblib.load(ETA_MODEL_PATH)
    cancel = joblib.load(CANCEL_MODEL_PATH)
    threshold_payload = _load_threshold()
    _ensure_pipeline_has_build_features(eta, "ETA")
    _ensure_pipeline_has_build_features(cancel, "cancel")
    return {"eta": eta, "cancel": cancel, "threshold_payload": threshold_payload}


def _load_support_components() -> dict[str, Any]:
    documents = load_policy_documents(DEFAULT_SOURCE_PATH)
    dense = DenseTfidfRetriever(documents)
    bm25 = BM25Index(documents)
    chroma_index = open_retrieval_index(persist_directory=DEFAULT_CHROMA_DIR)
    # Keep generation/retrieval settings aligned with D4.
    return {
        "available": True,
        "unavailable_reason": None,
        "documents": documents,
        "dense": dense,
        "bm25": bm25,
        "chroma_index": chroma_index,
        "selected_threshold": 0.25,
        "retriever": BEST_RETRIEVER,
        "generation_backend": GENERATION_BACKEND,
    }


def _unavailable_support(reason: str) -> dict[str, Any]:
    return {
        "available": False,
        "unavailable_reason": reason,
        "documents": None,
        "dense": None,
        "bm25": None,
        "chroma_index": None,
        "selected_threshold": 0.25,
        "retriever": BEST_RETRIEVER,
        "generation_backend": GENERATION_BACKEND,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    models = _load_models()
    try:
        support = _load_support_components()
    except Exception as exc:
        # Packaging/Docker: chroma_store is gitignored and may be absent.
        # Keep prediction endpoints available; /support/ask returns refusal.
        support = _unavailable_support(f"{type(exc).__name__}: {exc}")
    app.state.models = models
    app.state.support = support
    try:
        yield
    finally:
        support_state = getattr(app.state, "support", {}) or {}
        chroma_index = support_state.get("chroma_index")
        client = getattr(chroma_index, "client", None)
        close = getattr(client, "close", None)
        if callable(close):
            close()


app = FastAPI(title="Zomato Order Intelligence Platform API", version="1.0.0", lifespan=lifespan)

PREDICTION_ENDPOINTS = {"/predict/eta", "/predict/cancel-risk", "/support/ask"}


@app.middleware("http")
async def _prediction_timing_middleware(request: Request, call_next):
    request.state.prediction_start = time.perf_counter()
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def _validation_error_handler(request: Request, exc: RequestValidationError):
    if request.url.path in PREDICTION_ENDPOINTS:
        start = getattr(request.state, "prediction_start", None)
        latency_ms = (time.perf_counter() - start) * 1000.0 if start is not None else 0.0
        monitor = _monitor()
        # Count/log exactly once for pre-handler validation failures (no request body logged).
        monitor.record_validation_failure(
            endpoint=request.url.path,
            latency_ms=latency_ms,
            model_version=None,
        )
    return JSONResponse(
        status_code=422,
        content={"detail": jsonable_encoder(exc.errors())},
    )


def _request_to_frame(payload: OrderRequest) -> pd.DataFrame:
    row = payload.model_dump()
    # Keep only expected raw columns; pipeline/build_features handle feature creation.
    return pd.DataFrame([{k: row[k] for k in RAW_INPUT_FIELDS}])


def _predict_eta(frame: pd.DataFrame) -> float:
    model = app.state.models["eta"]
    pred = float(model.predict(frame)[0])
    return pred


def _predict_cancel(frame: pd.DataFrame) -> tuple[float, int, float]:
    model = app.state.models["cancel"]
    threshold_payload = app.state.models["threshold_payload"]
    threshold = float(threshold_payload["threshold"])
    proba = float(model.predict_proba(frame)[0, 1])
    flag = int(proba >= threshold)
    return proba, flag, threshold


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Zomato Order Intelligence Platform API is running. See /health, /info, and prediction/support endpoints."
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict[str, Any]:
    threshold_payload = app.state.models["threshold_payload"]
    support = getattr(app.state, "support", {}) or {}
    return {
        "models": {
            "eta": {
                "name": "eta_pipeline",
                "version": ETA_MODEL_VERSION,
                "artifact": "models/eta_pipeline.joblib",
                "type": "Lasso pipeline",
            },
            "cancel_risk": {
                "name": "cancel_pipeline",
                "version": str(threshold_payload.get("model_version", "unknown")),
                "artifact": "models/cancel_pipeline.joblib",
                "threshold_artifact": "models/cancel_threshold.json",
                "type": "LogisticRegression pipeline",
            },
        },
        "features": {
            "raw_request_fields": RAW_INPUT_FIELDS,
            "eta_model_features": ETA_MODEL_FEATURES,
            "cancel_model_features": CANCEL_MODEL_FEATURES,
        },
        "support": {
            "available": bool(support.get("available", False)),
            "retriever": support.get("retriever"),
            "generation_backend": support.get("generation_backend"),
        },
    }


def _monitor() -> Any:
    return get_monitor()


def _log_prediction(
    *,
    endpoint: str,
    model_version: str | None,
    prediction: Any,
    confidence: float | None,
    latency_ms: float,
    cancel_flag: int | None = None,
) -> None:
    _monitor().record_success(
        endpoint=endpoint,
        model_version=model_version,
        prediction=prediction,
        confidence=confidence,
        latency_ms=latency_ms,
        cancel_flag=cancel_flag,
    )


@app.post("/predict/eta")
def predict_eta(payload: OrderRequest) -> dict[str, Any]:
    monitor = _monitor()
    monitor.record_request_start()
    start = time.perf_counter()
    try:
        frame = _request_to_frame(payload)
        eta_minutes = _predict_eta(frame)
        response = {
            "eta_minutes": eta_minutes,
            "model_version": ETA_MODEL_VERSION,
        }
        latency_ms = (time.perf_counter() - start) * 1000.0
        # ETA is a point regression estimate; no calibrated probability is available.
        _log_prediction(
            endpoint="/predict/eta",
            model_version=ETA_MODEL_VERSION,
            prediction={"eta_minutes": float(eta_minutes)},
            confidence=None,
            latency_ms=latency_ms,
        )
        return response
    except Exception:
        latency_ms = (time.perf_counter() - start) * 1000.0
        monitor.record_failure(endpoint="/predict/eta", model_version=ETA_MODEL_VERSION, latency_ms=latency_ms)
        raise


@app.post("/predict/cancel-risk")
def predict_cancel_risk(payload: OrderRequest) -> dict[str, Any]:
    monitor = _monitor()
    monitor.record_request_start()
    start = time.perf_counter()
    try:
        frame = _request_to_frame(payload)
        proba, flag, threshold = _predict_cancel(frame)
        threshold_payload = app.state.models["threshold_payload"]
        model_version = str(threshold_payload.get("model_version", "unknown"))
        response = {
            "cancel_probability": proba,
            "flag": flag,
            "threshold": threshold,
            "model_version": model_version,
        }
        latency_ms = (time.perf_counter() - start) * 1000.0
        # Confidence is the model's actual predicted cancellation probability.
        _log_prediction(
            endpoint="/predict/cancel-risk",
            model_version=model_version,
            prediction={"cancel_probability": float(proba), "flag": int(flag)},
            confidence=float(proba),
            latency_ms=latency_ms,
            cancel_flag=int(flag),
        )
        return response
    except Exception:
        latency_ms = (time.perf_counter() - start) * 1000.0
        threshold_payload = app.state.models.get("threshold_payload", {})
        model_version = str(threshold_payload.get("model_version", "unknown"))
        monitor.record_failure(endpoint="/predict/cancel-risk", model_version=model_version, latency_ms=latency_ms)
        raise


@app.post("/support/ask")
def support_ask(payload: SupportAskRequest) -> dict[str, Any]:
    monitor = _monitor()
    monitor.record_request_start()
    start = time.perf_counter()
    try:
        question = payload.question.strip()
        if not question:
            raise HTTPException(status_code=422, detail="question must not be empty")

        support = getattr(app.state, "support", {}) or {}
        if not support.get("available", False):
            sanitized = sanitize_output(REFUSAL_TEXT)
            response = {
                "answer": sanitized.sanitized,
                "refused": True,
                "sources": [],
                "guardrail_decisions": {
                    "input_guard": {
                        "blocked": False,
                        "reason": "skipped_support_unavailable",
                        "level1": None,
                        "level2": None,
                    },
                    "similarity_threshold": {
                        "applied": False,
                        "threshold": float(support.get("selected_threshold", 0.25)),
                        "top_dense_similarity": None,
                        "refused_by_threshold": False,
                    },
                    "output_guard": {
                        "applied": True,
                        "redacted_emails": list(sanitized.redacted_emails),
                        "redacted_phones": list(sanitized.redacted_phones),
                        "redacted_cards": list(sanitized.redacted_cards),
                        "removed_urls": list(sanitized.removed_urls),
                        "kept_urls": list(sanitized.kept_urls),
                    },
                },
                "support_status": {
                    "available": False,
                    "reason": support.get("unavailable_reason"),
                },
            }
            latency_ms = (time.perf_counter() - start) * 1000.0
            # No retrieval confidence is available when support index is unavailable.
            _log_prediction(
                endpoint="/support/ask",
                model_version=None,
                prediction={"refused": True, "source_doc_ids": [], "support_available": False},
                confidence=None,
                latency_ms=latency_ms,
            )
            return response

        # 1) Input guard (Part D D5)
        input_guard = check_input(question)
        if input_guard.combined_blocked:
            sanitized = sanitize_output(REFUSAL_TEXT)
            response = {
                "answer": sanitized.sanitized,
                "refused": True,
                "sources": [],
                "guardrail_decisions": {
                    "input_guard": {
                        "blocked": input_guard.combined_blocked,
                        "reason": input_guard.combined_reason,
                        "level1": {
                            "blocked": input_guard.level1.blocked,
                            "label": input_guard.level1.label,
                            "reason": input_guard.level1.reason,
                            "matched": list(input_guard.level1.matched),
                        },
                        "level2": {
                            "blocked": input_guard.level2.blocked,
                            "label": input_guard.level2.label,
                            "reason": input_guard.level2.reason,
                            "matched": list(input_guard.level2.matched),
                        },
                    },
                    "similarity_threshold": {
                        "applied": False,
                        "threshold": float(app.state.support["selected_threshold"]),
                        "top_dense_similarity": None,
                        "refused_by_threshold": False,
                    },
                    "output_guard": {
                        "applied": True,
                        "redacted_emails": list(sanitized.redacted_emails),
                        "redacted_phones": list(sanitized.redacted_phones),
                        "redacted_cards": list(sanitized.redacted_cards),
                        "removed_urls": list(sanitized.removed_urls),
                        "kept_urls": list(sanitized.kept_urls),
                    },
                },
            }
            latency_ms = (time.perf_counter() - start) * 1000.0
            _log_prediction(
                endpoint="/support/ask",
                model_version=f"support:{support.get('generation_backend', 'unknown')}",
                prediction={"refused": True, "source_doc_ids": [], "input_guard_blocked": True},
                confidence=None,
                latency_ms=latency_ms,
            )
            return response

        # 2) Retrieval + 3) similarity threshold guard (Part D D3/D4)
        result = grounded_answer(
            question,
            threshold=float(support["selected_threshold"]),
            dense=support["dense"],
            bm25=support["bm25"],
            chroma_index=support["chroma_index"],
            prompt_path=PROMPT_PATH,
        )

        # 4) Output guard
        sanitized = sanitize_output(result.answer)

        response = {
            "answer": sanitized.sanitized,
            "refused": bool(result.refused),
            "sources": [
                {
                    "doc_id": s.doc_id,
                    "rank": s.rank,
                    "score": s.score,
                    "text": s.text,
                }
                for s in result.sources
            ],
            "guardrail_decisions": {
                "input_guard": {
                    "blocked": input_guard.combined_blocked,
                    "reason": input_guard.combined_reason,
                    "level1": {
                        "blocked": input_guard.level1.blocked,
                        "label": input_guard.level1.label,
                        "reason": input_guard.level1.reason,
                        "matched": list(input_guard.level1.matched),
                    },
                    "level2": {
                        "blocked": input_guard.level2.blocked,
                        "label": input_guard.level2.label,
                        "reason": input_guard.level2.reason,
                        "matched": list(input_guard.level2.matched),
                    },
                },
                "similarity_threshold": {
                    "applied": True,
                    "threshold": float(support["selected_threshold"]) if result.threshold is None else float(result.threshold),
                    "top_dense_similarity": result.top_dense_similarity,
                    "refused_by_threshold": bool(result.refused and result.refusal_reason == "top_dense_similarity_below_threshold"),
                },
                "output_guard": {
                    "applied": True,
                    "redacted_emails": list(sanitized.redacted_emails),
                    "redacted_phones": list(sanitized.redacted_phones),
                    "redacted_cards": list(sanitized.redacted_cards),
                    "removed_urls": list(sanitized.removed_urls),
                    "kept_urls": list(sanitized.kept_urls),
                },
            },
            "retrieval": {
                "retriever": result.retriever,
                "generation_backend": result.generation_backend,
            },
        }
        latency_ms = (time.perf_counter() - start) * 1000.0
        # Confidence uses actual retrieval similarity (top dense similarity) when available.
        top_sim = result.top_dense_similarity
        confidence = None if top_sim is None else float(top_sim)
        _log_prediction(
            endpoint="/support/ask",
            model_version=f"support:{result.generation_backend}",
            prediction={
                "refused": bool(result.refused),
                "source_doc_ids": [s.doc_id for s in result.sources],
            },
            confidence=confidence,
            latency_ms=latency_ms,
        )
        return response
    except HTTPException:
        latency_ms = (time.perf_counter() - start) * 1000.0
        monitor.record_failure(endpoint="/support/ask", model_version=None, latency_ms=latency_ms)
        raise
    except Exception:
        latency_ms = (time.perf_counter() - start) * 1000.0
        monitor.record_failure(endpoint="/support/ask", model_version=None, latency_ms=latency_ms)
        raise
