"""Part E Task 3 release gates.

Three reusable gates (data quality, model quality, output contract) return
pass/fail with reasons. The script exits non-zero when any gate fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

# Ensure repository root is importable when run as `python mlops/pipeline_gates.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import ETA_TARGET, build_features, infer_feature_types, split_xy

DEFAULT_TRAIN_CSV = PROJECT_ROOT / "data" / "train.csv"
DEFAULT_TEST_CSV = PROJECT_ROOT / "data" / "test.csv"
DEFAULT_ETA_MODEL = PROJECT_ROOT / "models" / "eta_pipeline.joblib"
DEFAULT_CANCEL_MODEL = PROJECT_ROOT / "models" / "cancel_pipeline.joblib"
DEFAULT_CANCEL_THRESHOLD = PROJECT_ROOT / "models" / "cancel_threshold.json"

# Expected contract derived from saved Part B artifacts / feature schema.
EXPECTED_RAW_MODEL_FEATURE_COUNT = 20  # 15 numeric + 5 categorical model inputs
EXPECTED_TRANSFORMED_FEATURE_COUNT = 32  # one-hot encoded columns expected by saved pipelines
ETA_MIN_IMPROVEMENT_OVER_BASELINE = 0.30
CANCEL_MIN_PR_AUC_MULTIPLIER = 2.0
DEFAULT_MIN_MINORITY_SHARE = 0.05
RANDOM_SEED = 42
MINORITY_SHARE_NOTE = (
    "The 5% minority-share threshold is configurable and relaxed for a naturally rare event "
    "because cancellation is uncommon (~6.5% in this dataset), so a fixed 5% floor catches "
    "degenerate collapse while allowing calibrated lower thresholds when justified by domain rarity."
)


@dataclass
class GateResult:
    name: str
    passed: bool
    reasons: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "reasons": self.reasons,
            "details": self.details,
        }


def _load_threshold(path: Path = DEFAULT_CANCEL_THRESHOLD) -> float:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return float(payload["threshold"])


def _expected_raw_feature_lists(train_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric, categorical = infer_feature_types(train_df, train_df["restaurant_id"].value_counts().to_dict())
    return numeric, categorical


def _engineered_model_frame(df: pd.DataFrame, freq_counts: dict[Any, int]) -> pd.DataFrame:
    X, _y = split_xy(df.assign(**{ETA_TARGET: df[ETA_TARGET]}))
    engineered = build_features(X, freq_counts=freq_counts)
    numeric, categorical = infer_feature_types(df, freq_counts)
    model_cols = numeric + categorical
    missing = [c for c in model_cols if c not in engineered.columns]
    if missing:
        raise ValueError(f"Engineered features missing expected model columns: {missing}")
    return engineered[model_cols].copy()


def run_data_quality_gate(
    train_csv: Path | str = DEFAULT_TRAIN_CSV,
    *,
    eta_model_path: Path | str = DEFAULT_ETA_MODEL,
    min_minority_share: float = DEFAULT_MIN_MINORITY_SHARE,
    expected_raw_feature_count: int = EXPECTED_RAW_MODEL_FEATURE_COUNT,
    expected_transformed_feature_count: int = EXPECTED_TRANSFORMED_FEATURE_COUNT,
) -> GateResult:
    """Data-quality gate on training data used by the saved pipeline."""
    train_csv = Path(train_csv)
    eta_model_path = Path(eta_model_path)
    reasons: list[str] = []
    details: dict[str, Any] = {
        "train_csv": str(train_csv),
        "min_minority_share": float(min_minority_share),
        "expected_raw_feature_count": int(expected_raw_feature_count),
        "expected_transformed_feature_count": int(expected_transformed_feature_count),
    }

    if not train_csv.exists():
        return GateResult("data_quality", False, [f"FAIL: training CSV not found: {train_csv}"], details)

    df = pd.read_csv(train_csv)
    details["row_count"] = int(len(df))
    details["column_count"] = int(len(df.columns))

    # Binary cancelled target.
    if "cancelled" not in df.columns:
        reasons.append("FAIL: cancelled target column is missing")
    else:
        cancel_values = pd.Series(df["cancelled"].dropna().unique())
        # Accept numeric/bool 0/1 representations.
        normalized = sorted({int(v) for v in cancel_values.tolist()})
        details["cancelled_unique_values"] = normalized
        is_binary = normalized in ([0, 1], [0], [1])
        if not is_binary:
            reasons.append(f"FAIL: cancelled target is not binary 0/1; observed values={normalized}")
        else:
            reasons.append(f"PASS: cancelled target is binary with values {normalized}")

        positive_share = float((df["cancelled"] == 1).mean())
        negative_share = float((df["cancelled"] == 0).mean())
        minority_share = float(min(positive_share, negative_share))
        details["positive_share"] = positive_share
        details["negative_share"] = negative_share
        details["minority_share"] = minority_share
        if minority_share < float(min_minority_share):
            reasons.append(
                "FAIL: minority-class share "
                f"{minority_share:.6f} is below configured minimum {float(min_minority_share):.6f}"
            )
        else:
            reasons.append(
                "PASS: minority-class share "
                f"{minority_share:.6f} meets configured minimum {float(min_minority_share):.6f}"
            )

    # Feature count and imputation check use the real saved pipeline contract.
    try:
        eta_pipeline = joblib.load(eta_model_path)
        freq_counts = df["restaurant_id"].value_counts().to_dict() if "restaurant_id" in df.columns else {}
        X = df.copy()
        if ETA_TARGET not in X.columns:
            # Data gate still needs ETA target presence for split/build_features contract.
            reasons.append(f"FAIL: required ETA target column '{ETA_TARGET}' is missing")
            engineered_model = None
            transformed = None
        else:
            X_model, _y = split_xy(X)
            engineered = build_features(X_model, freq_counts=freq_counts)
            numeric, categorical = infer_feature_types(df, freq_counts)
            model_cols = numeric + categorical
            details["numeric_feature_count"] = len(numeric)
            details["categorical_feature_count"] = len(categorical)
            details["raw_model_feature_count"] = len(model_cols)
            engineered_model = engineered[model_cols].copy()

            if len(model_cols) != int(expected_raw_feature_count):
                reasons.append(
                    "FAIL: raw model feature count "
                    f"{len(model_cols)} != expected {int(expected_raw_feature_count)}"
                )
            else:
                reasons.append(
                    f"PASS: raw model feature count is exactly {int(expected_raw_feature_count)}"
                )

            # Constant feature check on model-input features (catches deliberate bad copy).
            constant_cols = [c for c in model_cols if engineered_model[c].nunique(dropna=False) <= 1]
            details["constant_model_features"] = constant_cols
            if constant_cols:
                reasons.append(f"FAIL: constant model feature(s) detected: {constant_cols}")
            else:
                reasons.append("PASS: no constant model features detected")

            # No missing values after the pipeline's imputation.
            preprocessor = eta_pipeline.named_steps["preprocessor"]
            transformed = preprocessor.transform(eta_pipeline.named_steps["features"].transform(X_model))
            if hasattr(transformed, "toarray"):
                transformed_arr = transformed.toarray()
            else:
                transformed_arr = np.asarray(transformed)
            details["transformed_feature_count"] = int(transformed_arr.shape[1])
            nan_count = int(np.isnan(transformed_arr).sum())
            details["nan_count_after_imputation"] = nan_count
            if transformed_arr.shape[1] != int(expected_transformed_feature_count):
                reasons.append(
                    "FAIL: transformed feature count "
                    f"{transformed_arr.shape[1]} != expected {int(expected_transformed_feature_count)}"
                )
            else:
                reasons.append(
                    f"PASS: transformed feature count is exactly {int(expected_transformed_feature_count)}"
                )
            if nan_count != 0:
                reasons.append(f"FAIL: found {nan_count} missing/NaN values after pipeline imputation")
            else:
                reasons.append("PASS: no missing/NaN values after pipeline imputation")
    except Exception as exc:  # pragma: no cover - exercised by failing runs/tests
        reasons.append(f"FAIL: data-quality gate could not evaluate pipeline contract: {type(exc).__name__}: {exc}")

    passed = not any(r.startswith("FAIL:") for r in reasons)
    if not reasons:
        reasons.append("FAIL: data-quality gate produced no checks")
        passed = False
    return GateResult("data_quality", passed, reasons, details)

def run_model_gate(
    train_csv: Path | str = DEFAULT_TRAIN_CSV,
    test_csv: Path | str = DEFAULT_TEST_CSV,
    *,
    eta_model_path: Path | str = DEFAULT_ETA_MODEL,
    cancel_model_path: Path | str = DEFAULT_CANCEL_MODEL,
    min_eta_improvement: float = ETA_MIN_IMPROVEMENT_OVER_BASELINE,
    min_pr_auc_multiplier: float = CANCEL_MIN_PR_AUC_MULTIPLIER,
) -> GateResult:
    """Model gate: ETA beats baseline by margin; cancel PR-AUC beats rarity baseline; no NaN probabilities."""
    train_csv = Path(train_csv)
    test_csv = Path(test_csv)
    eta_model_path = Path(eta_model_path)
    cancel_model_path = Path(cancel_model_path)
    reasons: list[str] = []
    details: dict[str, Any] = {
        "train_csv": str(train_csv),
        "test_csv": str(test_csv),
        "min_eta_improvement": float(min_eta_improvement),
        "min_pr_auc_multiplier": float(min_pr_auc_multiplier),
    }

    try:
        train_df = pd.read_csv(train_csv)
        test_df = pd.read_csv(test_csv)
        eta_pipeline = joblib.load(eta_model_path)
        cancel_pipeline = joblib.load(cancel_model_path)

        if ETA_TARGET not in train_df.columns or ETA_TARGET not in test_df.columns:
            reasons.append("FAIL: delivery_time_min target missing from train/test")
        else:
            y_train = pd.to_numeric(train_df[ETA_TARGET], errors="raise").astype(float)
            y_test = pd.to_numeric(test_df[ETA_TARGET], errors="raise").astype(float)
            baseline_pred = np.full(shape=len(y_test), fill_value=float(y_train.mean()), dtype=float)
            baseline_rmse = float(np.sqrt(mean_squared_error(y_test, baseline_pred)))
            eta_pred = np.asarray(eta_pipeline.predict(test_df), dtype=float)
            eta_rmse = float(np.sqrt(mean_squared_error(y_test, eta_pred)))
            improvement = float((baseline_rmse - eta_rmse) / baseline_rmse)
            details.update({
                "eta_baseline_rmse": baseline_rmse,
                "eta_test_rmse": eta_rmse,
                "eta_improvement_fraction": improvement,
                "eta_improvement_percent": improvement * 100.0,
            })
            if improvement < float(min_eta_improvement):
                reasons.append(
                    "FAIL: ETA RMSE improvement "
                    f"{improvement * 100.0:.6f}% is below required {float(min_eta_improvement) * 100.0:.6f}%"
                )
            else:
                reasons.append(
                    "PASS: ETA RMSE improvement "
                    f"{improvement * 100.0:.6f}% >= required {float(min_eta_improvement) * 100.0:.6f}%"
                )

        if "cancelled" not in test_df.columns:
            reasons.append("FAIL: cancelled target missing from test data")
        else:
            y_cancel = pd.to_numeric(test_df["cancelled"], errors="raise").astype(int)
            proba = np.asarray(cancel_pipeline.predict_proba(test_df)[:, 1], dtype=float)
            nan_proba = bool(np.isnan(proba).any())
            positive_rate = float(y_cancel.mean())
            min_pr_auc = float(min_pr_auc_multiplier) * positive_rate
            pr_auc = None
            if not nan_proba:
                pr_auc = float(average_precision_score(y_cancel, proba))
            details.update({
                "cancel_pr_auc": pr_auc,
                "positive_rate": positive_rate,
                "min_pr_auc_required": min_pr_auc,
                "nan_probability_count": int(np.isnan(proba).sum()),
            })
            if nan_proba:
                reasons.append("FAIL: cancel predicted probabilities contain NaN")
            else:
                reasons.append("PASS: cancel predicted probabilities contain no NaN")
                if pr_auc < min_pr_auc:
                    reasons.append(
                        "FAIL: cancel PR-AUC "
                        f"{pr_auc:.6f} is below required {min_pr_auc:.6f} (2x positive rate)"
                    )
                else:
                    reasons.append(
                        "PASS: cancel PR-AUC "
                        f"{pr_auc:.6f} >= required {min_pr_auc:.6f} (2x positive rate)"
                    )
    except Exception as exc:  # pragma: no cover
        reasons.append(f"FAIL: model gate could not evaluate artifacts: {type(exc).__name__}: {exc}")

    passed = not any(r.startswith("FAIL:") for r in reasons)
    if not reasons:
        reasons.append("FAIL: model gate produced no checks")
        passed = False
    return GateResult("model_quality", passed, reasons, details)


def run_output_gate(
    test_csv: Path | str = DEFAULT_TEST_CSV,
    *,
    eta_model_path: Path | str = DEFAULT_ETA_MODEL,
    cancel_model_path: Path | str = DEFAULT_CANCEL_MODEL,
    cancel_threshold_path: Path | str = DEFAULT_CANCEL_THRESHOLD,
) -> GateResult:
    """Output contract gate: cancel labels are 0/1 and ETA predictions are positive."""
    test_csv = Path(test_csv)
    reasons: list[str] = []
    details: dict[str, Any] = {"test_csv": str(test_csv)}

    try:
        test_df = pd.read_csv(test_csv)
        eta_pipeline = joblib.load(Path(eta_model_path))
        cancel_pipeline = joblib.load(Path(cancel_model_path))
        threshold = _load_threshold(Path(cancel_threshold_path))
        details["cancel_threshold"] = float(threshold)

        eta_pred = np.asarray(eta_pipeline.predict(test_df), dtype=float)
        cancel_proba = np.asarray(cancel_pipeline.predict_proba(test_df)[:, 1], dtype=float)
        cancel_labels = (cancel_proba >= float(threshold)).astype(int)

        details["eta_prediction_count"] = int(len(eta_pred))
        details["eta_min_prediction"] = float(np.min(eta_pred))
        details["eta_non_positive_count"] = int(np.sum(eta_pred <= 0))
        details["cancel_label_unique_values"] = sorted({int(v) for v in np.unique(cancel_labels).tolist()})

        invalid_labels = sorted({int(v) for v in np.unique(cancel_labels).tolist() if int(v) not in (0, 1)})
        if invalid_labels:
            reasons.append(f"FAIL: cancel-risk labels contain values outside {{0,1}}: {invalid_labels}")
        else:
            reasons.append("PASS: cancel-risk labels are only 0 or 1")

        if np.any(eta_pred <= 0):
            reasons.append(f"FAIL: ETA predictions contain {int(np.sum(eta_pred <= 0))} non-positive value(s)")
        else:
            reasons.append("PASS: ETA predictions are all positive")
    except Exception as exc:  # pragma: no cover
        reasons.append(f"FAIL: output gate could not evaluate predictions: {type(exc).__name__}: {exc}")

    passed = not any(r.startswith("FAIL:") for r in reasons)
    if not reasons:
        reasons.append("FAIL: output gate produced no checks")
        passed = False
    return GateResult("output_contract", passed, reasons, details)


def run_all_gates(
    *,
    train_csv: Path | str = DEFAULT_TRAIN_CSV,
    test_csv: Path | str = DEFAULT_TEST_CSV,
    eta_model_path: Path | str = DEFAULT_ETA_MODEL,
    cancel_model_path: Path | str = DEFAULT_CANCEL_MODEL,
    cancel_threshold_path: Path | str = DEFAULT_CANCEL_THRESHOLD,
    min_minority_share: float = DEFAULT_MIN_MINORITY_SHARE,
) -> dict[str, Any]:
    """Run all E3 gates and return an overall report."""
    np.random.seed(RANDOM_SEED)
    results = [
        run_data_quality_gate(
            train_csv,
            eta_model_path=eta_model_path,
            min_minority_share=min_minority_share,
        ),
        run_model_gate(
            train_csv,
            test_csv,
            eta_model_path=eta_model_path,
            cancel_model_path=cancel_model_path,
        ),
        run_output_gate(
            test_csv,
            eta_model_path=eta_model_path,
            cancel_model_path=cancel_model_path,
            cancel_threshold_path=cancel_threshold_path,
        ),
    ]
    passed = all(r.passed for r in results)
    return {
        "passed": passed,
        "exit_code": 0 if passed else 1,
        "gates": [r.to_dict() for r in results],
    }


def format_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    overall = "PASS" if report["passed"] else "FAIL"
    lines.append(f"OVERALL: {overall}")
    for gate in report["gates"]:
        status = "PASS" if gate["passed"] else "FAIL"
        lines.append(f"[{status}] {gate['name']}")
        for reason in gate["reasons"]:
            lines.append(f"  - {reason}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Part E release gates.")
    parser.add_argument("--train-csv", default=str(DEFAULT_TRAIN_CSV))
    parser.add_argument("--test-csv", default=str(DEFAULT_TEST_CSV))
    parser.add_argument("--eta-model", default=str(DEFAULT_ETA_MODEL))
    parser.add_argument("--cancel-model", default=str(DEFAULT_CANCEL_MODEL))
    parser.add_argument("--cancel-threshold", default=str(DEFAULT_CANCEL_THRESHOLD))
    parser.add_argument(
        "--min-minority-share",
        type=float,
        default=DEFAULT_MIN_MINORITY_SHARE,
        help="Configurable minority-share threshold (default 0.05).",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON report after text report.")
    args = parser.parse_args(argv)

    report = run_all_gates(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        eta_model_path=args.eta_model,
        cancel_model_path=args.cancel_model,
        cancel_threshold_path=args.cancel_threshold,
        min_minority_share=args.min_minority_share,
    )
    print(format_report(report))
    if args.json:
        print(json.dumps(report, indent=2))
    return int(report["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
