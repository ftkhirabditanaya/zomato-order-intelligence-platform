"""M4 Phase2 only: XGBoost 3.0.5 + correctly transformed eval_set + early stopping.

No XGBoost CV/search/M5 tuning, test-set use, artifact, final selection, or
M6/M7/M8. Reuses existing ETA split + `build_features` + fitted preprocessing.
Run root PowerShell: $env:PYTHONPATH='.'; python scripts/partB_eta_xgboost.py
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from src.features import infer_feature_types, make_eta_pipeline, make_eta_validation_split, split_xy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data"
RANDOM_STATE = 42
ETA_TARGET = "delivery_time_min"

XGBOOST_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 4,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "min_child_weight": 1.0,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "gamma": 0.0,
    "tree_method": "hist",
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "random_state": RANDOM_STATE,
    "early_stopping_rounds": 25,
    "n_jobs": 1,
}


def rmse(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _md_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def make_xgboost_regressor() -> XGBRegressor:
    """Pinned XGBRegressor; early_stopping_rounds constructor, RMSE eval metric; no CV search."""
    return XGBRegressor(**XGBOOST_PARAMS)


def run_xgboost(train: pd.DataFrame) -> dict[str, Any]:
    """Same dev80/val20; dev-only fitted transform; eval_set val; best-iteration predict. No test."""
    if ETA_TARGET not in train.columns:
        raise ValueError("delivery_time_min target required")

    freq_counts = train["restaurant_id"].value_counts().to_dict()  # complete original train only
    eta_train, eta_val = make_eta_validation_split(train)  # reuse exact existing split once
    X_dev, y_dev = split_xy(eta_train)
    X_val, y_val = split_xy(eta_val)
    assert len(X_dev) + len(X_val) == len(train)
    numeric_features, categorical_features = infer_feature_types(X_dev, freq_counts)

    # Build pipeline only to reuse shared first feature transformer + ColumnTransformer + freq.
    pipeline = make_eta_pipeline(
        make_xgboost_regressor(),
        freq_counts,
        numeric_features,
        categorical_features,
        drop_first=False,
        sparse_output=True,
    )
    feature_transformer = pipeline.named_steps["features"]
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    # Fit feature engineering/preprocessing on dev only; transform val; no test; no refit val.
    X_dev_engineered = feature_transformer.transform(X_dev)
    X_val_engineered = feature_transformer.transform(X_val)
    X_dev_transformed = preprocessor.fit_transform(X_dev_engineered, y_dev)
    X_val_transformed = preprocessor.transform(X_val_engineered)
    X_dev_transformed = X_dev_transformed.toarray() if hasattr(X_dev_transformed, "toarray") else X_dev_transformed
    X_val_transformed = X_val_transformed.toarray() if hasattr(X_val_transformed, "toarray") else X_val_transformed
    # XGBoost can accept sparse, but dense verifies exact ordering + finite dimensions; no test.
    X_dev_transformed = np.asarray(X_dev_transformed, dtype=float)
    X_val_transformed = np.asarray(X_val_transformed, dtype=float)
    assert X_dev_transformed.shape[0] == len(X_dev)
    assert X_val_transformed.shape[0] == len(X_val)
    assert X_dev_transformed.shape[1] == X_val_transformed.shape[1]
    assert X_dev_transformed.shape[1] > 0
    assert np.isfinite(X_dev_transformed).all()
    assert np.isfinite(X_val_transformed).all()

    feature_names = np.asarray(preprocessor.get_feature_names_out(), dtype=str)
    assert len(feature_names) == X_dev_transformed.shape[1]
    assert len(feature_names) == X_val_transformed.shape[1]
    assert len(set(feature_names.tolist())) == len(feature_names)
    assert X_dev_transformed.shape[1] + 0 == X_val_transformed.shape[1] + 0

    model.fit(
        X_dev_transformed,
        y_dev.to_numpy(dtype=float),
        eval_set=[(X_val_transformed, y_val.to_numpy(dtype=float))],
        verbose=False,  # suppress printing, not evals_result recording
    )

    evals = model.evals_result()
    assert "validation_0" in evals, "eval_set validation_0 history missing"
    assert "rmse" in evals["validation_0"], "RMSE history missing"
    validation_rmse_history = [float(v) for v in evals["validation_0"]["rmse"]]
    assert len(validation_rmse_history) >= 1
    assert np.isfinite(validation_rmse_history).all()
    n_rounds_run = int(len(validation_rmse_history))
    best_iteration = int(model.best_iteration)
    best_score = float(model.best_score)
    assert 0 <= best_iteration < n_rounds_run, f"invalid best_iteration {best_iteration}"
    assert np.isfinite(best_score)
    assert np.isclose(best_score, validation_rmse_history[best_iteration], rtol=1e-9, atol=1e-9), (
        best_score,
        validation_rmse_history[best_iteration],
    )
    assert np.isclose(best_score, min(validation_rmse_history), rtol=1e-9, atol=1e-9)

    best_tree_count = best_iteration + 1
    iteration_range = (0, best_tree_count)
    # Default XGBoost predict uses best_iteration when early stopping; explicit range verifies it.
    val_pred_default = model.predict(X_val_transformed)
    val_pred = model.predict(X_val_transformed, iteration_range=iteration_range)
    train_pred = model.predict(X_dev_transformed, iteration_range=iteration_range)
    np.testing.assert_allclose(val_pred_default, val_pred, atol=1e-10, rtol=1e-10)
    assert len(train_pred) == len(X_dev)
    assert len(val_pred) == len(X_val)
    assert np.isfinite(train_pred).all(), "non-finite training predictions"
    assert np.isfinite(val_pred).all(), "non-finite validation predictions"

    # If any trees were added after best, explicit best range differs from full range generally;
    # when best==last round, best range == full range. Never silently require early triggered.
    val_pred_full = model.predict(X_val_transformed, iteration_range=(0, n_rounds_run))
    if best_iteration < n_rounds_run - 1:
        assert not np.allclose(val_pred, val_pred_full), "predictions include post-best trees unexpectedly"

    metrics = {
        "training_rmse": rmse(y_dev, train_pred),
        "validation_rmse": rmse(y_val, val_pred),
        "training_r2": float(r2_score(y_dev, train_pred)),
        "validation_r2": float(r2_score(y_val, val_pred)),
        "validation_mae": float(mean_absolute_error(y_val, val_pred)),
    }
    stopped_early = n_rounds_run < int(model.n_estimators)
    output = {
        "model": model,
        "preprocessor": preprocessor,
        "feature_transformer": feature_transformer,
        "metrics": metrics,
        "feature_names": feature_names,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "n_transformed_features": int(len(feature_names)),
        "n_dev": int(len(X_dev)),
        "n_val": int(len(X_val)),
        "X_dev": X_dev,
        "X_val": X_val,
        "y_dev": y_dev,
        "y_val": y_val,
        "X_dev_transformed": X_dev_transformed,
        "X_val_transformed": X_val_transformed,
        "freq_counts": freq_counts,
        "best_iteration": best_iteration,
        "best_score": best_score,
        "best_validation_rmse": best_score,
        "validation_rmse_history": validation_rmse_history,
        "n_rounds_run": n_rounds_run,
        "n_estimators": int(model.n_estimators),
        "stopped_early": stopped_early,
        "early_stopping_rounds": int(model.early_stopping_rounds),
        "iteration_range": iteration_range,
        "prediction_uses_best_iteration": True,
        "eval_set": "X_val_transformed+y_val only; no test",
    }
    return output


def main() -> None:
    np.random.seed(RANDOM_STATE)
    train = pd.read_csv(DATA / "train.csv")
    result = run_xgboost(train)
    metrics = result["metrics"]
    history = result["validation_rmse_history"]

    print("M4 PHASE2 XGBOOST ONLY; no RF changes; no test; no tuning; no artifact; no M5+; no final selection")
    print("xgboost_version", __import__("xgboost").__version__)
    print("original train", len(train), "ETA dev", result["n_dev"], "ETA validation", result["n_val"])
    print("shared split/freq/build_features; preprocessing dev-only; val transformed; eval_set val; no test; no CV search")
    print("XGBOOST_PARAMS", XGBOOST_PARAMS)
    print("n_transformed_features", result["n_transformed_features"])
    print("feature ordering consistent; no NaN/inf; no target/leakage")

    print("\nXGBOOST ACTUAL METRICS")
    print(
        _md_table(
            ["Training RMSE", "Validation RMSE", "Training R2", "Validation R2", "Validation MAE", "Best iteration", "Best score", "Rounds run", "Stopped early"],
            [
                [
                    metrics["training_rmse"],
                    metrics["validation_rmse"],
                    metrics["training_r2"],
                    metrics["validation_r2"],
                    metrics["validation_mae"],
                    result["best_iteration"],
                    result["best_score"],
                    result["n_rounds_run"],
                    result["stopped_early"],
                ]
            ],
        )
    )
    print("best_score", result["best_score"], "validation_rmse_at_best", history[result["best_iteration"]], "min_history", min(history))
    print("best_iteration", result["best_iteration"], "zero_based; best_tree_count", result["best_iteration"] + 1, "n_estimators_cap", result["n_estimators"])
    print("early_stopping_rounds", result["early_stopping_rounds"], "eval_metric=rmse; verbose=False doesn't disable history")
    print("prediction_uses_best_iteration", result["prediction_uses_best_iteration"], "iteration_range", result["iteration_range"])
    print("validation_rmse_history", history)
    print("business: lower RMSE/MAE + generalisation + segment reliability; no final deploy; XGBoost comparison not test")
    print("M4 PHASE2 VERIFIED")


if __name__ == "__main__":
    main()
