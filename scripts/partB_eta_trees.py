"""M4 Phase1 only: Random Forest + OOB + validation + both importance methods.

No XGBoost, M5 tuning, test-set use, artifact, residual/final analysis. Shared
build_features + preprocessing + ETA split. Random seed42. No plots.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from src.features import infer_feature_types, make_eta_pipeline, make_eta_validation_split, split_xy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data"
RANDOM_STATE = 42
ETA_TARGET = "delivery_time_min"

RANDOM_FOREST_PARAMS = {
    "n_estimators": 100,
    "max_features": "sqrt",
    "max_depth": None,
    "min_samples_leaf": 1,
    "bootstrap": True,
    "oob_score": True,
    "random_state": RANDOM_STATE,
    "n_jobs": 1,
}


def rmse(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _md_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def make_random_forest_pipeline(
    freq_counts: dict[int, int],
    numeric_features: list[str],
    categorical_features: list[str],
) -> Pipeline:
    """Shared raw-row pipeline; first build_features; tree full OHE; no test; no tuning."""
    model = RandomForestRegressor(**RANDOM_FOREST_PARAMS)
    return make_eta_pipeline(
        model,
        freq_counts,
        numeric_features,
        categorical_features,
        drop_first=False,  # full one-hot permitted for trees
        sparse_output=True,
    )


def run_random_forest(train: pd.DataFrame, *, n_repeats: int = 10) -> dict[str, Any]:
    """Fit only dev80; validation20; OOB; val metrics; both importances. No test."""
    if ETA_TARGET not in train.columns:
        raise ValueError("delivery_time_min target required")
    if len(train) < 20:
        raise ValueError("training data too small for 80/20 + OOB verification")

    freq_counts = train["restaurant_id"].value_counts().to_dict()
    eta_train, eta_val = make_eta_validation_split(train)  # reuse exact existing split once
    X_dev, y_dev = split_xy(eta_train)
    X_val, y_val = split_xy(eta_val)
    assert len(X_dev) + len(X_val) == len(train)
    assert len(X_val) == len(y_val)

    numeric_features, categorical_features = infer_feature_types(X_dev, freq_counts)
    pipeline = make_random_forest_pipeline(freq_counts, numeric_features, categorical_features)
    pipeline.fit(X_dev, y_dev)  # preprocessing learned exclusively dev partition

    train_pred = pipeline.predict(X_dev)
    val_pred = pipeline.predict(X_val)
    assert len(train_pred) == len(y_dev)
    assert len(val_pred) == len(y_val)
    assert np.isfinite(train_pred).all(), "non-finite training predictions"
    assert np.isfinite(val_pred).all(), "non-finite validation predictions"

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    feature_names = np.asarray(preprocessor.get_feature_names_out(), dtype=str)
    impurity = np.asarray(model.feature_importances_, dtype=float).ravel()
    assert len(feature_names) == len(impurity), "impurity feature-name alignment"
    assert np.isfinite(impurity).all()
    impurity_top_idx = np.argsort(impurity)[::-1][:5]

    # Transform validation using dev-fitted feature engineering + preprocessing.
    val_engineered = pipeline.named_steps["features"].transform(X_val)
    X_val_transformed = preprocessor.transform(val_engineered)
    perm = permutation_importance(
        model,
        X_val_transformed,
        y_val,
        scoring="neg_root_mean_squared_error",
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    perm_mean = np.asarray(perm.importances_mean, dtype=float)
    perm_std = np.asarray(perm.importances_std, dtype=float)
    assert len(perm_mean) == len(feature_names), "permutation feature-name alignment"
    assert np.isfinite(perm_mean).all()
    perm_top_idx = np.argsort(perm_mean)[::-1][:5]

    metrics = {
        "training_rmse": rmse(y_dev, train_pred),
        "validation_rmse": rmse(y_val, val_pred),
        "training_r2": float(r2_score(y_dev, train_pred)),
        "validation_r2": float(r2_score(y_val, val_pred)),
        "validation_mae": float(mean_absolute_error(y_val, val_pred)),
        "oob_r2": float(model.oob_score_),
    }
    output = {
        "model": pipeline,
        "metrics": metrics,
        "feature_names": feature_names,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "n_transformed_features": int(len(feature_names)),
        "impurity_top5": [
            {"feature": str(feature_names[i]), "importance": float(impurity[i])} for i in impurity_top_idx
        ],
        "permutation_top5": [
            {
                "feature": str(feature_names[i]),
                "importance_mean": float(perm_mean[i]),
                "importance_std": float(perm_std[i]),
            }
            for i in perm_top_idx
        ],
        "n_dev": int(len(X_dev)),
        "n_val": int(len(X_val)),
        "X_dev": X_dev,
        "X_val": X_val,
        "y_dev": y_dev,
        "y_val": y_val,
        "freq_counts": freq_counts,
    }
    return output


def main() -> None:
    np.random.seed(RANDOM_STATE)
    train = pd.read_csv(DATA / "train.csv")
    # Never read data/test.csv in M4 Phase1.
    result = run_random_forest(train)
    metrics = result["metrics"]

    print("M4 PHASE1 RANDOM FOREST ONLY; no XGBoost; no test; no tuning; no artifact; no M5+")
    print("original train rows", len(train), "ETA dev", result["n_dev"], "ETA validation", result["n_val"])
    print("freq_counts complete original train only; shared make_eta_validation_split random_state42; test untouched")
    print("numeric", len(result["numeric_features"]), "categorical", len(result["categorical_features"]), "transformed", result["n_transformed_features"])
    print("preprocessing dev-only; build_features first; tree full OHE drop=None; unknown ignore; prep/rider keep; leakage excluded")
    print("RANDOM_FOREST_PARAMS", RANDOM_FOREST_PARAMS)

    print("\nRANDOM FOREST ACTUAL METRICS")
    print(
        _md_table(
            ["Training RMSE", "Validation RMSE", "Training R2", "Validation R2", "Validation MAE", "OOB R2"],
            [[metrics["training_rmse"], metrics["validation_rmse"], metrics["training_r2"], metrics["validation_r2"], metrics["validation_mae"], metrics["oob_r2"]]],
        )
    )
    print("RMSE/MAE minutes; R2 explained variance; OOB bootstrap left-out estimate; no operational claim solely from R2")

    print("\nTOP 5 IMPURITY-BASED FEATURE IMPORTANCE")
    print(_md_table(["Feature", "Importance"], [[r["feature"], r["importance"]] for r in result["impurity_top5"]]))
    print("sum_all_impurity", float(np.asarray(result["model"].named_steps["model"].feature_importances_).sum()))

    print("\nTOP 5 PERMUTATION FEATURE IMPORTANCE ON VALIDATION")
    print(_md_table(["Feature", "Mean decrease score / RMSE", "Std"], [[r["feature"], r["importance_mean"], r["importance_std"]] for r in result["permutation_top5"]]))
    print("scoring=neg_root_mean_squared_error; n_repeats=10; random_state=42; shuffled transformed validation; no causation")
    print("M4 PHASE1 VERIFIED")


if __name__ == "__main__":
    main()
