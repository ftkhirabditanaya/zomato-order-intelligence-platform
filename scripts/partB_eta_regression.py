"""Part B Stage 1 Milestone 2: reusable preprocessing + baseline + LR + KNN.

No Milestone 3+ work, no test-set model evaluation, no model artifact. Baseline
test RMSE is reporting-only and never used to select/choose parameters.
Run root: $env:PYTHONPATH='.'; python scripts/partB_eta_regression.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor

from src.features import (
    ETA_TARGET,
    infer_feature_types,
    make_eta_pipeline,
    make_eta_validation_split,
    split_xy,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data"
RANDOM_STATE = 42
K_VALUES = [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]


def rmse(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _md_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def main() -> None:
    np.random.seed(RANDOM_STATE)

    # Original Part A split, NOT imputed Part A files; preserve test untouched.
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    assert ETA_TARGET in train.columns and ETA_TARGET in test.columns

    # freq_counts once from complete original training set; no test/incoming; no target.
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    # ETA validation split defined once here + reusable src.features.make_eta_validation_split.
    eta_train, eta_val = make_eta_validation_split(train)
    X_dev, y_dev = split_xy(eta_train)
    X_val, y_val = split_xy(eta_val)
    assert len(X_dev) + len(X_val) == len(train)

    numeric_features, categorical_features = infer_feature_types(X_dev, freq_counts)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print("MILESTONE 2 ONLY; no Milestone 3+ work")
    print("original train rows", len(train), "ETA dev", len(eta_train), "ETA validation", len(eta_val), "test untouched for model")
    print("freq_counts size", len(freq_counts), "numeric features", len(numeric_features), "categorical", len(categorical_features))
    print("numeric_features", numeric_features)
    print("categorical_features", categorical_features)
    print("numeric imputation median + StandardScaler; categorical most_frequent + OHE unknown ignore; drop_first linear")

    # Baseline: training-set mean; no feature pipeline; no model selection. Test RMSE reporting-only.
    baseline_mean = float(train[ETA_TARGET].mean())
    baseline_val_pred = np.full(len(y_val), baseline_mean)
    baseline_train_mean = float(y_dev.mean())
    baseline_train_pred = np.full(len(y_dev), baseline_train_mean)
    baseline_cv_rmse = float(np.mean([rmse(y_dev.iloc[va], np.full(len(va), float(y_dev.iloc[tr].mean()))) for tr, va in cv.split(X_dev)]))
    baseline_test = test[ETA_TARGET].astype(float).to_numpy()
    baseline_test_pred = np.full(len(test), baseline_mean)
    print("\nBASELINE train-mean", baseline_mean)
    print(_md_table(
        ["baseline", "training RMSE", "validation RMSE", "cross-validation RMSE", "test RMSE reporting-only"],
        [[f"mean={baseline_mean:.6f}", rmse(y_dev, baseline_train_pred), rmse(y_val, baseline_val_pred), baseline_cv_rmse, rmse(baseline_test, baseline_test_pred)]],
    ))

    # Linear Regression.
    linear = make_eta_pipeline(
        LinearRegression(),
        freq_counts,
        numeric_features,
        categorical_features,
        drop_first=True,
        sparse_output=True,
    )
    linear.fit(X_dev, y_dev)
    linear_train_rmse = rmse(y_dev, linear.predict(X_dev))
    linear_val_rmse = rmse(y_val, linear.predict(X_val))
    linear_cv_scores = cross_val_score(linear, X_dev, y_dev, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1)
    linear_cv_rmse = float(-linear_cv_scores.mean())
    linear_cv_std = float(linear_cv_scores.std())
    print("\nLINEAR REGRESSION")
    print(_md_table(["model", "training RMSE", "validation RMSE", "CV RMSE", "CV std", "CV folds"], [["LinearRegression", linear_train_rmse, linear_val_rmse, linear_cv_rmse, linear_cv_std, 5]]))

    feature_names = np.asarray(linear.named_steps["preprocessor"].get_feature_names_out(), dtype=str)
    coefficients = np.asarray(linear.named_steps["model"].coef_, dtype=float).ravel()
    assert len(feature_names) == len(coefficients)
    top3_idx = np.argsort(np.abs(coefficients))[::-1][:3]
    print("\nTOP 3 LINEAR COEFFICIENTS BY ABSOLUTE MAGNITUDE")
    print(_md_table(["feature", "coefficient", "interpretation"], [[feature_names[i], coefficients[i], "holding others constant; minutes effect for numeric; dummy diff vs baseline for one-hot"] for i in top3_idx]))

    # KNN k sweep, scaled pipeline, same 5-fold CV; best k CV only, no test.
    knn_rows: list[list[object]] = []
    knn_results: list[tuple[int, float]] = []
    for k in K_VALUES:
        knn = make_eta_pipeline(KNeighborsRegressor(n_neighbors=k), freq_counts, numeric_features, categorical_features, drop_first=True, sparse_output=True)
        knn.fit(X_dev, y_dev)
        knn_train = rmse(y_dev, knn.predict(X_dev))
        knn_val = rmse(y_val, knn.predict(X_val))
        knn_cv_scores = cross_val_score(knn, X_dev, y_dev, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1)
        knn_cv = float(-knn_cv_scores.mean())
        knn_results.append((k, knn_cv))
        knn_rows.append([k, knn_train, knn_val, knn_cv, float(knn_cv_scores.std())])
    best_k = min(knn_results, key=lambda kv: (kv[1], kv[0]))[0]
    print("\nKNN k TABLE + selected best k by CV only")
    print(_md_table(["k", "training RMSE", "validation RMSE", "Mean CV RMSE", "CV std"], knn_rows))
    print("best_k", best_k, "mean_cv_rmse", dict(knn_results)[best_k])
    print("MILESTONE 2 VERIFIED; no test model evaluation; no model artifact; no Milestone 3+ work")


if __name__ == "__main__":
    main()
