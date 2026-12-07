"""Milestone 3 only: Ridge + Lasso + ElasticNet, train-only CV, full-rank check.

No test-set evaluation/model selection; no Milestone4+ work. Original Part A
train/test split + original train.csv (not train_imputed); no test reads for tuning.
Run root PowerShell: $env:PYTHONPATH='.'; python scripts/partB_eta_regularisation.py
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline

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
SCORING = "neg_root_mean_squared_error"

RIDGE_ALPHAS = np.logspace(-3, 4, 8).tolist()  # 0.001..10000, 8 log-spaced
LASSO_ALPHAS = np.logspace(-4, 1, 8).tolist()  # explicit finite range, investigate convergence
ELASTICNET_ALPHAS = np.logspace(-4, 1, 8).tolist()
ELASTICNET_L1_RATIOS = [0.1, 0.25, 0.5, 0.75, 0.9]


def rmse(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _md_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def make_regularised_pipeline(
    model: LinearRegression | Ridge | Lasso | ElasticNet,
    freq_counts: dict[int, int],
    numeric_features: list[str],
    categorical_features: list[str],
) -> Pipeline:
    """Same shared pipeline + build_features first + ColumnTransformer + regularised model."""
    return make_eta_pipeline(model, freq_counts, numeric_features, categorical_features, drop_first=True, sparse_output=True)


def evaluate_regularised(
    label: str,
    model: Ridge | Lasso | ElasticNet,
    param_grid: dict[str, list[Any]],
    *,
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    freq_counts: dict[int, int],
    numeric_features: list[str],
    categorical_features: list[str],
    cv: KFold,
) -> tuple[dict[str, object], list[str], int]:
    """GridSearchCV training-only; then validation report; return chosen + zero features + warning count."""
    pipeline = make_regularised_pipeline(model, freq_counts, numeric_features, categorical_features)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        search = GridSearchCV(
            pipeline,
            param_grid,
            scoring=SCORING,
            cv=cv,
            n_jobs=1,
            refit=True,
            error_score="raise",
        )
        search.fit(X_dev, y_dev)
    convergence_warnings = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    other_warnings = [w for w in caught if not issubclass(w.category, ConvergenceWarning)]
    for w in other_warnings:
        warnings.warn(str(w.message), w.category, stacklevel=2)

    best_idx = int(search.best_index_)
    mean_cv = float(-search.best_score_)
    cv_std = float(search.cv_results_["std_test_score"][best_idx])  # negative-RMSE std == RMSE std
    train_rmse = rmse(y_dev, search.best_estimator_.predict(X_dev))
    val_rmse = rmse(y_val, search.best_estimator_.predict(X_val))
    best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}

    fitted_model = search.best_estimator_.named_steps["model"]
    coef = np.asarray(fitted_model.coef_, dtype=float).ravel()
    feature_names = np.asarray(search.best_estimator_.named_steps["preprocessor"].get_feature_names_out(), dtype=str)
    assert len(coef) == len(feature_names)
    exactly_zero = coef == 0.0  # actual fitted values; no rounding/artificial zeroing
    zero_features = feature_names[exactly_zero].tolist()
    nonzero_count = int(np.count_nonzero(coef))
    zero_count = int(len(coef) - nonzero_count)

    result: dict[str, object] = {
        "model": label,
        "best_params": best_params,
        "mean_cv_rmse": mean_cv,
        "cv_rmse_std": cv_std,
        "training_rmse": train_rmse,
        "validation_rmse": val_rmse,
        "n_coefficients": int(len(coef)),
        "n_zero": zero_count,
        "n_nonzero": nonzero_count,
        "zero_features": zero_features,
        "search": search,
    }

    print(f"\n{label.upper()}")
    print("param_grid", param_grid)
    print("best_params", best_params)
    print("mean_cv_rmse", mean_cv, "cv_rmse_std", cv_std, "training_rmse", train_rmse, "validation_rmse", val_rmse)
    print("cv_results_top5")
    ranked = sorted(
        [
            {
                "params": {k.replace("model__", ""): v for k, v in p.items()},
                "mean_cv_rmse": float(-s),
                "cv_std": float(sd),
            }
            for p, s, sd in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"], search.cv_results_["std_test_score"])
        ],
        key=lambda r: float(r["mean_cv_rmse"]),
    )[:5]
    print(_md_table(["params", "mean CV RMSE", "CV std"], [[r["params"], r["mean_cv_rmse"], r["cv_std"]] for r in ranked]))
    if convergence_warnings:
        print("CONVERGENCE WARNINGS", len(convergence_warnings))
        for w in convergence_warnings[:10]:
            print("ConvergenceWarning:", str(w.message))
        print("No warnings suppressed; inspect grid/max_iter/tol; no silent convergence claim.")
    else:
        print("CONVERGENCE WARNINGS 0")
    if label == "Lasso":
        print("n_zero_exactly_zero", zero_count, "n_nonzero", nonzero_count)
        print("zero_coefficient_names", zero_features)
    return result, convergence_warnings, len(convergence_warnings)


def full_rank_verification(
    pipeline: Pipeline,
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
) -> dict[str, object]:
    """Dense augmented design matrix rank check; no test/feature selection."""
    engineered = pipeline.named_steps["features"].transform(X_dev)
    transformed = pipeline.named_steps["preprocessor"].transform(engineered)
    X_dense = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    X_dense = np.asarray(X_dense, dtype=float)
    assert np.isfinite(X_dense).all(), "non-finite transformed design matrix"
    augmented = np.column_stack([np.ones(len(X_dense)), X_dense])
    calculated_rank = int(np.linalg.matrix_rank(augmented))
    expected_rank = int(X_dense.shape[1] + 1)
    result = {
        "n_transformed_features": int(X_dense.shape[1]),
        "X_shape": X_dense.shape,
        "X_augmented_shape": augmented.shape,
        "calculated_rank": calculated_rank,
        "expected_rank": expected_rank,
        "full_rank": calculated_rank == expected_rank,
        "deficiency": expected_rank - calculated_rank,
        "n_rows": int(X_dense.shape[0]),
    }
    print("\nFULL RANK VERIFICATION")
    print(result)
    print(
        _md_table(
            ["item", "value"],
            [
                ["number transformed features", X_dense.shape[1]],
                ["X dimensions", f"{X_dense.shape[0]} x {X_dense.shape[1]}"],
                ["X + intercept dimensions", f"{augmented.shape[0]} x {augmented.shape[1]}"],
                ["calculated matrix_rank", calculated_rank],
                ["expected X.shape[1]+1", expected_rank],
                ["full rank", result["full_rank"]],
                ["deficiency", result["deficiency"]],
            ],
        )
    )
    assert calculated_rank == expected_rank, f"rank deficient design: rank {calculated_rank}, expected {expected_rank}"
    return result


def main() -> None:
    np.random.seed(RANDOM_STATE)
    train = pd.read_csv(DATA / "train.csv")  # no test read/model evaluation
    if ETA_TARGET not in train.columns:
        raise ValueError("delivery_time_min target required")
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    eta_train, eta_val = make_eta_validation_split(train)
    X_dev, y_dev = split_xy(eta_train)
    X_val, y_val = split_xy(eta_val)
    numeric_features, categorical_features = infer_feature_types(X_dev, freq_counts)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print("MILESTONE 3 ONLY; no test set; no Milestone4+; shared pipeline; drop='first'; negative RMSE CV")
    print("original train rows", len(train), "ETA dev", len(X_dev), "ETA validation", len(X_val))
    print("numeric", len(numeric_features), "categorical", len(categorical_features), "freq_counts full original train only")

    results: list[dict[str, object]] = []
    all_convergence: list[warnings.WarningMessage] = []

    # Linear Regression baseline for comparison, train-only, no re-tuning.
    from sklearn.model_selection import cross_val_score

    linear = make_regularised_pipeline(LinearRegression(), freq_counts, numeric_features, categorical_features)
    linear.fit(X_dev, y_dev)
    linear_cv_scores = cross_val_score(linear, X_dev, y_dev, cv=cv, scoring=SCORING, n_jobs=1)
    results.append(
        {
            "model": "Linear Regression",
            "best_params": {},
            "mean_cv_rmse": float(-linear_cv_scores.mean()),
            "cv_rmse_std": float(linear_cv_scores.std()),
            "training_rmse": rmse(y_dev, linear.predict(X_dev)),
            "validation_rmse": rmse(y_val, linear.predict(X_val)),
        }
    )

    # Stage 3a Ridge.
    ridge_result, ridge_warnings, _ = evaluate_regularised(
        "Ridge",
        Ridge(random_state=RANDOM_STATE),
        {"model__alpha": RIDGE_ALPHAS},
        X_dev=X_dev,
        y_dev=y_dev,
        X_val=X_val,
        y_val=y_val,
        freq_counts=freq_counts,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        cv=cv,
    )
    results.append(ridge_result)
    all_convergence.extend(ridge_warnings)

    # Stage 3b Lasso; max_iter raised to investigate convergence, not warning suppression.
    lasso_result, lasso_warnings, _ = evaluate_regularised(
        "Lasso",
        Lasso(max_iter=50000, tol=1e-5, random_state=RANDOM_STATE, selection="cyclic"),
        {"model__alpha": LASSO_ALPHAS},
        X_dev=X_dev,
        y_dev=y_dev,
        X_val=X_val,
        y_val=y_val,
        freq_counts=freq_counts,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        cv=cv,
    )
    results.append(lasso_result)
    all_convergence.extend(lasso_warnings)

    # Stage 3c ElasticNet.
    elastic_result, elastic_warnings, _ = evaluate_regularised(
        "ElasticNet",
        ElasticNet(max_iter=50000, tol=1e-5, random_state=RANDOM_STATE, selection="cyclic"),
        {"model__alpha": ELASTICNET_ALPHAS, "model__l1_ratio": ELASTICNET_L1_RATIOS},
        X_dev=X_dev,
        y_dev=y_dev,
        X_val=X_val,
        y_val=y_val,
        freq_counts=freq_counts,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        cv=cv,
    )
    results.append(elastic_result)
    all_convergence.extend(elastic_warnings)

    print("\nMODEL COMPARISON (training-only CV; validation reporting; no test)")
    comparison_rows = [
        [
            r["model"],
            r.get("best_params", {}),
            r["mean_cv_rmse"],
            r["cv_rmse_std"],
            r["training_rmse"],
            r["validation_rmse"],
        ]
        for r in results
    ]
    print(_md_table(["Model", "Best Parameters", "Mean CV RMSE", "CV RMSE Std", "Training RMSE", "Validation RMSE"], comparison_rows))
    best_cv = min(results, key=lambda r: float(r["mean_cv_rmse"]))  # validation not selection
    print("best_by_mean_cv_rmse_only", best_cv["model"], best_cv["mean_cv_rmse"])
    print("convergence_warning_total", len(all_convergence))

    # Full-rank verification on appropriately transformed full ETA-dev train partition? Requirement says training design matrix.
    # Requirement says original training data; use full original `train`, no test. Build a separate trained transformer.
    full_train = train
    X_full, y_full = split_xy(full_train)
    full_numeric, full_categorical = infer_feature_types(X_full, freq_counts)
    rank_pipeline = make_eta_pipeline(LinearRegression(), freq_counts, full_numeric, full_categorical, drop_first=True, sparse_output=True)
    engineered = rank_pipeline.named_steps["features"].transform(X_full)
    rank_pipeline.named_steps["preprocessor"].fit(engineered, y_full)
    full_train_X = X_full
    full_y = y_full
    # full_rank_verification expects transform not fit_transform; fitted above. Call on full original train.
    full_rank = full_rank_verification(rank_pipeline, full_train_X, full_y)
    print("MILESTONE 3 VERIFIED" if full_rank["full_rank"] else "MILESTONE 3 FAILED")


if __name__ == "__main__":
    main()
