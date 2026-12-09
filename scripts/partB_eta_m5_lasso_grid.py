"""M5 Phase1 only: exhaustive Lasso GridSearchCV; no XGBoost/M6+; no test reads.

Uses original data/train.csv + original M1-M4 pipeline + existing ETA split + shared
KFold5 seed42. Every grid candidate is separately fitted on ETA-dev and evaluated on
ETA-val (val reporting only; hyperparameter selection uses mean inner-CV RMSE only).
Appends genuine runs experiments/experiment_log.csv required schema + train SHA-256;
all test fields empty; no FINAL.
Run root: $env:PYTHONPATH='.'; python scripts/partB_eta_m5_lasso_grid.py
"""
from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline

from src.features import infer_feature_types, make_eta_validation_split, split_xy
from src.features import ETA_TARGET  # reused target

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data"
EXPERIMENTS = PROJECT_ROOT / "experiments"
LOG_PATH = EXPERIMENTS / "experiment_log.csv"

RANDOM_STATE = 42
SCORING = "neg_root_mean_squared_error"
LASSO_M5_ALPHAS = np.logspace(-4, 1, 12).tolist()  # exhaustive 12-value logarithmic grid
PARAM_GRID = {"model__alpha": LASSO_M5_ALPHAS}
LASSO_PARAMS = {"max_iter": 50000, "tol": 1e-5, "random_state": RANDOM_STATE, "selection": "cyclic"}

LOG_COLUMNS = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes",
]
TEST_METRIC_COLUMNS = ["test_rmse", "test_mae", "test_r2"]


def rmse(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> float:
    residual = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean(residual**2)))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _md_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def make_m5_lasso_pipeline(freq_counts: dict[int, int], numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    from src.features import make_eta_pipeline

    model = Lasso(**LASSO_PARAMS)  # alpha set per GridSearchCV candidate model__alpha
    return make_eta_pipeline(model, freq_counts, numeric_features, categorical_features, drop_first=True, sparse_output=True)


def run_lasso_grid(train: pd.DataFrame, *, log_path: Path = LOG_PATH, append: bool = True) -> dict[str, Any]:
    """Run real exhaustive 12-candidate GridSearchCV + separate val for each. No test."""
    if ETA_TARGET not in train.columns:
        raise ValueError("delivery_time_min target required")

    if not (DATA / "train.csv").exists():
        raise ValueError("original data/train.csv required for data_version SHA-256")
    data_version = sha256_file(DATA / "train.csv")

    freq_counts = train["restaurant_id"].value_counts().to_dict()  # complete original `train` arg; no test; no target
    eta_train, eta_val = make_eta_validation_split(train)  # reuse exact existing split once
    X_dev, y_dev = split_xy(eta_train)
    X_val, y_val = split_xy(eta_val)
    numeric_features, categorical_features = infer_feature_types(X_dev, freq_counts)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    pipeline = make_m5_lasso_pipeline(freq_counts, numeric_features, categorical_features)
    print("M5 PHASE1 exhaustive Lasso GridSearchCV only; no test; no XGBoost; no M6+")
    print("PARAM_GRID", PARAM_GRID)
    print("n_candidates", len(LASSO_M5_ALPHAS), "cv", cv)
    print("ETA dev", len(X_dev), "ETA validation", len(X_val), "same make_eta_validation_split random_state42")
    print("Lasso params", LASSO_PARAMS)
    print("freq_counts complete original training only; shared build_features + preprocessing fold-specific; drop_first")
    print("data_version sha256 data/train.csv", data_version)

    convergence_warnings: list[warnings.WarningMessage] = []
    other_warnings: list[warnings.WarningMessage] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        search = GridSearchCV(
            pipeline,
            PARAM_GRID,
            scoring=SCORING,
            cv=cv,
            n_jobs=1,
            refit=True,
            error_score="raise",
        )
        search.fit(X_dev, y_dev)

        # Requirement Phase1: evaluate separate ETA-validation RMSE for EVERY candidate.
        per_candidate: list[dict[str, Any]] = []
        for i, params in enumerate(search.cv_results_["params"]):
            candidate = clone(pipeline).set_params(**params)
            candidate.fit(X_dev, y_dev)
            val_pred = candidate.predict(X_val)
            assert len(val_pred) == len(y_val)
            assert np.isfinite(val_pred).all(), f"non-finite validation predictions candidate {i}"
            per_candidate.append(
                {
                    "candidate_index": i,
                    "params": params,
                    "cv_rmse_mean": float(-search.cv_results_["mean_test_score"][i]),
                    "cv_rmse_std": float(search.cv_results_["std_test_score"][i]),
                    "val_rmse": rmse(y_val, val_pred),
                }
            )

    for w in caught:
        if issubclass(w.category, ConvergenceWarning):
            convergence_warnings.append(w)
        else:
            other_warnings.append(w)
    for w in other_warnings:
        warnings.warn(str(w.message), w.category, stacklevel=2)

    assert len(search.cv_results_["params"]) == len(LASSO_M5_ALPHAS)
    assert len(per_candidate) == len(LASSO_M5_ALPHAS)
    assert len(search.cv_results_["params"]) >= 12
    assert int(search.n_splits_) == 5

    best_idx = int(search.best_index_)
    best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    best_cv_rmse = float(-search.best_score_)
    best_cv_std = float(search.cv_results_["std_test_score"][best_idx])
    best_val_rmse = float(per_candidate[best_idx]["val_rmse"])  # reporting only, not selection
    # Best hyperparameter choice was `search.best_index_`, mean inner-CV only.
    assert search.best_index_ == min(range(len(per_candidate)), key=lambda i: per_candidate[i]["cv_rmse_mean"])

    new_rows: list[dict[str, object]] = []
    for i, run in enumerate(per_candidate, start=1):
        param_values = {k.replace("model__", ""): v for k, v in run["params"].items()}
        new_rows.append(
            {
                "run_id": f"M5_LASSO_GRID_{i:03d}",
                "model": "Lasso",
                "data_version": data_version,
                "params_json": json.dumps(param_values, sort_keys=True, separators=(",", ":")),
                "cv_rmse_mean": run["cv_rmse_mean"],
                "cv_rmse_std": run["cv_rmse_std"],
                "val_rmse": run["val_rmse"],
                "test_rmse": "",
                "test_mae": "",
                "test_r2": "",
                "notes": "M5 Phase1 exhaustive Lasso GridSearchCV; hyperparameter selection by mean 5fold CV RMSE; val reporting only; no test; no FINAL",
            }
        )

    assert len(new_rows) == len(LASSO_M5_ALPHAS)
    assert all(row["test_rmse"] == row["test_mae"] == row["test_r2"] == "" for row in new_rows)
    assert not any(row["run_id"] == "FINAL" for row in new_rows)
    assert len({row["data_version"] for row in new_rows}) == 1
    assert len(str(new_rows[0]["data_version"])) == 64
    assert all(np.isfinite(row["cv_rmse_mean"]) and np.isfinite(row["cv_rmse_std"]) and np.isfinite(row["val_rmse"]) for row in new_rows)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    if append and log_path.exists():
        existing = pd.read_csv(log_path, keep_default_na=False)
        if list(existing.columns) != LOG_COLUMNS:
            raise ValueError(f"existing experiment log schema mismatch: {existing.columns.tolist()}")
        if any(str(v).strip() for v in existing.get("test_rmse", pd.Series(dtype=str))):
            raise ValueError("existing test metrics present; refusing M5 Phase1 append")
        out = pd.concat([existing, pd.DataFrame(new_rows, columns=LOG_COLUMNS)], ignore_index=True)
    else:
        out = pd.DataFrame(new_rows, columns=LOG_COLUMNS)
    out.to_csv(log_path, index=False)

    print("\nPER-CANDIDATE ACTUAL RESULTS (ranked display only; no reselection)")
    print(_md_table(["i", "alpha", "CV RMSE", "CV std", "Validation RMSE"], [[r["candidate_index"], r["params"].get("model__alpha"), r["cv_rmse_mean"], r["cv_rmse_std"], r["val_rmse"]] for r in sorted(per_candidate, key=lambda r: r["cv_rmse_mean"])]))
    print("\nSELECTED BY MEAN CV ONLY", best_params, "mean_cv_rmse", best_cv_rmse, "cv_std", best_cv_std, "val_rmse_reporting_only", best_val_rmse)
    print("best_index", best_idx, "n_candidates", len(per_candidate))
    print("experiment_log_append", log_path, "new_rows", len(new_rows), "total_rows", len(out))
    print("test_metric_fields_empty", all(row[c] == "" for row in new_rows for c in TEST_METRIC_COLUMNS), "no_FINAL", True)
    print("CONVERGENCE WARNINGS", len(convergence_warnings))
    for w in convergence_warnings[:20]:
        print("ConvergenceWarning:", str(w.message))
    print("OTHER WARNINGS forwarded", len(other_warnings))
    print("M5 PHASE1 VERIFIED")

    return {
        "search": search,
        "candidates": per_candidate,
        "new_rows": new_rows,
        "best_params": best_params,
        "best_cv_rmse": best_cv_rmse,
        "best_cv_std": best_cv_std,
        "best_val_rmse": best_val_rmse,
        "n_candidates": len(per_candidate),
        "data_version": data_version,
        "convergence_warnings": convergence_warnings,
        "other_warnings": other_warnings,
        "X_dev": X_dev,
        "X_val": X_val,
        "y_dev": y_dev,
        "y_val": y_val,
        "cv": cv,
    }


def main() -> None:
    np.random.seed(RANDOM_STATE)
    train = pd.read_csv(DATA / "train.csv")  # only original train; no data/test.csv
    run_lasso_grid(train)


if __name__ == "__main__":
    main()
